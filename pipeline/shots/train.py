"""Train and evaluate shot classifiers on pipeline runs (train block -> val block).

    python -m pipeline.shots.train --runs data/run/finalf_0_17021,data/run/finalm_0_17021 \
        [--models rf,xgb,gru] [--run-name shots_v1] [--rebuild]

Builds (or loads the cached) dataset of hit candidates from the runs (pipeline/shots/
dataset.py), trains each model on the train split, evaluates on val (pipeline/shots/
evaluate.py) and writes to weights_dir/<train.out_dir>/<run name>/: model_<kind>.joblib,
confusion_<kind>.png, metrics.json. The test split is refused. Logged to Weights & Biases
when WANDB_API_KEY is set. Also reports the candidate recall ceiling and the dropshot rule
on the GT dropshots of train + val.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config
from pipeline.shots import dataset as ds
from pipeline.shots.candidates import CLASSES, load_cfg
from pipeline.shots.evaluate import classification, confusion_png, end_to_end, format_table
from pipeline.shots.features import FeatureConfig, summary
from pipeline.shots.models import (
    ShotModel,
    decide,
    fit_tree,
    gru_proba,
    gru_shot_model,
    make_tree,
    train_gru,
    tree_proba,
)

log = logging.getLogger(__name__)


def ceiling(data: dict[str, np.ndarray], split: str) -> dict[str, Any]:
    """GT shots of a split with a candidate within tolerance, overall and per type."""
    g = np.flatnonzero(data["gt_split"] == split)
    found = set(data["matched"][(data["split"] == split) & (data["matched"] >= 0)].tolist())
    per = {}
    for c in CLASSES[:-1]:
        idx = g[data["gt_type"][g] == c]
        per[c] = f"{sum(int(j) in found for j in idx)}/{len(idx)}"
    n = len(g)
    return {
        "shots": n,
        "found": len(found),
        "recall": len(found) / n if n else 0.0,
        "per_type": per,
    }


def dropshot_report(data: dict[str, np.ndarray]) -> dict[str, Any]:
    """The rule on candidates matched to GT forehand / backhand / other shots (train + val):
    hits on GT dropshots (dataset label) vs false alarms on the other shots."""
    m = data["matched"]
    rows, fa, n_other = [], 0, 0
    for i in np.flatnonzero(m >= 0):
        j = m[i]
        label = str(data["gt_label"][j])
        if str(data["gt_type"][j]) not in ("forehand", "backhand", "other"):
            continue
        if label == "Dropshot":
            rows.append({
                "match": str(data["match"][i]), "frame": int(data["frame"][i]),
                "gt_frames": [int(data["gt_first"][j]), int(data["gt_last"][j])],
                "flagged": bool(data["drop_rule"][i]),
                "speed_m_s": float(data["drop_speed"][i]),
                "bounce_net_m": float(data["drop_net"][i]),
            })  # fmt: skip
        else:
            n_other += 1
            fa += bool(data["drop_rule"][i])
    gt_drops = int((data["gt_label"] == "Dropshot").sum())
    none = data["y"] == CLASSES.index("none")
    return {
        "gt_dropshots": gt_drops,
        "with_candidate": len(rows),
        "flagged": sum(r["flagged"] for r in rows),
        "dropshots": rows,
        "false_alarms_on_other_shots": f"{fa}/{n_other}",
        "flagged_none_candidates": f"{int(data['drop_rule'][none].sum())}/{int(none.sum())}",
    }


def _wandb(cfg: dict[str, Any], run_name: str, extra: dict[str, Any]):
    if not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb

    return wandb.init(
        project=cfg["train"]["wandb_project"], name=run_name, job_type="shots",
        config={**cfg, **extra}, reinit=True,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True, help="Comma-separated pipeline run folders.")
    parser.add_argument("--models", default="rf,xgb,gru")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", type=Path, default=None, help="Default: weights_dir/out_dir.")
    parser.add_argument("--cache", type=Path, default=None, help="Dataset .npz cache.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the dataset cache.")
    parser.add_argument("--epochs", type=int, default=None, help="GRU epochs (override).")
    parser.add_argument("--labels-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_cfg()
    tcfg = cfg["train"]
    run_name = args.run_name or tcfg["run_name"]
    out = args.out or config.path("weights_dir") / tcfg["out_dir"] / run_name
    out.mkdir(parents=True, exist_ok=True)
    splits = list(cfg["train_splits"]) + list(cfg["val_splits"])
    cache = args.cache or config.REPO_ROOT / tcfg["cache_dir"] / f"{run_name}_dataset.npz"
    if cache.exists() and not args.rebuild:
        data = ds.load(cache)
        print(f"dataset: {cache} (cached; --rebuild to rebuild)")
    else:
        t = time.time()
        runs = [Path(r) for r in args.runs.split(",") if r]
        data = ds.build(runs, cfg, splits, args.labels_dir)
        ds.save(data, cache)
        print(f"dataset: built in {time.time() - t:.0f} s -> {cache}")

    (train_split,), (val_split,) = cfg["train_splits"][:1], cfg["val_splits"][:1]
    tr = np.isin(data["split"], cfg["train_splits"])
    va = data["split"] == val_split
    fcfg = FeatureConfig.from_dict(cfg["features"])
    report: dict[str, Any] = {"run_name": run_name, "dataset": str(cache), "splits": {}}
    for name, m in ((train_split, tr), (val_split, va)):
        counts = {c: int((data["y"][m] == i).sum()) for i, c in enumerate(CLASSES)}
        report["splits"][name] = {"candidates": int(m.sum()), "labels": counts,
                                  "ceiling": ceiling(data, name)}  # fmt: skip
        print(f"{name}: {int(m.sum())} candidates {counts}")
        print(f"  candidate recall ceiling {report['splits'][name]['ceiling']}")

    y_tr, y_va = data["y"][tr], data["y"][va]
    X_tr = summary(data["seq"][tr], data["static"][tr], fcfg)
    X_va = summary(data["seq"][va], data["static"][va], fcfg)
    tol = cfg["match_tol_frames"]
    report["models"] = {}
    for kind in [k for k in args.models.split(",") if k]:
        t = time.time()
        wb = _wandb(cfg, f"{run_name}_{kind}", {"model": kind})
        if kind in ("rf", "xgb"):
            model = fit_tree(make_tree(kind, cfg["models"][kind]), X_tr, y_tr)
            proba = tree_proba(model, X_va)
            shot_model = ShotModel(kind, vars(fcfg), model=model)
        elif kind == "gru":
            p = dict(cfg["models"]["gru"])
            if args.epochs is not None:
                p["epochs"] = args.epochs

            def score(y, pred):
                return classification(y, pred)["macro_f1"]

            def log_row(row, wb=wb):
                if wb is not None:
                    wb.log(row)

            seq_tr, st_tr = (
                data["seq"][tr].astype(np.float32),
                data["static"][tr].astype(np.float32),
            )
            seq_va, st_va = (
                data["seq"][va].astype(np.float32),
                data["static"][va].astype(np.float32),
            )
            net = train_gru((seq_tr, st_tr, y_tr), (seq_va, st_va, y_va), p, score, log_row)
            proba = gru_proba(net, seq_va, st_va)
            shot_model = gru_shot_model(net, fcfg, seq_tr.shape[2], st_tr.shape[1], p)
            shot_model.info["best_epoch"] = int(net.best_epoch)
        else:
            raise SystemExit(f"unknown model {kind!r}")
        pred = proba.argmax(1)
        cls = classification(y_va, pred)  # per candidate (argmax)
        dec = cfg["decision"]
        shots = decide(proba, data["t"][va], data["match"][va], dec["shot_threshold"],
                       dec["min_shot_gap_s"])  # fmt: skip
        e2e = end_to_end(ds.subset(data, val_split), shots, val_split, tol)
        png = confusion_png(cls["confusion"], out / f"confusion_{kind}.png",
                            f"{run_name} {kind}: val macro-F1 {cls['macro_f1']:.3f}")  # fmt: skip
        shot_model.info.update({"val": {**cls, **e2e}, "run_name": run_name})
        shot_model.save(out / f"model_{kind}.joblib")
        report["models"][kind] = {**cls, **e2e, "seconds": round(time.time() - t, 1),
                                  **shot_model.info}  # fmt: skip
        print(format_table(f"\n{kind} (val)", cls, e2e))
        if wb is not None:
            import wandb

            wb.log({"val/macro_f1": cls["macro_f1"], "val/hit_f1": e2e["hit_f1"],
                    "val/type_accuracy": e2e["type_accuracy"],
                    "val/confusion": wandb.Image(str(png))})  # fmt: skip
            wb.finish()

    report["dropshot_rule"] = dropshot_report(data)
    d = report["dropshot_rule"]
    print(f"\ndropshot rule (train + val GT): {d['flagged']}/{d['with_candidate']} GT dropshots "
          f"with a candidate flagged ({d['gt_dropshots']} in range); false alarms on other "
          f"matched shots {d['false_alarms_on_other_shots']}, on 'none' candidates "
          f"{d['flagged_none_candidates']}")  # fmt: skip
    for r in d["dropshots"]:
        print(f"  {r}")
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {out}")
    return report


if __name__ == "__main__":
    main()
