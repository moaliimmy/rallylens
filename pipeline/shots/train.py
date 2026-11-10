"""Train and evaluate shot classifiers on pipeline runs (train block -> val block).

    python -m pipeline.shots.train --runs data/run/finalf_0_17021,data/run/finalm_0_17021 \
        [--models rf,xgb,gru] [--run-name shots_v2] [--rebuild] [--seed-runs 5]

Builds (or loads the cached) dataset of hit candidates from the runs (pipeline/shots/
dataset.py), trains each model on the train split, evaluates on val (pipeline/shots/
evaluate.py) and writes to weights_dir/<train.out_dir>/<run name>/: model_<kind>.joblib,
confusion_<kind>.png, metrics.json. The test split is refused. Logged to Weights & Biases
when WANDB_API_KEY is set. Also reports the candidate recall ceiling, the serve rule
(serve P/R before / after), the dropshot rule on the GT dropshots of train + val, and all
hit / shot metrics at every tolerance in report_tols (+-3 and +-6 frames).

Reproducibility: every model and shuffle uses train.seed; XGBoost uses a fixed thread
count and the GRU runs on CPU with deterministic kernels and fixed threads; metrics.json
records Python, library versions, the machine and a fingerprint of the dataset arrays.
The same command then gives the same numbers on two machines when the fingerprint and
the pinned library versions (train.pins) match; the tree models' seed spread (seed_runs)
shows how much of any remaining difference is just the seed.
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
from pipeline.shots.serve import ServeConfig
from pipeline.shots.serve import apply as serve_rule

log = logging.getLogger(__name__)


def ceiling(data: dict[str, np.ndarray], split: str, tol: int) -> dict[str, Any]:
    """GT shots of a split with a candidate within +-tol frames, overall and per type."""
    g = np.flatnonzero(data["gt_split"] == split)
    matched = data[f"matched_tol{tol}"]
    found = set(matched[(data["split"] == split) & (matched >= 0)].tolist())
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


def environment(pins: dict[str, str] | None = None) -> dict[str, Any]:
    """Python / library versions and machine, recorded in metrics.json. A library that
    differs from configs/shots.yaml train.pins is listed under pin_mismatch (the numbers
    may then differ from a run with the pinned versions)."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    libs: dict[str, str | None] = {}
    for name in ("numpy", "scikit-learn", "xgboost", "torch", "joblib", "scipy"):
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = None
    mismatch = {
        k: {"pinned": str(v), "installed": libs.get(k)}
        for k, v in (pins or {}).items()
        if libs.get(k) != str(v)
    }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "libraries": libs,
        "pin_mismatch": mismatch,
    }


def _wandb(cfg: dict[str, Any], run_name: str, extra: dict[str, Any]):
    if not os.environ.get("WANDB_API_KEY"):
        return None
    import wandb

    return wandb.init(
        project=cfg["train"]["wandb_project"], name=run_name, job_type="shots",
        config={**cfg, **extra}, reinit=True,
    )  # fmt: skip


def _fit_tree(kind: str, cfg: dict[str, Any], X: np.ndarray, y: np.ndarray, seed: int):
    return fit_tree(make_tree(kind, cfg["models"][kind], seed), X, y)


def report_tols(cfg: dict[str, Any]) -> list[int]:
    return sorted({cfg["match_tol_frames"], *cfg.get("report_tols", [])})


def evaluate(
    data: dict[str, np.ndarray],
    va: np.ndarray,
    proba: np.ndarray,
    cfg: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    """Per-candidate classification (argmax vs the labels at that tolerance) and end-to-end
    results (shot decision + serve rule: the final output) at every report tolerance, and
    the serve P/R/F1 without (before) and with (after) the serve rule."""
    dec, scfg = cfg["decision"], ServeConfig.from_dict(cfg["serve"])
    t, groups = data["t"][va], data["match"][va]
    decided = decide(proba, t, groups, dec["shot_threshold"], dec["min_shot_gap_s"])
    final = serve_rule(decided, proba, t, groups, data["rally"][va], data["hitter_y"][va], scfg)
    sub = ds.subset(data, split)
    pred = proba.argmax(1)
    res: dict[str, Any] = {"tol": {}, "serve_rule": {}}
    for k in report_tols(cfg):
        e2e = end_to_end(sub, final, split, k)
        res["tol"][k] = {"cls": classification(data[f"y_tol{k}"][va], pred), "e2e": e2e}
        before = end_to_end(sub, decided, split, k)["per_type"]["serve"]
        res["serve_rule"][k] = {"before": before, "after": e2e["per_type"]["serve"]}
    return res


def time_folds(data: dict[str, np.ndarray], mask: np.ndarray, n: int) -> np.ndarray:
    """Fold (0..n-1) per candidate in mask: n contiguous time blocks per match, so a fold
    never shares a rally with the training folds (no leakage between nearby shots)."""
    fold = np.full(int(mask.sum()), -1)
    match, t = data["match"][mask], data["t"][mask]
    for m in np.unique(match):
        idx = np.flatnonzero(match == m)
        edges = np.quantile(t[idx], np.linspace(0, 1, n + 1)[1:-1])
        fold[idx] = np.searchsorted(edges, t[idx], side="right")
    return fold


def oof_serve(kind, cfg, data, tr, X_tr, y_tr, seed: int, n_folds: int = 5) -> dict[str, Any]:
    """Serve P/R before / after the serve rule on the train block, from out-of-fold
    predictions (time-block folds): ~50 serves instead of val's 8."""
    folds = time_folds(data, tr, n_folds)
    proba = np.zeros((len(y_tr), len(CLASSES)), np.float32)
    for f in range(n_folds):
        test = folds == f
        proba[test] = tree_proba(_fit_tree(kind, cfg, X_tr[~test], y_tr[~test], seed), X_tr[test])
    split = cfg["train_splits"][0]
    return {"folds": n_folds, **evaluate(data, tr, proba, cfg, split)["serve_rule"]}


def seed_spread(kind, cfg, X_tr, y_tr, X_va, y_va, n: int) -> dict[str, Any]:
    """Val macro-F1 (argmax) of a tree model trained with seeds 0..n-1: how much of a
    difference between two runs is just the seed."""
    f1 = []
    for s in range(n):
        proba = tree_proba(_fit_tree(kind, cfg, X_tr, y_tr, s), X_va)
        f1.append(classification(y_va, proba.argmax(1))["macro_f1"])
    return {"seeds": n, "macro_f1": f1, "mean": float(np.mean(f1)), "std": float(np.std(f1))}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True, help="Comma-separated pipeline run folders.")
    parser.add_argument("--models", default="rf,xgb,gru")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", type=Path, default=None, help="Default: weights_dir/out_dir.")
    parser.add_argument("--cache", type=Path, default=None, help="Dataset .npz cache.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the dataset cache.")
    parser.add_argument("--epochs", type=int, default=None, help="GRU epochs (override).")
    parser.add_argument("--seed-runs", type=int, default=None, help="Override train.seed_runs.")
    parser.add_argument("--labels-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_cfg()
    tcfg = cfg["train"]
    seed = int(tcfg.get("seed", 0))
    run_name = args.run_name or tcfg["run_name"]
    out = args.out or config.path("weights_dir") / tcfg["out_dir"] / run_name
    out.mkdir(parents=True, exist_ok=True)
    env = environment(tcfg.get("pins"))
    print(f"python {env['python']}, {env['platform']}, {env['cpu_count']} CPUs")
    print(f"  {env['libraries']}")
    for name, v in env["pin_mismatch"].items():
        print(f"  WARNING {name} {v['installed']} != pinned {v['pinned']}: numbers may differ")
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
    fp = ds.fingerprint(data)
    print(f"dataset fingerprint {fp}")

    (train_split,), (val_split,) = cfg["train_splits"][:1], cfg["val_splits"][:1]
    tr = np.isin(data["split"], cfg["train_splits"])
    va = data["split"] == val_split
    tols = report_tols(cfg)
    fcfg = FeatureConfig.from_dict(cfg["features"])
    report: dict[str, Any] = {
        "run_name": run_name,
        "environment": env,
        "dataset": str(cache),
        "dataset_fingerprint": fp,
        "seed": seed,
        "label_tol_frames": cfg["match_tol_frames"],
        "report_tols": tols,
        "splits": {},
    }
    for name, m in ((train_split, tr), (val_split, va)):
        counts = {c: int((data["y"][m] == i).sum()) for i, c in enumerate(CLASSES)}
        ceil = {k: ceiling(data, name, k) for k in tols}
        report["splits"][name] = {"candidates": int(m.sum()), "labels": counts, "ceiling": ceil}
        print(f"{name}: {int(m.sum())} candidates {counts}")
        for k, c in ceil.items():
            print(f"  candidate recall ceiling +-{k}: {c['recall']:.3f} {c['per_type']}")

    y_tr, y_va = data["y"][tr], data["y"][va]
    X_tr = summary(data["seq"][tr], data["static"][tr], fcfg)
    X_va = summary(data["seq"][va], data["static"][va], fcfg)
    n_seeds = args.seed_runs if args.seed_runs is not None else int(tcfg.get("seed_runs", 0))
    report["models"] = {}
    for kind in [k for k in args.models.split(",") if k]:
        t = time.time()
        wb = _wandb(cfg, f"{run_name}_{kind}", {"model": kind})
        extra: dict[str, Any] = {}
        if kind in ("rf", "xgb"):
            model = _fit_tree(kind, cfg, X_tr, y_tr, seed)
            proba = tree_proba(model, X_va)
            shot_model = ShotModel(kind, vars(fcfg), model=model)
            if n_seeds > 1:
                extra["seed_spread"] = seed_spread(kind, cfg, X_tr, y_tr, X_va, y_va, n_seeds)
            extra["serve_rule_train_oof"] = oof_serve(kind, cfg, data, tr, X_tr, y_tr, seed)
        elif kind == "gru":
            p = {**cfg["models"]["gru"], "seed": seed}
            if args.epochs is not None:
                p["epochs"] = args.epochs

            def score(y, pred):
                return classification(y, pred)["macro_f1"]

            def log_row(row, wb=wb):
                if wb is not None:
                    wb.log(row)

            seq_tr = data["seq"][tr].astype(np.float32)
            st_tr = data["static"][tr].astype(np.float32)
            seq_va = data["seq"][va].astype(np.float32)
            st_va = data["static"][va].astype(np.float32)
            net = train_gru((seq_tr, st_tr, y_tr), (seq_va, st_va, y_va), p, score, log_row)
            proba = gru_proba(net, seq_va, st_va)
            shot_model = gru_shot_model(net, fcfg, seq_tr.shape[2], st_tr.shape[1], p)
            extra["best_epoch"] = int(net.best_epoch)
        else:
            raise SystemExit(f"unknown model {kind!r}")
        res = evaluate(data, va, proba, cfg, val_split)
        cls = res["tol"][cfg["match_tol_frames"]]["cls"]
        title = f"{run_name} {kind}: val macro-F1 {cls['macro_f1']:.3f}"
        png = confusion_png(cls["confusion"], out / f"confusion_{kind}.png", title)
        shot_model.info.update({"run_name": run_name, "dataset_fingerprint": fp, **extra})
        shot_model.save(out / f"model_{kind}.joblib")
        report["models"][kind] = {**res, **extra, "seconds": round(time.time() - t, 1)}
        print(format_table(f"\n{kind} (val)", res["tol"]))
        rules = [("val", res["serve_rule"])]
        if "serve_rule_train_oof" in extra:
            oof = extra["serve_rule_train_oof"]
            rules.append(("train OOF", {k: v for k, v in oof.items() if k != "folds"}))
        for where, rule in rules:
            for k, v in rule.items():
                b, a = v["before"], v["after"]
                print(
                    f"  serve rule {where} +-{k}: P {b['precision']:.3f} -> {a['precision']:.3f}"
                    f", R {b['recall']:.3f} -> {a['recall']:.3f}, F1 {b['f1']:.3f} -> "
                    f"{a['f1']:.3f} ({a['true']} GT serves)"
                )
        if "seed_spread" in extra:
            s = extra["seed_spread"]
            print(f"  macro-F1 over seeds 0..{s['seeds'] - 1}: {s['mean']:.3f} +- {s['std']:.3f}")
        if wb is not None:
            import wandb

            for k in tols:
                e = res["tol"][k]
                wb.log(
                    {
                        f"val/macro_f1_tol{k}": e["cls"]["macro_f1"],
                        f"val/hit_f1_tol{k}": e["e2e"]["hit_f1"],
                        f"val/type_accuracy_tol{k}": e["e2e"]["type_accuracy"],
                    }
                )
            wb.log({"val/confusion": wandb.Image(str(png))})
            wb.finish()

    report["dropshot_rule"] = d = dropshot_report(data)
    print(
        f"\ndropshot rule (train + val GT): {d['flagged']}/{d['with_candidate']} GT dropshots "
        f"with a candidate flagged ({d['gt_dropshots']} in range); false alarms on other "
        f"matched shots {d['false_alarms_on_other_shots']}, on 'none' candidates "
        f"{d['flagged_none_candidates']}"
    )
    for r in d["dropshots"]:
        print(f"  {r}")
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {out}")
    return report


if __name__ == "__main__":
    main()
