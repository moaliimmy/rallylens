"""Shot dataset from pipeline runs: candidates, features and labels per split.

Each run folder (pipeline output: players, pose, ball, court_coords, ball_detections) is
one match. Candidates come from our own pipeline output (so training matches inference);
labels from the PadelTracker100 shot annotations. Splits are the time blocks of
configs/splits.yaml: a candidate belongs to the block that contains its frame, candidates
in the gaps are dropped, and the test block is refused - its shot rows are never read
(GT shots are read only inside the requested blocks).
"""

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config
from pipeline.ball.events import EventConfig
from pipeline.ball.stage import load_stage_cfg
from pipeline.shots.candidates import CLASSES, event_config, labels_for, propose, read_gt_shots
from pipeline.shots.context import load_run_dir, match_name
from pipeline.shots.dropshot import DropshotConfig, check, floor_bounces, hitter_position
from pipeline.shots.features import FeatureConfig, extract_all
from pipeline.shots.serve import rally_context

log = logging.getLogger(__name__)
FORBIDDEN_SPLITS = ("test",)


def split_blocks(match: str, splits: list[str], scheme: str = "time_block") -> dict[str, list[int]]:
    """{split: [start, end]} of one match from configs/splits.yaml. Refuses the test split."""
    bad = [s for s in splits if s in FORBIDDEN_SPLITS]
    if bad:
        raise ValueError(f"refusing split(s) {bad}: the test block is for final evaluation only")
    table = config.load_config("splits")[scheme]
    if match not in table:
        raise ValueError(f"no {scheme} split for {match}")
    return {s: table[match][s] for s in splits if s in table[match]}


def build(
    runs: list[str | Path],
    cfg: dict[str, Any],
    splits: list[str],
    labels_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Arrays over all candidates of all runs in the requested splits:
    seq (n, T, C), static (n, S), y (n,) class index, split, match, frame, t, player_id,
    side, matched (GT shot index or -1), rally (index within the match), hitter_y (court
    metres), y_tol<k> / matched_tol<k> for every k in report_tols, plus the GT shots of
    those splits (gt_*) for the end-to-end evaluation and the dropshot rule. Deterministic:
    the same runs and config give the same arrays (see fingerprint())."""
    fcfg = FeatureConfig.from_dict(cfg["features"])
    ecfg = event_config(cfg)
    tol = cfg["match_tol_frames"]
    tols = sorted({tol, *cfg.get("report_tols", [])})
    out: dict[str, list] = {k: [] for k in (
        "seq", "static", "y", "split", "match", "frame", "t", "player_id", "side", "matched",
        "s_out", "court_y", "gt_match", "gt_split", "gt_first", "gt_last", "gt_hit",
        "gt_type", "gt_label", "drop_rule", "drop_speed", "drop_net", "rally", "hitter_y",
        *[f"{k}_tol{t}" for t in tols for k in ("y", "matched")],
    )}  # fmt: skip
    dcfg = DropshotConfig.from_dict(cfg["dropshot"])
    bcfg = EventConfig.from_dict(load_stage_cfg()["events_cfg"])
    for run in runs:
        arrays = load_run_dir(run)
        match = match_name(arrays.video)
        if match is None:
            raise ValueError(f"{run}: can't tell the match from {arrays.video.path}")
        blocks = split_blocks(match, splits, cfg.get("split_scheme", "time_block"))
        cands = propose(arrays, ecfg)
        bounces = floor_bounces(arrays, bcfg)
        rally_all, hitter_y_all = rally_context(arrays, cands, bcfg.rally_gap_s)
        pos = {c["frame"]: i for i, c in enumerate(cands)}
        first = int(arrays.frames[0])
        last = int(arrays.frames[-1])
        for split, (s, e) in blocks.items():
            s, e = max(s, first), min(e, last)
            if s > e:
                continue
            gt = read_gt_shots(match, s, e, labels_dir)
            cs = [c for c in cands if s <= c["frame"] <= e]
            n0 = len(out["gt_match"])  # matched indices are global into the gt_* arrays
            for k in tols:
                labels, matched = labels_for([c["frame"] for c in cs], gt, k)
                out[f"y_tol{k}"] += [CLASSES.index(lab) for lab in labels]
                out[f"matched_tol{k}"] += [n0 + j if j is not None else -1 for j in matched]
            labels, matched = labels_for([c["frame"] for c in cs], gt, tol)
            seq, static = extract_all(arrays, cs, fcfg)
            out["rally"] += [int(rally_all[pos[c["frame"]]]) for c in cs]
            out["hitter_y"] += [float(hitter_y_all[pos[c["frame"]]]) for c in cs]
            out["seq"].append(seq)
            out["static"].append(static)
            out["y"] += [CLASSES.index(lab) for lab in labels]
            out["split"] += [split] * len(cs)
            out["match"] += [match] * len(cs)
            out["frame"] += [c["frame"] for c in cs]
            out["t"] += [c["t"] for c in cs]
            out["player_id"] += [c["player_id"] or 0 for c in cs]
            out["side"] += [c["side"] or "" for c in cs]
            out["matched"] += [n0 + j if j is not None else -1 for j in matched]
            out["s_out"] += [c["s_out"] for c in cs]
            out["court_y"] += [c["court_y"] if c["court_y"] is not None else np.nan for c in cs]
            for c in cs:
                d = check(c["t"], hitter_position(arrays, c["t"], c["player_id"]), bounces, dcfg)
                out["drop_rule"].append(d["dropshot"])
                out["drop_speed"].append(np.nan if d["speed_m_s"] is None else d["speed_m_s"])
                out["drop_net"].append(np.nan if d["bounce_net_m"] is None else d["bounce_net_m"])
            for g in gt:
                out["gt_match"].append(match)
                out["gt_split"].append(split)
                out["gt_first"].append(g.first)
                out["gt_last"].append(g.last)
                out["gt_hit"].append(g.hit_frame if g.hit_frame is not None else -1)
                out["gt_type"].append(g.shot_type)
                out["gt_label"].append(g.original_label)
            log.info("%s %s: %d candidates, %d GT shots", match, split, len(cs), len(gt))
        del arrays
    data = {k: np.asarray(v) for k, v in out.items() if k not in ("seq", "static")}
    data["seq"] = np.concatenate(out["seq"]) if out["seq"] else np.zeros((0, fcfg.steps, 0))
    data["static"] = np.concatenate(out["static"]) if out["static"] else np.zeros((0, 0))
    return data


def fingerprint(data: dict[str, np.ndarray]) -> str:
    """SHA-256 of the arrays (sorted by key): equal on two machines = the same dataset."""
    h = hashlib.sha256()
    for k in sorted(data):
        a = np.ascontiguousarray(data[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes() if a.dtype.kind != "U" else "|".join(a.ravel()).encode())
    return h.hexdigest()


def save(data: dict[str, np.ndarray], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def subset(data: dict[str, np.ndarray], split: str) -> dict[str, np.ndarray]:
    """The candidates of one split (gt_* arrays: that split's GT shots, indices kept)."""
    m = data["split"] == split
    return {k: (v if k.startswith("gt_") else v[m]) for k, v in data.items()}
