"""ShotsStage: shots.json from the run's players, pose, ball and court (offline).

Shots need the whole trajectory around each hit, so the work happens at the end of the
run: process() only records each frame's time (and scene cuts); rewrite() - which the
JSON sink calls on every stage's final per-frame results (after the ball smoothing and the
identity relabelling, since this stage runs last) - collects players, pose, ball and court;
make_file() then proposes hit candidates (pipeline/shots/candidates.py), extracts
features, classifies them with the trained ShotModel, applies the shot decision
(pipeline/shots/models.decide), the serve rule (pipeline/shots/serve.py) and the dropshot
rule (pipeline/shots/dropshot.py), and
builds the contract file. Each shot: hit_frame = the candidate, start / end = hit -
before_s / + after_s (clipped to the video), conf = the class probability, player_id = the
hitter (final ids), original_label null. Not available live (needs the future of each hit).
Config: configs/shots.yaml (stage.model, decision, dropshot).
"""

import time
from pathlib import Path
from typing import Any

import numpy as np

from pipeline import config
from pipeline.ball.events import EventConfig
from pipeline.ball.stage import load_stage_cfg
from pipeline.court.homography import compute_homography, corners_path, load_corners
from pipeline.schemas import Shot, ShotsFile, VideoMeta
from pipeline.shots.candidates import CLASSES, event_config, load_cfg, propose
from pipeline.shots.context import from_frames
from pipeline.shots.dropshot import DropshotConfig, check, floor_bounces, hitter_position
from pipeline.shots.features import extract_all
from pipeline.shots.models import ShotModel, decide
from pipeline.shots.serve import ServeConfig, rally_context
from pipeline.shots.serve import apply as serve_rule
from pipeline.stage import Stage

INPUTS = ("players", "pose", "ball", "court")


class ShotsStage(Stage):
    name = "shots"
    file_name = "shots.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        """cfg: "model" (a ShotModel, for tests) or "model_path" (default: configs/shots.yaml
        stage.model under weights_dir), "corners" (4 points or a file; default
        court_dir/<video>.yaml)."""
        keys = ("decision", "dropshot", "serve")
        self.cfg = c = {**load_cfg(), **{k: cfg[k] for k in keys if k in cfg}}
        model = cfg.get("model")
        if model is None:
            path = Path(cfg.get("model_path") or config.path("weights_dir") / c["stage"]["model"])
            if not path.exists():
                raise FileNotFoundError(
                    f"shot model not found: {path} (train with python -m pipeline.shots.train)"
                )
            model = ShotModel.load(path)
        self.model: ShotModel = model
        self.ecfg = event_config(c)
        self.bcfg = EventConfig.from_dict(load_stage_cfg()["events_cfg"])
        self.dcfg = DropshotConfig.from_dict(c["dropshot"])
        self.scfg = ServeConfig.from_dict(c.get("serve", {"enabled": False}))
        corners = cfg.get("corners")
        if corners is None and corners_path(video.path).exists():
            corners = corners_path(video.path)
        if isinstance(corners, (str, Path)):
            corners = load_corners(Path(corners))
        self.homography = compute_homography(corners) if corners is not None else None
        self.times: dict[int, float] = {}
        self.cuts_t: list[float] = []
        self.seen: dict[str, dict[int, Any]] = {k: {} for k in INPUTS}
        self.stats: dict[str, Any] = {}

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> None:
        t = context["timestamp"]
        self.times[frame_idx] = t
        cuts = context.get("cuts")
        if cuts is not None and cuts.is_cut:
            self.cuts_t.append(t)
        return None

    def rewrite(self, name: str, frame_idx: int, result: Any) -> Any:
        if name in self.seen and frame_idx in self.times:
            self.seen[name][frame_idx] = result
        return result

    def make_file(self, video: VideoMeta, results: list[Any]) -> ShotsFile:
        start = time.perf_counter()
        frames = sorted(self.times)
        arrays = from_frames(
            frames, [self.times[f] for f in frames],
            *[[self.seen[k].get(f) for f in frames] for k in INPUTS],
            homography=self.homography, cuts_t=self.cuts_t, video=video,
        )  # fmt: skip
        cands = propose(arrays, self.ecfg)
        seq, static = extract_all(arrays, cands, self.model.fcfg)
        proba = self.model.predict_proba(seq, static)
        dec = self.cfg["decision"]
        t = np.array([c["t"] for c in cands])
        groups = np.zeros(len(cands), np.int64)
        pred = decide(proba, t, groups, dec["shot_threshold"], dec["min_shot_gap_s"])
        if self.scfg.enabled and len(cands):
            rally, hitter_y = rally_context(arrays, cands, self.bcfg.rally_gap_s)
            pred = serve_rule(pred, proba, t, groups, rally, hitter_y, self.scfg)
        bounces = floor_bounces(arrays, self.bcfg) if self.dcfg.enabled else []
        first, last = video.start_frame, video.start_frame + video.n_frames - 1
        fcfg = self.model.fcfg
        shots = []
        for i, c in enumerate(cands):
            kind = CLASSES[pred[i]]
            if kind == "none":
                continue
            conf = float(proba[i, pred[i]])
            if self.dcfg.enabled and kind in self.dcfg.from_types:
                pos = hitter_position(arrays, c["t"], c["player_id"])
                if check(c["t"], pos, bounces, self.dcfg)["dropshot"]:
                    kind, conf = "dropshot", float(1.0 - proba[i, CLASSES.index("none")])
            hit = int(c["frame"])
            s = int(arrays.frames[arrays.index(c["t"] - fcfg.before_s)])
            e = int(arrays.frames[arrays.index(c["t"] + fcfg.after_s)])
            shots.append(Shot(
                shot_id=len(shots), player_id=c["player_id"], hit_frame=hit,
                start_frame=max(min(s, hit), first), end_frame=min(max(e, hit), last),
                shot_type=kind, conf=min(max(conf, 0.0), 1.0), original_label=None,
            ))  # fmt: skip
        types = [s.shot_type for s in shots]
        self.stats = {
            "model": self.model.kind,
            "candidates": len(cands),
            "shots": len(shots),
            "types": {k: types.count(k) for k in sorted(set(types))},
            "end_of_run_ms": round(1000 * (time.perf_counter() - start), 1),
        }
        return ShotsFile(video=video, shots=shots)
