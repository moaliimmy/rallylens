"""Per-match arrays that the shot classifier reads: players, pose, ball, court by frame.

MatchArrays is built either from a pipeline run folder (training: load_run_dir) or from
the per-frame results ShotsStage collects during a run (inference), so training and
inference see exactly the same inputs. Everything is indexed by position in `frames`, with
time in seconds in `t` (any frame rate). Missing values are NaN.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.ball.events import Wrist
from pipeline.schemas import (
    BallFile,
    BallFrame,
    CourtFile,
    CourtFrame,
    PlayersFile,
    PlayersFrame,
    PoseFile,
    PoseFrame,
    VideoMeta,
)

N_PLAYERS, N_KP = 4, 17
SIDES = {"near": 0, "far": 1}


@dataclass
class MatchArrays:
    frames: np.ndarray  # (N,) video frame numbers, increasing
    t: np.ndarray  # (N,) seconds
    kp: np.ndarray  # (N, 4, 17, 3) x, y, conf per player_id - 1
    box: np.ndarray  # (N, 4, 4) x1, y1, x2, y2
    side: np.ndarray  # (N, 4) 0 near, 1 far, -1 unknown
    court: np.ndarray  # (N, 4, 2) player position on court, metres
    ball: np.ndarray  # (N, 2) ball position (smoothed trajectory), pixels
    homography: np.ndarray | None = None
    cuts_t: list[float] = field(default_factory=list)
    video: VideoMeta | None = None

    def __len__(self) -> int:
        return len(self.frames)

    def index(self, t: float) -> int:
        """Position of the frame closest to time t."""
        i = int(np.searchsorted(self.t, t))
        if i <= 0:
            return 0
        if i >= len(self.t):
            return len(self.t) - 1
        return i if self.t[i] - t < t - self.t[i - 1] else i - 1

    def times(self) -> dict[int, float]:
        return {int(f): float(t) for f, t in zip(self.frames, self.t, strict=True)}

    def points(self) -> list[tuple[int, float, float, float]]:
        """(frame, t, x, y) of every frame with a ball position (pipeline.ball.events)."""
        ok = ~np.isnan(self.ball[:, 0])
        return [
            (int(f), float(t), float(x), float(y))
            for f, t, (x, y) in zip(self.frames[ok], self.t[ok], self.ball[ok], strict=True)
        ]

    def wrists(self, max_dist: float) -> dict[int, list[Wrist]]:
        """Wrists by frame with their hit radius, as pipeline.ball.events.wrists_from."""
        out: dict[int, list[Wrist]] = {}
        for i, f in enumerate(self.frames):
            ws = []
            for p in range(N_PLAYERS):
                h = self.box[i, p, 3] - self.box[i, p, 1]
                if np.isnan(h):
                    continue
                side = {0: "near", 1: "far"}.get(int(self.side[i, p]))
                for k in (9, 10):  # left, right wrist
                    x, y, c = self.kp[i, p, k]
                    if not np.isnan(x) and c > 0:
                        ws.append((float(x), float(y), float(max_dist * h), p + 1, side))
            if ws:
                out[int(f)] = ws
        return out


def from_frames(
    frames: list[int],
    times: list[float],
    players: list[PlayersFrame | None],
    pose: list[PoseFrame | None],
    ball: list[BallFrame | None],
    court: list[CourtFrame | None] | None = None,
    homography: Any = None,
    cuts_t: list[float] = (),
    video: VideoMeta | None = None,
) -> MatchArrays:
    """Arrays from per-frame contract objects (one entry per frame, None = nothing)."""
    n = len(frames)
    kp = np.full((n, N_PLAYERS, N_KP, 3), np.nan, np.float32)
    box = np.full((n, N_PLAYERS, 4), np.nan, np.float32)
    side = np.full((n, N_PLAYERS), -1, np.int8)
    pos = np.full((n, N_PLAYERS, 2), np.nan, np.float32)
    bxy = np.full((n, 2), np.nan, np.float32)
    for i in range(n):
        pf = players[i]
        for b in (pf.players or []) if pf is not None else []:
            box[i, b.player_id - 1] = b.bbox
            side[i, b.player_id - 1] = SIDES[b.side]
        qf = pose[i]
        for p in (qf.poses or []) if qf is not None else []:
            for k, v in enumerate(p.keypoints):
                if v is not None:
                    kp[i, p.player_id - 1, k] = v
        bf = ball[i]
        if bf is not None and bf.x is not None:
            bxy[i] = (bf.x, bf.y)
        cf = court[i] if court is not None else None
        for c in (cf.players or []) if cf is not None else []:
            pos[i, c.player_id - 1] = (c.x, c.y)
    h = np.asarray(homography, dtype=float) if homography is not None else None
    return MatchArrays(
        np.asarray(frames, np.int64), np.asarray(times, np.float64),
        kp, box, side, pos, bxy, h, list(cuts_t), video,
    )  # fmt: skip


def load_run_dir(run: str | Path) -> MatchArrays:
    """Arrays of a pipeline output folder (players, pose, ball, court_coords and
    ball_detections JSON; times and scene cuts come from ball_detections.json)."""
    run = Path(run)
    players = PlayersFile.load(run / "players.json")
    pose = PoseFile.load(run / "pose.json")
    ball = BallFile.load(run / "ball.json")
    court = (
        CourtFile.load(run / "court_coords.json") if (run / "court_coords.json").exists() else None
    )
    video = players.video
    frames = [f.frame for f in players.frames]
    dets_path = run / "ball_detections.json"
    t_of: dict[int, float] = {}
    cuts: list[int] = []
    if dets_path.exists():
        dets = json.loads(dets_path.read_text(encoding="utf-8"))
        t_of = {r["frame"]: r["t"] for r in dets["frames"]}
        cuts = dets["cuts"]
    times = [t_of.get(f, f / video.fps) for f in frames]
    by = {f.frame: f for f in pose.frames}
    bb = {f.frame: f for f in ball.frames}
    cc = {f.frame: f for f in court.frames} if court is not None else {}
    arrays = from_frames(
        frames,
        times,
        players.frames,
        [by.get(f) for f in frames],
        [bb.get(f) for f in frames],
        [cc.get(f) for f in frames],
        court.homography if court is not None else None,
        [t_of[f] for f in cuts if f in t_of],
        video,
    )
    return arrays


def match_name(video: VideoMeta) -> str | None:
    """PadelTracker100 match of a video (2022_BCN_FinalF_1.mp4 -> FinalF_1)."""
    name = Path(video.path.replace("\\", "/")).stem
    return name.removeprefix("2022_BCN_") if name.startswith("2022_BCN_") else None
