"""Hits and bounces from the ball trajectory (time-based).

For every frame with a ball position, the velocity before and after it is measured over
window_s on each side (from the positions in that window, so it works at any frame rate):
- hit: the direction turns by >= hit_angle_deg, or the speed changes by a factor of
  >= hit_speed_ratio, with the ball within hit_wrist_dist x bbox height of a player's wrist
  (pose) at that time (+-wrist_window_s). conf mixes turn sharpness and wrist closeness;
- bounce: the ball moves down in the image (vy > min_vy_px_s) and then up (vy <
  -min_vy_px_s), with no wrist close, and its point projected on the court (homography;
  right for a ball on the ground) is inside the court plus court_margin_m.
Candidates closer than min_gap_s to a stronger one are dropped (one event per contact).
The same function serves the stage (offline, on the smoothed trajectory) and the
evaluation script.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.court.homography import COURT_LENGTH_M, COURT_WIDTH_M, to_court

Wrist = tuple[float, float, float]  # x, y, max distance in pixels for a hit
Event = dict[str, Any]  # frame, type, conf, x, y


@dataclass
class EventConfig:
    window_s: float = 0.1
    min_points: int = 2  # positions needed on each side of a frame
    min_speed_px_s: float = 60.0  # slower than this on both sides: no event (ball held / still)
    hit_angle_deg: float = 40.0
    hit_speed_ratio: float = 1.8
    hit_wrist_dist: float = 0.5  # x player bbox height (the GT hitter rule)
    wrist_window_s: float = 0.07
    min_vy_px_s: float = 60.0
    court_margin_m: float = 0.5
    min_gap_s: float = 0.2

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EventConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def wrists_from(pose_frame, players_frame, max_dist: float = 0.5) -> list[Wrist]:
    """Wrists in one frame with their hit radius (max_dist x that player's bbox height)."""
    if pose_frame is None or not pose_frame.poses or players_frame is None:
        return []
    heights = {b.player_id: b.bbox[3] - b.bbox[1] for b in players_frame.players or []}
    out = []
    for pose in pose_frame.poses:
        h = heights.get(pose.player_id)
        if h is None:
            continue
        for k in (pose.keypoints[9], pose.keypoints[10]):  # left, right wrist
            if k is not None:
                out.append((k[0], k[1], max_dist * h))
    return out


def _velocity(ts: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """Least-squares velocity (px/s) of positions ps (n, 2) at times ts."""
    t = ts - ts.mean()
    return (t[:, None] * (ps - ps.mean(axis=0))).sum(axis=0) / max((t * t).sum(), 1e-12)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return math.degrees(math.acos(float(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def _inside_court(h: np.ndarray | None, x: float, y: float, margin: float) -> bool:
    if h is None:
        return True
    ((cx, cy),) = to_court(h, [(x, y)])
    return -margin <= cx <= COURT_WIDTH_M + margin and -margin <= cy <= COURT_LENGTH_M + margin


def detect_events(
    points: list[tuple[int, float, float, float]],
    wrists: dict[int, list[Wrist]],
    times: dict[int, float],
    homography: np.ndarray | None = None,
    cfg: EventConfig | None = None,
) -> list[Event]:
    """points: (frame, t, x, y) with a ball position, in time order. wrists: by frame.
    times: frame -> t for the frames that have wrists. Returns events sorted by frame."""
    cfg = cfg or EventConfig()
    if len(points) < 2 * cfg.min_points + 1:
        return []
    ts = np.array([p[1] for p in points])
    xy = np.array([[p[2], p[3]] for p in points])
    wrist_frames = sorted(wrists)
    wrist_ts = np.array([times[f] for f in wrist_frames])
    cands: list[tuple[float, Event]] = []
    for i, (frame, t, x, y) in enumerate(points):
        lo = np.searchsorted(ts, t - cfg.window_s - 1e-9)
        hi = np.searchsorted(ts, t + cfg.window_s + 1e-9, side="right")
        if i + 1 - lo < cfg.min_points + 1 or hi - i < cfg.min_points + 1:
            continue
        v_in = _velocity(ts[lo : i + 1], xy[lo : i + 1])
        v_out = _velocity(ts[i:hi], xy[i:hi])
        s_in, s_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        if max(s_in, s_out) < cfg.min_speed_px_s:
            continue
        angle = _angle(v_in, v_out)
        ratio = max(s_in, s_out) / max(min(s_in, s_out), 1e-6)

        # nearest wrist (relative to its hit radius) around this time
        closeness = None
        if len(wrist_ts):
            a = np.searchsorted(wrist_ts, t - cfg.wrist_window_s - 1e-9)
            b = np.searchsorted(wrist_ts, t + cfg.wrist_window_s + 1e-9, side="right")
            for f in wrist_frames[a:b]:
                for wx, wy, r in wrists[f]:
                    rel = math.hypot(wx - x, wy - y) / max(r, 1e-6)
                    if rel <= 1.0 and (closeness is None or rel < closeness):
                        closeness = rel
        if closeness is not None:
            if angle >= cfg.hit_angle_deg or ratio >= cfg.hit_speed_ratio:
                sharp = max(min(angle / 120.0, 1.0), min((ratio - 1) / 3.0, 1.0))
                conf = 0.5 * sharp + 0.5 * (1.0 - closeness)
                cands.append((conf, {"frame": frame, "type": "hit", "conf": conf, "x": x, "y": y}))
        elif v_in[1] > cfg.min_vy_px_s and v_out[1] < -cfg.min_vy_px_s:
            if _inside_court(homography, x, y, cfg.court_margin_m):
                flip = min(v_in[1], -v_out[1])
                conf = min(flip / (flip + 300.0) * 1.5, 1.0)
                cands.append(
                    (conf, {"frame": frame, "type": "bounce", "conf": conf, "x": x, "y": y})
                )

    kept: list[tuple[float, Event]] = []
    t_of = dict(zip([p[0] for p in points], ts, strict=True))
    for conf, ev in sorted(cands, key=lambda c: -c[0]):
        if all(abs(t_of[ev["frame"]] - t_of[k["frame"]]) >= cfg.min_gap_s for _, k in kept):
            kept.append((conf, ev))
    events = sorted((ev for _, ev in kept), key=lambda e: e["frame"])
    for ev in events:
        ev["conf"] = round(float(np.clip(ev["conf"], 0.0, 1.0)), 3)
        ev["x"], ev["y"] = round(float(ev["x"]), 2), round(float(ev["y"]), 2)
    return events


def match_events(pred: list[int], truth: list[int], tol: int) -> dict[str, Any]:
    """Greedy one-to-one matching of event frames within +-tol frames (closest first)."""
    pairs = sorted(
        (abs(p - g), i, j)
        for i, p in enumerate(pred)
        for j, g in enumerate(truth)
        if abs(p - g) <= tol
    )
    used_p, used_g = set(), set()
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    tp = len(used_p)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "tp": tp,
        "pred": len(pred),
        "truth": len(truth),
        "misses": [g for j, g in enumerate(truth) if j not in used_g],
        "false_alarms": [q for i, q in enumerate(pred) if i not in used_p],
    }
