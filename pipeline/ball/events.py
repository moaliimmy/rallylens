"""Ball events from the trajectory (time-based): hits, floor bounces and wall rebounds.

1. Candidates (candidates()): every frame where the ball changes direction (turn >=
   turn_deg) or speed (factor >= speed_ratio). Velocities before and after are least-squares
   fits over window_s on each side, so it works at any frame rate. Within min_gap_s only the
   strongest change is kept (one candidate per physical event). Each candidate carries its
   features: the closest wrist (distance / that player's box height, the player and their
   side near/far), the outgoing direction, the speed-up s_out / s_in, the vertical flip
   (down -> up in the image), and the point projected on the court (homography, metres)
   with its distance to the nearest wall.
2. Classification (classify()), in this order:
   - hit: a wrist within hit_wrist_dist x box height, the ball leaving toward the
     opponents (a near-side hitter sends it up the image, a far-side hitter down), and a
     speed-up (>= hit_speedup) or a sharp turn (>= hit_turn_deg);
   - bounce: the vertical image velocity turns upward by >= bounce_kink_px_s (down -> up, or
     a kink for a ball moving away) with the projected point inside the court (a ball on the
     floor projects correctly);
   - wall: a clear impact (the points leave the best free-flight parabola over +-parabola_s
     by >= wall_impact_px) with the projected point within wall_margin_m of a wall (x = 0 /
     10, y = 0 / 20) or beyond it - a rebound off the glass. Low confidence: from one camera
     a back-glass rebound and the top of a lob look alike (both turn the ball down);
   - otherwise nothing.
3. Padel rules for hits (select_hits()): the ball must cross the net between hits, so hits
   alternate sides (near, far, near...), at least min_hit_gap_s apart. A small dynamic
   programme keeps the subset with the largest total confidence that obeys this; the
   alternation restarts after a rally break (no ball for rally_gap_s, or a scene cut).
Used by BallStage (offline, on the smoothed trajectory) and scripts/eval_ball.py /
scripts/diag_ball.py.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.court.homography import COURT_LENGTH_M, COURT_WIDTH_M, to_court

# x, y, hit radius in pixels (hit_wrist_dist x box height), player_id, side (near / far)
Wrist = tuple[float, float, float, int, str | None]
Event = dict[str, Any]  # frame, type, conf, x, y
Candidate = dict[str, Any]


@dataclass
class EventConfig:
    window_s: float = 0.1
    min_points: int = 2  # positions needed on each side of a frame
    min_speed_px_s: float = 60.0  # slower than this on both sides: no event (ball still)
    turn_deg: float = 30.0  # candidate: direction change ...
    speed_ratio: float = 1.5  # ... or speed change by this factor
    min_gap_s: float = 0.2  # one candidate per event
    parabola_s: float = 0.2  # free-flight fit window each side (impact test)
    impact_px: float = 3.0  # bounce: parabola residual above this (an impact, not free flight)
    wall_impact_px: float = 8.0  # wall: a clear impact (lob tops also turn the ball)
    hit_wrist_dist: float = 0.5  # x player bbox height (the GT hitter rule)
    wrist_window_s: float = 0.07
    hit_wrist_rel_max: float = 1.2  # wrist distance / hit radius for a hit
    hit_speedup: float = 0.8  # s_out / s_in for a hit ...
    hit_turn_deg: float = 30.0  # ... or a turn this sharp
    toward_min_near: float = -1.0  # near hitter: outgoing vy / speed up the image (to the far side)
    toward_min_far: float = -1.0  # far hitter: off (a lob first rises in the image)
    snap_s: float = 0.1  # a hit moves to the frame with the ball closest to the hitter's wrist
    bounce_kink_px_s: float = 300.0  # bounce: vertical velocity turns upward by this
    court_margin_m: float = 0.5  # bounce inside the court plus this
    wall_margin_m: float = 0.8  # wall: projected point this close to a wall, or beyond
    min_hit_gap_s: float = 0.5
    rally_gap_s: float = 2.0
    alternate: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EventConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def wrists_from(pose_frame, players_frame, max_dist: float = 0.5) -> list[Wrist]:
    """Wrists in one frame with their hit radius (max_dist x that player's box height),
    the player and the player's side."""
    if pose_frame is None or not pose_frame.poses or players_frame is None:
        return []
    boxes = {b.player_id: b for b in players_frame.players or []}
    out = []
    for pose in pose_frame.poses:
        b = boxes.get(pose.player_id)
        if b is None:
            continue
        r = max_dist * (b.bbox[3] - b.bbox[1])
        for k in (pose.keypoints[9], pose.keypoints[10]):  # left, right wrist
            if k is not None:
                out.append((k[0], k[1], r, pose.player_id, b.side))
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


def _parabola_residual(t: np.ndarray, xy: np.ndarray) -> float:
    """RMS distance (px) of the points from the best quadratic x(t), y(t): small for free
    flight (gravity), large across an impact (floor, glass, racket)."""
    if len(t) < 5:
        return 0.0
    A = np.stack([np.ones_like(t), t, t * t], axis=1)
    coef, *_ = np.linalg.lstsq(A, xy, rcond=None)
    return float(np.sqrt(((A @ coef - xy) ** 2).sum(axis=1).mean()))


def candidates(
    points: list[tuple[int, float, float, float]],
    wrists: dict[int, list[Wrist]],
    times: dict[int, float],
    homography: np.ndarray | None = None,
    cfg: EventConfig | None = None,
) -> list[Candidate]:
    """points: (frame, t, x, y) with a ball position, in time order. wrists: by frame;
    times: frame -> t for those frames. Returns direction/speed-change candidates with
    their features, one per event (strongest within min_gap_s), in time order."""
    cfg = cfg or EventConfig()
    if len(points) < 2 * cfg.min_points + 1:
        return []
    ts = np.array([p[1] for p in points])
    xy = np.array([[p[2], p[3]] for p in points])
    wrist_frames = sorted(wrists)
    wrist_ts = np.array([times[f] for f in wrist_frames])
    found: list[Candidate] = []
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
        speedup = s_out / max(s_in, 1e-6)
        if angle < cfg.turn_deg and max(speedup, 1 / max(speedup, 1e-6)) < cfg.speed_ratio:
            continue
        plo = np.searchsorted(ts, t - cfg.parabola_s - 1e-9)
        phi = np.searchsorted(ts, t + cfg.parabola_s + 1e-9, side="right")
        resid = _parabola_residual(ts[plo:phi] - t, xy[plo:phi])
        c: Candidate = {
            "frame": frame, "t": t, "x": x, "y": y,
            "turn_deg": angle, "s_in": s_in, "s_out": s_out, "speedup": speedup,
            "vy_in": float(v_in[1]), "vy_out": float(v_out[1]),
            "strength": min(angle / 90.0, 2.0) + abs(math.log(max(speedup, 1e-6))),
            "parabola_px": resid,
            "wrist_rel": None, "player_id": None, "side": None,
            "court_x": None, "court_y": None, "wall_dist_m": None,
        }  # fmt: skip
        if len(wrist_ts):
            a = np.searchsorted(wrist_ts, t - cfg.wrist_window_s - 1e-9)
            b = np.searchsorted(wrist_ts, t + cfg.wrist_window_s + 1e-9, side="right")
            for f in wrist_frames[a:b]:
                for wx, wy, r, pid, side in wrists[f]:
                    rel = math.hypot(wx - x, wy - y) / max(r, 1e-6)
                    if c["wrist_rel"] is None or rel < c["wrist_rel"]:
                        c.update(wrist_rel=rel, player_id=pid, side=side)
        if homography is not None:
            ((cx, cy),) = to_court(homography, [(x, y)])
            c.update(
                court_x=float(cx),
                court_y=float(cy),
                wall_dist_m=float(min(cx, COURT_WIDTH_M - cx, cy, COURT_LENGTH_M - cy)),
            )
        found.append(c)
    kept: list[Candidate] = []
    for c in sorted(found, key=lambda c: -c["strength"]):
        if all(abs(c["t"] - k["t"]) >= cfg.min_gap_s for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["t"])


def toward_opponents(c: Candidate) -> float:
    """Outgoing vy / speed, signed so that > 0 means toward the hitter's opponents (a near
    player sends the ball up the image, a far player down). 0 if the side is unknown."""
    if c["side"] not in ("near", "far") or c["s_out"] <= 0:
        return 0.0
    v = c["vy_out"] / c["s_out"]
    return -v if c["side"] == "near" else v


def classify(c: Candidate, cfg: EventConfig | None = None) -> tuple[str | None, float]:
    """(type, conf) of a candidate: "hit", "wall", "bounce" or None."""
    cfg = cfg or EventConfig()
    near_wrist = c["wrist_rel"] is not None and c["wrist_rel"] <= cfg.hit_wrist_rel_max
    toward = toward_opponents(c)
    toward_min = cfg.toward_min_near if c["side"] == "near" else cfg.toward_min_far
    if near_wrist and toward >= toward_min:
        if c["speedup"] >= cfg.hit_speedup or c["turn_deg"] >= cfg.hit_turn_deg:
            conf = 0.6 * max(1.0 - c["wrist_rel"] / cfg.hit_wrist_rel_max, 0.0) + 0.4 * min(
                max(c["speedup"] - 1.0, 0.0) / 1.5 + c["turn_deg"] / 180.0, 1.0
            )
            return "hit", conf
    wall = c["wall_dist_m"]
    kink = c["vy_in"] - c["vy_out"]  # > 0: the ball turns upward in the image
    if kink >= cfg.bounce_kink_px_s and c["parabola_px"] >= cfg.impact_px:
        if wall is None or wall >= -cfg.court_margin_m:  # on the floor: projection is right
            return "bounce", min(kink / (kink + 400.0) * 1.3, 1.0)
    if wall is not None and wall <= cfg.wall_margin_m and c["parabola_px"] >= cfg.wall_impact_px:
        return "wall", min(0.5 + c["turn_deg"] / 360.0, 1.0)
    return None, 0.0


def select_hits(hits: list[Candidate], cfg: EventConfig, breaks: list[float]) -> list[Candidate]:
    """The subset of hit candidates (with "conf", "side", "t") with the largest total conf
    such that consecutive hits are >= min_hit_gap_s apart and, if cfg.alternate, on
    different sides. breaks: times of rally breaks; the alternation restarts after them."""
    hits = sorted(hits, key=lambda h: h["t"])
    n = len(hits)
    if n == 0:
        return []
    best = [h["conf"] for h in hits]  # best total of a valid sequence ending at hit i
    prev: list[int | None] = [None] * n
    for i in range(n):
        for j in range(i):
            if hits[i]["t"] - hits[j]["t"] < cfg.min_hit_gap_s:
                continue
            same_rally = not any(hits[j]["t"] < b <= hits[i]["t"] for b in breaks)
            sides = (hits[i]["side"], hits[j]["side"])
            if cfg.alternate and same_rally and None not in sides and sides[0] == sides[1]:
                continue
            if best[j] + hits[i]["conf"] > best[i]:
                best[i], prev[i] = best[j] + hits[i]["conf"], j
    i: int | None = int(np.argmax(best))
    out = []
    while i is not None:
        out.append(hits[i])
        i = prev[i]
    return out[::-1]


def snap_to_wrist(
    hit: Candidate,
    points: list[tuple[int, float, float, float]],
    wrists: dict[int, list[Wrist]],
    times: dict[int, float],
    cfg: EventConfig,
) -> Candidate:
    """Move a hit to the frame within +-snap_s where the ball is closest to the hitter's
    wrist (relative to the hit radius): the moment of contact."""
    best = (hit["wrist_rel"] if hit["wrist_rel"] is not None else math.inf, hit)
    for frame, t, x, y in points:
        if abs(t - hit["t"]) > cfg.snap_s:
            continue
        for wf in (frame,):
            for wx, wy, r, pid, _ in wrists.get(wf, []):
                if pid != hit["player_id"]:
                    continue
                rel = math.hypot(wx - x, wy - y) / max(r, 1e-6)
                if rel < best[0]:
                    best = (rel, {**hit, "frame": frame, "t": t, "x": x, "y": y})
    return best[1]


def rally_breaks(points: list[tuple[int, float, float, float]], cuts_t: list[float], gap: float):
    """Times where a rally may restart: scene cuts and ball gaps longer than gap seconds."""
    ts = [p[1] for p in points]
    return sorted(list(cuts_t) + [b for a, b in zip(ts, ts[1:], strict=False) if b - a > gap])


def detect_events(
    points: list[tuple[int, float, float, float]],
    wrists: dict[int, list[Wrist]],
    times: dict[int, float],
    homography: np.ndarray | None = None,
    cfg: EventConfig | None = None,
    cuts_t: list[float] = (),
) -> list[Event]:
    """Hits, bounces and wall rebounds, sorted by frame (see the module docstring)."""
    cfg = cfg or EventConfig()
    hits, others = [], []
    for c in candidates(points, wrists, times, homography, cfg):
        kind, conf = classify(c, cfg)
        if kind is None:
            continue
        c = {**c, "type": kind, "conf": conf}
        (hits if kind == "hit" else others).append(c)
    breaks = rally_breaks(points, cuts_t, cfg.rally_gap_s)
    chosen = [snap_to_wrist(h, points, wrists, times, cfg) for h in select_hits(hits, cfg, breaks)]
    events = sorted(chosen + others, key=lambda c: c["t"])
    return [
        {
            "frame": e["frame"],
            "type": e["type"],
            "conf": round(float(np.clip(e["conf"], 0.0, 1.0)), 3),
            "x": round(float(e["x"]), 2),
            "y": round(float(e["y"]), 2),
        }
        for e in events
    ]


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
