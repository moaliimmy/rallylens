"""Ball tracker: a constant-velocity Kalman filter in image pixels, time-based.

State [x, y, vx, vy]; dt comes from frame timestamps, and the process noise is white
acceleration (accel_px_s2), so the filter behaves the same at any frame rate or stride.

Per frame the detector gives candidates [(x, y, conf), ...] (or None: frame not labelled):
- with a track, the candidate with the smallest Mahalanobis distance inside the gate
  (gate_chi2, Mahalanobis squared) is the measurement; candidates outside it are outliers;
- without a track, the most confident candidate starts one (velocity unknown);
- a ball that changes direction sharply (a hit) is first rejected by the gate; if the next
  rejected candidate is consistent with it (speed <= reinit_speed_px_s), the old track ends
  and a new one starts from those two;
- with no measurement the track coasts on its prediction for at most max_gap_s, then
  ends. A scene cut ends it too.

Positions are never extrapolated. Online, update() returns the filtered point of a frame
with a measurement, and nothing for a coasting frame. Offline, smooth() runs the
Rauch-Tung-Striebel smoother over each track and fills ("interpolated") only the frames of
a gap that is closed by detections on both sides, when:
- each of the two bounding detections has at least fill_support consecutive detections on
  its outer side (itself included): sparse, isolated detections (often a ball held before a
  serve, or a spare ball, while the ball is not in play) are not joined up;
- the filled point is more than fill_edge_px inside the picture (a ball at the edge is
  leaving it).
Tuned on FinalF val: false alarms on no-ball frames 0.130 -> 0.053 (raw YOLO 0.047), recall
0.996 -> 0.991 (raw 0.965).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

Candidate = tuple[float, float, float]  # x, y, conf


@dataclass
class KalmanConfig:
    accel_px_s2: float = 30000.0  # std of the white-acceleration process noise
    meas_px: float = 4.0  # std of a detection's position
    init_speed_px_s: float = 1500.0  # std of the unknown velocity of a new track
    gate_chi2: float = 20.0
    max_gap_s: float = 0.3
    reinit_speed_px_s: float = 4000.0
    min_hits: int = 2
    fill_support: int = 2  # consecutive detections each side of a filled gap
    fill_edge_px: float = 15.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "KalmanConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class TrackPoint:
    frame: int
    t: float
    x: float | None = None
    y: float | None = None
    detected: bool = False  # a measurement was used in this frame
    filled: bool = False  # position predicted, no measurement
    conf: float | None = None
    labelled: bool = True  # False: the detector had no answer (GT not labelled)
    track: int | None = None


@dataclass
class _Step:
    frame: int
    t: float
    x: np.ndarray  # filtered state
    P: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    F: np.ndarray
    conf: float | None  # measurement confidence; None when coasting


@dataclass
class _Track:
    id: int
    steps: list[_Step] = field(default_factory=list)
    hits: int = 0
    last_meas_t: float = 0.0


def _F(dt: float) -> np.ndarray:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def _Q(dt: float, a: float) -> np.ndarray:
    q = a * a
    g = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = g
    Q[np.ix_([1, 3], [1, 3])] = g
    return Q


H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class BallTracker:
    def __init__(
        self, cfg: KalmanConfig | None = None, image_size: tuple[int, int] | None = None
    ) -> None:
        """image_size: (width, height), for dropping fills at the picture's edge."""
        self.cfg = cfg or KalmanConfig()
        self.image_size = image_size
        self.R = np.eye(2) * self.cfg.meas_px**2
        self.tracks: list[_Track] = []
        self.current: _Track | None = None
        self.pending: tuple[int, float, Candidate] | None = None  # last rejected candidate
        self.stats = {"outliers": 0, "tracks": 0, "reinits": 0}

    # --- filter steps ------------------------------------------------------------------

    def _start(self, frame: int, t: float, c: Candidate, v: tuple[float, float] | None = None):
        cfg = self.cfg
        x = np.array([c[0], c[1], *(v or (0.0, 0.0))])
        P = np.diag([cfg.meas_px**2] * 2 + [cfg.init_speed_px_s**2] * 2)
        if v is not None:
            P[2, 2] = P[3, 3] = (2 * cfg.meas_px * 30) ** 2  # from two detections
        track = _Track(id=len(self.tracks), hits=1, last_meas_t=t)
        track.steps.append(_Step(frame, t, x, P, x.copy(), P.copy(), np.eye(4), c[2]))
        self.tracks.append(track)
        self.current = track
        self.stats["tracks"] += 1

    def _predict(self, tr: _Track, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        last = tr.steps[-1]
        dt = max(t - last.t, 1e-6)
        F = _F(dt)
        return F @ last.x, F @ last.P @ F.T + _Q(dt, self.cfg.accel_px_s2), F

    def _end(self) -> None:
        self.current = None

    # --- online ------------------------------------------------------------------------

    def update(
        self, frame: int, t: float, candidates: list[Candidate] | None, cut: bool = False
    ) -> TrackPoint:
        cfg = self.cfg
        if cut:
            self._end()
            self.pending = None
        tr = self.current
        if tr is not None and t - tr.last_meas_t > cfg.max_gap_s:
            self._end()
            tr = None
        if candidates is None and tr is None:
            return TrackPoint(frame, t, labelled=False)
        cands = sorted(candidates or [], key=lambda c: -c[2])

        if tr is None:
            if not cands:
                return TrackPoint(frame, t)
            self._start(frame, t, cands[0])
            self.pending = None
            return self._point(self.current, frame, t)

        x_pred, P_pred, F = self._predict(tr, t)
        S = H @ P_pred @ H.T + self.R
        S_inv = np.linalg.inv(S)
        best, best_d2 = None, None
        for c in cands:
            r = np.array(c[:2]) - H @ x_pred
            d2 = float(r @ S_inv @ r)
            if d2 <= cfg.gate_chi2 and (best_d2 is None or d2 < best_d2):
                best, best_d2 = c, d2
        if best is None and cands:
            self.stats["outliers"] += 1
            c = cands[0]
            p = self.pending
            if p is not None and 0 < t - p[1] <= cfg.max_gap_s:
                dt = t - p[1]
                v = ((c[0] - p[2][0]) / dt, (c[1] - p[2][1]) / dt)
                if np.hypot(*v) <= cfg.reinit_speed_px_s:
                    return self._reinit(frame, t, c, v)
            self.pending = (frame, t, c)
        if best is None:  # coast
            tr.steps.append(_Step(frame, t, x_pred, P_pred, x_pred, P_pred, F, None))
            return self._point(tr, frame, t)
        K = P_pred @ H.T @ S_inv
        x = x_pred + K @ (np.array(best[:2]) - H @ x_pred)
        P = (np.eye(4) - K @ H) @ P_pred
        tr.steps.append(_Step(frame, t, x, P, x_pred, P_pred, F, best[2]))
        tr.hits += 1
        tr.last_meas_t = t
        self.pending = None
        return self._point(tr, frame, t)

    def _reinit(self, frame: int, t: float, c: Candidate, v) -> TrackPoint:
        """The two rejected candidates (pending, c) are a new track: a sharp turn."""
        pf, pt, pc = self.pending
        old = self.current
        old.steps = [s for s in old.steps if s.frame < pf]
        self._end()
        self._start(pf, pt, pc, v)
        tr = self.current
        x_pred, P_pred, F = self._predict(tr, t)
        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ (np.array(c[:2]) - H @ x_pred)
        P = (np.eye(4) - K @ H) @ P_pred
        tr.steps.append(_Step(frame, t, x, P, x_pred, P_pred, F, c[2]))
        tr.hits += 1
        tr.last_meas_t = t
        self.pending = None
        self.stats["reinits"] += 1
        return self._point(tr, frame, t)

    def _point(self, tr: _Track, frame: int, t: float) -> TrackPoint:
        s = tr.steps[-1]
        if s.conf is not None:
            return TrackPoint(
                frame, t, float(s.x[0]), float(s.x[1]), True, False, s.conf, True, tr.id
            )
        return TrackPoint(frame, t, track=tr.id)  # coasting: no extrapolated position

    # --- offline -----------------------------------------------------------------------

    def smooth(self) -> dict[int, TrackPoint]:
        """RTS-smoothed points of every track, by frame (only frames inside a track)."""
        out: dict[int, TrackPoint] = {}
        for tr in self.tracks:
            steps = tr.steps
            meas = [i for i, s in enumerate(steps) if s.conf is not None]
            if not meas:
                continue
            steps = steps[: meas[-1] + 1]  # drop the unclosed coast at the end
            n = len(steps)
            xs = [s.x for s in steps]
            for i in range(n - 2, -1, -1):
                nxt = steps[i + 1]
                C = steps[i].P @ nxt.F.T @ np.linalg.inv(nxt.P_pred)
                xs[i] = steps[i].x + C @ (xs[i + 1] - nxt.x_pred)
            keep = self._fill_ok(steps, xs)
            for s, x, ok in zip(steps, xs, keep, strict=True):
                detected = s.conf is not None
                if not detected and not ok:
                    continue
                out[s.frame] = TrackPoint(
                    s.frame, s.t, float(x[0]), float(x[1]), detected, not detected, s.conf, True,
                    tr.id,
                )  # fmt: skip
        return out

    def _fill_ok(self, steps: list[_Step], xs: list[np.ndarray]) -> list[bool]:
        """For each step: True if it is a coasted step that may be output as a fill."""
        cfg = self.cfg
        measured = [s.conf is not None for s in steps]
        ok = [False] * len(steps)
        i = 0
        while i < len(steps):
            if measured[i]:
                i += 1
                continue
            j = i
            while j < len(steps) and not measured[j]:
                j += 1  # gap = steps i..j-1, bounded by i-1 and j (measured, or the end)
            if i > 0 and j < len(steps):
                before = after = 0
                while i - 1 - before >= 0 and measured[i - 1 - before]:
                    before += 1
                while j + after < len(steps) and measured[j + after]:
                    after += 1
                if min(before, after) >= cfg.fill_support:
                    for k in range(i, j):
                        ok[k] = self._inside(xs[k])
            i = j
        return ok

    def _inside(self, x: np.ndarray) -> bool:
        if self.image_size is None:
            return True
        w, h = self.image_size
        m = self.cfg.fill_edge_px
        return m <= x[0] <= w - m and m <= x[1] <= h - m


def track(
    frames: list[int],
    times: list[float],
    candidates: list[list[Candidate] | None],
    cuts: set[int] | None = None,
    cfg: KalmanConfig | None = None,
    image_size: tuple[int, int] | None = None,
) -> list[TrackPoint]:
    """Filter + smooth a whole sequence; one point per input frame."""
    tracker = BallTracker(cfg, image_size)
    online = [
        tracker.update(f, t, c, f in (cuts or set()))
        for f, t, c in zip(frames, times, candidates, strict=True)
    ]
    smoothed = tracker.smooth()
    out = []
    for p in online:
        if p.frame in smoothed:
            out.append(smoothed[p.frame])
        else:
            out.append(TrackPoint(p.frame, p.t, labelled=p.labelled))
    return out


def raw_points(
    frames: list[int], times: list[float], candidates: list[list[Candidate] | None]
) -> list[TrackPoint]:
    """No filter: the most confident candidate per frame."""
    out = []
    for f, t, cands in zip(frames, times, candidates, strict=True):
        if cands is None:
            out.append(TrackPoint(f, t, labelled=False))
        elif not cands:
            out.append(TrackPoint(f, t))
        else:
            x, y, c = max(cands, key=lambda c: c[2])
            out.append(TrackPoint(f, t, x, y, True, False, c))
    return out
