"""Features of one hit candidate: the hitter's pose and the ball around the hit.

Window: before_s .. after_s around the candidate's time, resampled by time to `steps`
points (linear interpolation between frames), so features don't depend on the frame rate.
The hitter is the player whose wrist is closest to the ball (candidate player_id).

Sequence channels per step (C = 58):
- 17 keypoints x, y, conf: centred on the hip midpoint of that step, scaled by the torso
  length (shoulder midpoint to hip midpoint, median over the window). Missing -> 0, 0, 0.
  Orientation: near players are filmed from behind, far players from the front, so a far
  player's x is mirrored: the player's own right is +x for everyone. The keypoint left /
  right labels are not swapped (they are anatomical).
- hip displacement from the hip at the hit (x, y), torso units (footwork).
- ball relative to the hip (x, y) and its velocity (x, y, torso units per 0.1 s), and a
  ball-present flag.
Static vector (S = 11): side (far = 1), lateral position (metres from the centre line,
+ = the player's right), distance from the net, time since the previous candidate (capped),
ball speed in / out and the speed change (log, box heights per second), turn angle,
wrist distance (hit radii), free-flight residual (log), box height / video height.
Tree models use summary() of both; the GRU uses the sequence and the static vector.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.ball.events import Candidate
from pipeline.schemas import COCO_KEYPOINTS
from pipeline.shots.context import MatchArrays

N_KP = 17
L_HIP, R_HIP = COCO_KEYPOINTS.index("left_hip"), COCO_KEYPOINTS.index("right_hip")
L_SH, R_SH = COCO_KEYPOINTS.index("left_shoulder"), COCO_KEYPOINTS.index("right_shoulder")
# keypoint index -> its left/right counterpart (for mirror augmentation)
FLIP = [COCO_KEYPOINTS.index(n.replace("left", "#").replace("right", "left").replace("#", "right"))
        for n in COCO_KEYPOINTS]  # fmt: skip
KP_CH = 3 * N_KP  # x, y, conf per keypoint: channels 0..50 (x at 3k, y at 3k+1)
HIP_CH = KP_CH  # 51, 52
BALL_CH = KP_CH + 2  # 53, 54 position; 55, 56 velocity; 57 present
N_CH = KP_CH + 7
STATIC_NAMES = (
    "far", "lateral_m", "net_dist_m", "prev_dt", "log_s_in", "log_s_out", "log_speedup",
    "turn", "wrist_rel", "log_parabola", "box_h",
)  # fmt: skip
N_STATIC = len(STATIC_NAMES)
X_CHANNELS = [3 * k for k in range(N_KP)] + [HIP_CH, BALL_CH, BALL_CH + 2]


@dataclass
class FeatureConfig:
    before_s: float = 0.5
    after_s: float = 0.3
    steps: int = 16
    max_ball_gap_s: float = 0.15
    prev_cap_s: float = 3.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def step_times(self) -> np.ndarray:
        return np.linspace(-self.before_s, self.after_s, self.steps)


def _interp(ts: np.ndarray, t: np.ndarray, v: np.ndarray, ok: np.ndarray) -> np.ndarray | None:
    """Linear interpolation of v (n,) at ts from the samples where ok; None if none."""
    if not ok.any():
        return None
    return np.interp(ts, t[ok], v[ok])


def _gap(ts: np.ndarray, t: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Distance (s) from each ts to the nearest sample where ok (inf if none)."""
    if not ok.any():
        return np.full(len(ts), np.inf)
    s = t[ok]
    i = np.clip(np.searchsorted(s, ts), 1, max(len(s) - 1, 1))
    return np.minimum(np.abs(s[np.minimum(i, len(s) - 1)] - ts), np.abs(s[i - 1] - ts))


def extract(arrays: MatchArrays, c: Candidate, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    """(sequence (steps, N_CH), static (N_STATIC,)) of one candidate."""
    seq = np.zeros((cfg.steps, N_CH), np.float32)
    static = np.zeros(N_STATIC, np.float32)
    t0 = c["t"]
    ts = t0 + cfg.step_times()
    pad = 0.25
    lo = int(np.searchsorted(arrays.t, ts[0] - pad))
    hi = int(np.searchsorted(arrays.t, ts[-1] + pad, side="right"))
    t = arrays.t[lo:hi]
    pid = c.get("player_id")
    i0 = arrays.index(t0)

    # body reference: hips per step, torso length for the window
    far = False
    torso, hip = 1.0, None
    kp = None
    if pid is not None and len(t):
        p = pid - 1
        kp = arrays.kp[lo:hi, p]  # (n, 17, 3)
        box = arrays.box[lo:hi, p]
        far = int(arrays.side[i0, p]) == 1 or (
            int(arrays.side[i0, p]) == -1 and c.get("side") == "far"
        )
        ok = ~np.isnan(kp[:, :, 0]) & (np.nan_to_num(kp[:, :, 2]) > 0)
        hips = ok[:, L_HIP] | ok[:, R_HIP]
        sh = ok[:, L_SH] | ok[:, R_SH]

        def mid(a: int, b: int) -> np.ndarray:
            return np.nanmean(np.where(ok[:, [a, b], None], kp[:, [a, b], :2], np.nan), axis=1)

        if hips.any():
            hm = mid(L_HIP, R_HIP)
            hip = np.stack([_interp(ts, t, hm[:, d], hips) for d in (0, 1)], axis=1)
            both = hips & sh
            if both.any():
                sm = mid(L_SH, R_SH)
                torso = float(np.median(np.linalg.norm((sm - hm)[both], axis=1)))
        bok = ~np.isnan(box[:, 0])
        if hip is None and bok.any():  # no hips: box centre, torso ~ 0.3 x box height
            cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
            hip = np.stack([_interp(ts, t, cx, bok), _interp(ts, t, cy, bok)], axis=1)
            torso = float(0.3 * np.median((box[:, 3] - box[:, 1])[bok]))
        if bok.any():
            static[10] = float(np.median((box[:, 3] - box[:, 1])[bok])) / max(
                arrays.video.height if arrays.video else 1080, 1
            )
    torso = max(torso, 1.0)
    sx = -1.0 if far else 1.0

    if hip is not None and kp is not None:
        for k in range(N_KP):
            ok = ~np.isnan(kp[:, k, 0]) & (np.nan_to_num(kp[:, k, 2]) > 0)
            if not ok.any():
                continue
            x, y = _interp(ts, t, kp[:, k, 0], ok), _interp(ts, t, kp[:, k, 1], ok)
            conf = np.interp(ts, t, np.nan_to_num(kp[:, k, 2]))
            conf = np.where(_gap(ts, t, ok) <= pad, conf, 0.0)
            seen = conf > 0
            seq[:, 3 * k] = np.where(seen, sx * (x - hip[:, 0]) / torso, 0.0)
            seq[:, 3 * k + 1] = np.where(seen, (y - hip[:, 1]) / torso, 0.0)
            seq[:, 3 * k + 2] = conf
        h0 = hip[int(np.argmin(np.abs(ts - t0)))]
        seq[:, HIP_CH] = sx * (hip[:, 0] - h0[0]) / torso
        seq[:, HIP_CH + 1] = (hip[:, 1] - h0[1]) / torso

    ball = arrays.ball[lo:hi]
    bok = ~np.isnan(ball[:, 0])
    if bok.any():
        bx, by = _interp(ts, t, ball[:, 0], bok), _interp(ts, t, ball[:, 1], bok)
        present = _gap(ts, t, bok) <= cfg.max_ball_gap_s
        ref = hip if hip is not None else np.array([[c["x"], c["y"]]] * cfg.steps)
        rx, ry = sx * (bx - ref[:, 0]) / torso, (by - ref[:, 1]) / torso
        dt = max(float(ts[1] - ts[0]), 1e-6) if cfg.steps > 1 else 1.0
        vx = np.gradient(sx * bx / torso, dt) * 0.1
        vy = np.gradient(by / torso, dt) * 0.1
        seq[:, BALL_CH] = np.where(present, rx, 0.0)
        seq[:, BALL_CH + 1] = np.where(present, ry, 0.0)
        seq[:, BALL_CH + 2] = np.where(present, vx, 0.0)
        seq[:, BALL_CH + 3] = np.where(present, vy, 0.0)
        seq[:, BALL_CH + 4] = present

    static[0] = float(far)
    if pid is not None:
        pos = arrays.court[i0, pid - 1]
        if not np.isnan(pos[0]):
            static[1] = sx * (pos[0] - 5.0)
            static[2] = abs(pos[1] - 10.0)
    static[3] = min(c.get("prev_dt", cfg.prev_cap_s), cfg.prev_cap_s) / cfg.prev_cap_s
    h_px = max(static[10] * (arrays.video.height if arrays.video else 1080), 1.0)
    static[4] = np.log1p(c["s_in"] / h_px)
    static[5] = np.log1p(c["s_out"] / h_px)
    static[6] = np.log(max(c["speedup"], 1e-3))
    static[7] = c["turn_deg"] / 180.0
    static[8] = min(c["wrist_rel"], 5.0) if c.get("wrist_rel") is not None else 5.0
    static[9] = np.log1p(c.get("parabola_px", 0.0))
    return np.nan_to_num(seq), np.nan_to_num(static)


def extract_all(
    arrays: MatchArrays, cands: list[Candidate], cfg: FeatureConfig
) -> tuple[np.ndarray, np.ndarray]:
    seqs, statics = (
        zip(*(extract(arrays, c, cfg) for c in cands), strict=True) if cands else ((), ())
    )
    seq = np.stack(seqs) if seqs else np.zeros((0, cfg.steps, N_CH), np.float32)
    static = np.stack(statics) if statics else np.zeros((0, N_STATIC), np.float32)
    return seq, static


def summary(seq: np.ndarray, static: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Fixed-length vectors for tree models: per channel the mean before and after the hit,
    min, max, std and the value at the hit; then the static features. (n, 6 C + S)."""
    st = cfg.step_times()
    before, after = st < 0, st >= 0
    at = int(np.argmin(np.abs(st)))
    parts = [
        seq[:, before].mean(axis=1),
        seq[:, after].mean(axis=1),
        seq.min(axis=1),
        seq.max(axis=1),
        seq.std(axis=1),
        seq[:, at],
        static,
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def mirror(seq: np.ndarray, static: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror image of a shot (augmentation): x negated and left/right keypoints swapped,
    i.e. the same stroke by a left-handed player. The label must NOT change (a mirrored
    forehand is a left-hander's forehand). Works on (..., steps, N_CH) / (..., N_STATIC)."""
    seq = seq.copy()
    kp = seq[..., :KP_CH].reshape(*seq.shape[:-1], N_KP, 3)[..., FLIP, :]
    seq[..., :KP_CH] = kp.reshape(*seq.shape[:-1], KP_CH)
    seq[..., X_CHANNELS] *= -1
    static = static.copy()
    static[..., 1] *= -1
    return seq, static
