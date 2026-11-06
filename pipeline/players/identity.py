"""Player identity: team from kit colour, role (drive / revés) from court position.

The tracker's slot IDs are stable only within a segment (between scene cuts). Identity is
decided per segment, at its end:
- Torso colour per player: pixels from the shoulder-hip polygon of the pose (fallback: the
  upper-middle of the box), a fixed number per frame so the descriptor doesn't depend on
  player size. Palette = weighted k-means in Lab, weights from HSV saturation (kit colour
  counts more than grey lines or skin; dark kit still counts).
- Team templates per (team, side), because a kit looks different from each end: near
  players are seen from behind and large, far players from the front, small and blended
  with the court. The first segment with enough samples gives A-near and B-far: the two
  near players are one team, the two far players the other (partners share a side; they
  can't cross the net), and team A = the near team of that segment. The first confident
  segment with the teams the other way round (no flags, margin >= learn_margin) gives
  A-far and B-near. Templates then stay fixed. Until a side's template exists, the team's
  other one is used.
- Teams in every segment: each player's palette against the A and B templates for their
  side, choosing the 2-2 split with the lowest total colour cost (not position). If that
  split puts teammates on opposite sides of the net, which padel doesn't allow, the best
  side-consistent split is used instead and the segment is flagged. At the end of an
  offline run every segment is resolved again with the final templates.
- Side is fixed per player for the segment (majority of frames).
- Role: "right" from the team's own view is court x > 5 m for the near team (backs to the
  camera) and x < 5 m for the far team. Drive = the teammate with the larger share of frames
  on their right half over the whole segment, revés = the other.
- player_id: team A drive 1, A revés 2, team B drive 3, B revés 4.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline import config
from pipeline.court.homography import (
    COURT_WIDTH_M,
    NET_Y_M,
    compute_homography,
    corners_path,
    foot_point,
    load_corners,
    to_court,
)
from pipeline.schemas import (
    COCO_KEYPOINTS,
    CourtFrame,
    PlayersFrame,
    PoseFrame,
    VideoMeta,
)
from pipeline.stage import Stage

BBox = tuple[float, float, float, float]
Palette = tuple[np.ndarray, np.ndarray]  # Lab centres (k, 3), weights (k,) summing to 1
TORSO = [
    COCO_KEYPOINTS.index(n) for n in ("left_shoulder", "right_shoulder", "right_hip", "left_hip")
]
FINAL_ID = {("A", "drive"): 1, ("A", "reves"): 2, ("B", "drive"): 3, ("B", "reves"): 4}


def torso_polygon(bbox: BBox, keypoints: list | None, min_conf: float) -> np.ndarray:
    """Shoulder-hip polygon from keypoints, or the upper-middle of the box."""
    if keypoints and all(keypoints[i] and keypoints[i][2] >= min_conf for i in TORSO):
        pts = [keypoints[i][:2] for i in TORSO]
        if cv2.contourArea(np.asarray(pts, dtype=np.float32)) >= 4:
            return np.asarray(pts, dtype=np.int32)
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    rx1, rx2, ry1, ry2 = x1 + 0.25 * w, x2 - 0.25 * w, y1 + 0.2 * h, y1 + 0.5 * h
    return np.asarray([(rx1, ry1), (rx2, ry1), (rx2, ry2), (rx1, ry2)], dtype=np.int32)


def sample_pixels(
    frame: np.ndarray, polygon: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """n BGR pixels drawn uniformly from inside the polygon (empty if it's outside)."""
    h, w = frame.shape[:2]
    x0, y0 = np.clip(polygon.min(axis=0), 0, [w - 1, h - 1])
    x1, y1 = np.clip(polygon.max(axis=0) + 1, 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), np.uint8)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [polygon - [x0, y0]], 1)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.empty((0, 3), np.uint8)
    pick = rng.integers(0, len(ys), n)
    return frame[y0 + ys[pick], x0 + xs[pick]]


def weighted_kmeans(x: np.ndarray, w: np.ndarray, k: int, seed: int = 0, iters: int = 15):
    """Small weighted k-means (k-means++ init). Returns centres (k, d) and labels."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    centres = [x[rng.choice(len(x), p=w / w.sum())]]
    for _ in range(1, k):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0) * w
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())] if d2.sum() > 0 else x[0])
    centres = np.array(centres, dtype=float)
    for _ in range(iters):
        labels = np.argmin(((x[:, None, :] - centres[None]) ** 2).sum(2), axis=1)
        for j in range(k):
            m = labels == j
            if m.any():
                centres[j] = np.average(x[m], axis=0, weights=w[m])
    return centres, labels


def palette(pixels_bgr: np.ndarray, k: int = 3, min_weight: float = 0.2) -> Palette:
    """Dominant Lab colours of the pixels, weighted by saturation (+ min_weight)."""
    px = pixels_bgr.reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    sat = cv2.cvtColor(px, cv2.COLOR_BGR2HSV).reshape(-1, 3)[:, 1].astype(float) / 255
    w = min_weight + sat
    centres, labels = weighted_kmeans(lab, w, k)
    weights = np.array([w[labels == j].sum() for j in range(len(centres))])
    return centres, weights / weights.sum()


def palette_distance(p: Palette, q: Palette) -> float:
    """Symmetric weighted nearest-colour distance between two palettes (Lab units)."""

    def one_way(a: Palette, b: Palette) -> float:
        d = np.sqrt(((a[0][:, None, :] - b[0][None]) ** 2).sum(2)).min(1)
        return float((d * a[1]).sum())

    return (one_way(p, q) + one_way(q, p)) / 2


@dataclass
class SlotData:
    pixels: list[np.ndarray] = field(default_factory=list)
    n_pixels: int = 0
    frames: int = 0
    near_frames: int = 0
    xs: list[float] = field(default_factory=list)  # court x per frame (side known later)


@dataclass
class Segment:
    start: int
    end: int | None = None
    slots: dict[int, SlotData] = field(default_factory=dict)
    result: dict | None = None  # filled when resolved


def split_options(slots: list[int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """All ways to split 4 slots into (team A pair, team B pair)."""
    return [(a, tuple(s for s in slots if s not in a)) for a in combinations(slots, 2)]


class IdentityStage(Stage):
    """Relabels tracker slots to identity IDs per segment; see the module docstring.

    Per frame (live) it returns the provisional mapping; final IDs are applied to the
    players, pose and court files at the end through rewrite().
    """

    name = "identity"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        self.cfg = {**config.load_config("identity"), **cfg}
        corners = self.cfg.get("corners") or corners_path(video.path)
        if isinstance(corners, (str, Path)):
            corners = load_corners(Path(corners))
        self.h = compute_homography([tuple(map(float, c)) for c in corners])
        self.fps = video.fps
        self.rng = np.random.default_rng(0)
        self.segments: list[Segment] = []
        self.templates: dict[tuple[str, str], Palette] | None = None  # (team, side)
        self.learned_in: dict[int, list[str]] = {}  # segment -> templates learned from it
        self.last_frame: int | None = None
        self.starts: list[int] = []

    # --- per frame -------------------------------------------------------------------

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> dict:
        players: PlayersFrame = context["players"]
        if not self.segments or context.get("segment_start"):
            if self.segments:
                self._close(self.segments[-1], frame_idx - 1)
            self.segments.append(Segment(start=frame_idx))
        seg = self.segments[-1]
        self.last_frame = frame_idx
        pose: PoseFrame | None = context.get("pose")
        poses = {p.player_id: p.keypoints for p in (pose.poses if pose and pose.poses else [])}
        boxes = [b for b in players.players or [] if not b.held]
        if boxes:
            feet = to_court(self.h, [foot_point(b.bbox) for b in boxes])
            n = self.cfg["pixels_per_frame"]
            for b, (x, y) in zip(boxes, feet, strict=True):
                slot = seg.slots.setdefault(b.player_id, SlotData())
                slot.frames += 1
                slot.near_frames += y > NET_Y_M
                slot.xs.append(x)
                poly = torso_polygon(b.bbox, poses.get(b.player_id), self.cfg["min_kpt_conf"])
                px = sample_pixels(frame, poly, n, self.rng)
                if len(px):
                    slot.pixels.append(px)
                    slot.n_pixels += len(px)
                    self._cap(slot)
        return {"segment": len(self.segments) - 1, "provisional": self._provisional()}

    def _cap(self, slot: SlotData) -> None:
        cap = self.cfg["max_pixels_per_slot"]
        if slot.n_pixels > 2 * cap:
            allpx = np.concatenate(slot.pixels)
            slot.pixels = [allpx[self.rng.choice(len(allpx), cap, replace=False)]]
            slot.n_pixels = cap

    def _provisional(self) -> dict[int, int]:
        """Best guess for the open segment: the last resolved segment's team per side."""
        done = [s for s in self.segments if s.result]
        if not done:
            return {}
        last = done[-1].result
        team_of_side = {v["side"]: v["team"] for v in last["players"].values()}
        out = {}
        seg = self.segments[-1]
        for slot, d in seg.slots.items():
            side = "near" if d.near_frames * 2 >= d.frames else "far"
            out[slot] = FINAL_ID[(team_of_side.get(side, "A"), "drive")]
        return out

    # --- segment resolution ----------------------------------------------------------

    def _close(self, seg: Segment, end: int) -> None:
        seg.end = end
        if self.templates is None:
            self._try_templates(len(self.segments) - 1)
        if self.templates is not None:
            for i, s in enumerate(self.segments):
                if s.result is None and s.end is not None:
                    self._resolve(s)
                    if len(self.templates) < 4:
                        self._try_side_templates(i)

    def _palettes(self, seg: Segment) -> dict[int, Palette]:
        k = self.cfg["k"]
        return {
            slot: palette(np.concatenate(d.pixels), k, self.cfg["min_sat_weight"])
            for slot, d in seg.slots.items()
            if d.pixels
        }

    def _sides(self, seg: Segment) -> dict[int, str]:
        return {
            slot: "near" if d.near_frames * 2 >= d.frames else "far"
            for slot, d in seg.slots.items()
            if d.frames
        }

    def _enough(self, seg: Segment, slots: list[int]) -> bool:
        min_frames = self.cfg["template_min_s"] * self.fps / max(self._stride_guess(seg), 1)
        return all(seg.slots[s].frames >= min_frames and seg.slots[s].pixels for s in slots)

    def _pooled(self, seg: Segment, pair: list[int]) -> Palette:
        px = np.concatenate([np.concatenate(seg.slots[s].pixels) for s in pair])
        return palette(px, self.cfg["k"], self.cfg["min_sat_weight"])

    def _try_templates(self, index: int) -> None:
        seg = self.segments[index]
        sides = self._sides(seg)
        near = [s for s, v in sides.items() if v == "near"]
        far = [s for s, v in sides.items() if v == "far"]
        if len(near) != 2 or len(far) != 2 or not self._enough(seg, near + far):
            return
        # team A = near team here
        self.templates = {
            ("A", "near"): self._pooled(seg, near),
            ("B", "far"): self._pooled(seg, far),
        }
        self.learned_in[index] = ["A_near", "B_far"]

    def _try_side_templates(self, index: int) -> None:
        """Learn the missing (team, side) templates from a confidently resolved segment."""
        seg, result = self.segments[index], self.segments[index].result
        if not result or result["flags"] or (result["margin"] or 0) < self.cfg["learn_margin"]:
            return
        pairs: dict[tuple[str, str], list[int]] = {}
        for slot, p in result["players"].items():
            pairs.setdefault((p["team"], p["side"]), []).append(slot)
        new = {k: v for k, v in pairs.items() if k not in self.templates and len(v) == 2}
        if not new or not self._enough(seg, [s for v in new.values() for s in v]):
            return
        for key, pair in new.items():
            self.templates[key] = self._pooled(seg, pair)
        self.learned_in[index] = sorted(f"{t}_{side}" for t, side in new)

    def _template(self, team: str, side: str) -> Palette:
        other = "far" if side == "near" else "near"
        return self.templates.get((team, side)) or self.templates[(team, other)]

    def _stride_guess(self, seg: Segment) -> float:
        """Frames per processed frame in this segment (1 for a full-rate run)."""
        if seg.end is None or not seg.slots:
            return 1.0
        processed = max(d.frames for d in seg.slots.values())
        return max(1.0, (seg.end - seg.start + 1) / max(processed, 1))

    def _resolve(self, seg: Segment) -> None:
        pals = self._palettes(seg)
        sides = self._sides(seg)
        slots = sorted(s for s in pals if s in sides)
        flags: list[str] = []
        if len(slots) != 4:
            seg.result = {"flags": [f"only_{len(slots)}_players"], "players": {}}
            return
        cost = {
            s: {t: palette_distance(pals[s], self._template(t, sides[s])) for t in ("A", "B")}
            for s in slots
        }
        options = []
        for a, b in split_options(slots):
            total = sum(cost[s]["A"] for s in a) + sum(cost[s]["B"] for s in b)
            consistent = sides[a[0]] == sides[a[1]] and sides[b[0]] == sides[b[1]]
            options.append((total, a, b, consistent))
        options.sort(key=lambda o: o[0])
        best = options[0]
        side_ok = [o for o in options if o[3]]
        if not best[3]:
            flags.append("split_crosses_net")
        chosen = best if best[3] else (side_ok[0] if side_ok else best)
        alt = [o for o in side_ok if o is not chosen]
        margin = alt[0][0] - chosen[0] if alt else math.inf
        if margin < self.cfg["min_margin"]:
            flags.append("weak_colour")

        players: dict[int, dict] = {}
        role_split: dict[str, float] = {}
        for team, pair in (("A", chosen[1]), ("B", chosen[2])):
            shares = {}
            for s in pair:
                xs = np.array(seg.slots[s].xs)
                right = xs > COURT_WIDTH_M / 2 if sides[s] == "near" else xs < COURT_WIDTH_M / 2
                shares[s] = float(right.mean()) if len(xs) else 0.0
            drive, reves = sorted(pair, key=lambda s: shares[s], reverse=True)
            total = shares[drive] + shares[reves]
            split = shares[drive] / total if total > 0 else 0.5
            role_split[team] = round(split, 3)
            if split < self.cfg["min_role_split"]:
                flags.append(f"close_role_{team}")
            for s, role in ((drive, "drive"), (reves, "reves")):
                players[s] = {
                    "team": team,
                    "role": role,
                    "player_id": FINAL_ID[(team, role)],
                    "side": sides[s],
                    "right_share": round(shares[s], 3),
                    "cost_A": round(cost[s]["A"], 2),
                    "cost_B": round(cost[s]["B"], 2),
                    "frames": seg.slots[s].frames,
                }
        seg.result = {
            "colour_cost": round(chosen[0] / 4, 2),
            "margin": round(margin, 2) if margin != math.inf else None,
            "team_sides": {t: sides[(chosen[1] if t == "A" else chosen[2])[0]] for t in "AB"},
            "role_split": role_split,
            "flags": flags,
            "players": players,
        }

    def finalize(self) -> dict[str, Any]:
        if self.segments and self.segments[-1].end is None:
            self._close(self.segments[-1], self.last_frame)  # the run ended
        if self.templates is None:
            for i in range(len(self.segments)):
                self._try_templates(i)
                if self.templates is not None:
                    break
        if self.templates is not None:
            for i, s in enumerate(self.segments):
                if s.result is None:
                    self._resolve(s)
                    if len(self.templates) < 4:
                        self._try_side_templates(i)
            for s in self.segments:  # again, with the final templates
                self._resolve(s)
        self.starts = [s.start for s in self.segments]
        unresolved = {"flags": ["unresolved"], "players": {}}
        return {
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "templates_learned": self.learned_in.get(i, []),
                    **(s.result or unresolved),
                }
                for i, s in enumerate(self.segments)
            ]
        }

    # --- relabel the files -----------------------------------------------------------

    def _mapping(self, frame_idx: int) -> dict[int, dict] | None:
        i = bisect_right(self.starts, frame_idx) - 1
        if i < 0:
            return None
        seg = self.segments[i]
        if seg.end is not None and frame_idx > seg.end:
            return None
        return (seg.result or {}).get("players") or None

    def rewrite(self, name: str, frame_idx: int, result: Any) -> Any:
        if name not in ("players", "pose", "court") or result is None:
            return result
        mapping = self._mapping(frame_idx)
        if not mapping:
            return result

        def relabel(items: list, with_side: bool) -> list:
            out = []
            for item in items:
                m = mapping.get(item.player_id)
                update = {"player_id": m["player_id"]} if m else {}
                if m and with_side:
                    update["side"] = m["side"]  # side is fixed for the segment
                out.append(item.model_copy(update=update) if update else item)
            return sorted(out, key=lambda item: item.player_id)

        if name == "players" and result.players is not None:
            return result.model_copy(update={"players": relabel(result.players, True)})
        if name == "pose" and result.poses is not None:
            return result.model_copy(update={"poses": relabel(result.poses, False)})
        if name == "court" and isinstance(result, CourtFrame) and result.players is not None:
            return result.model_copy(update={"players": relabel(result.players, False)})
        return result
