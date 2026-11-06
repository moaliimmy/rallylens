"""Players stage baseline: pretrained Ultralytics YOLO person detector + built-in ByteTrack.

No training. Per frame:
1. YOLO detects people (COCO class 0) and ByteTrack links them into tracks.
2. Each box's foot point (bottom-centre) is mapped to court metres with the court
   homography. Only people inside the court are kept: up to court_side_margin_m outside
   the side lines (small, so reflections in the side glass are dropped) and
   court_end_margin_m behind the baselines (players play deep). This also drops
   spectators, referees and ball kids.
3. IdKeeper maps tracker IDs to our 4 fixed player IDs (see its docstring): known tracks
   keep their ID, a new track takes the ID of the missing player it best matches, and a
   new track when nobody is missing is ignored (a 5th person or a reflection), and a
   bystander at the court edge (still, outside the lines) is dropped from its slot.
   A player the tracker loses keeps their last box for up to hold_s, flagged held.
   `side` is measured every frame from the foot point (held boxes keep their last side).

Settings come from configs/players.yaml, corners from configs/court/<video>.yaml.

Usage: python -m pipeline.players.track --video VIDEO --out DIR [--start 0 --end 406]
       [--model yolo11s.pt] [--imgsz 1280] [--stride 1]
"""

import argparse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.court.homography import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    NET_Y_M,
    foot_point,
    inside_court,
    to_court,
)
from pipeline.schemas import PlayerBox, PlayersFile

Point = tuple[float, float]
BBox = tuple[float, float, float, float]


@dataclass
class Detection:
    bbox: BBox  # xyxy pixels
    conf: float
    track_id: int | None  # None if the tracker didn't confirm it


@dataclass
class Person:
    detection: Detection
    court: Point  # foot point in metres


def in_court(
    detections: list[Detection], h, side_margin_m: float, end_margin_m: float | None = None
) -> list[Person]:
    """People whose foot point is inside the court (+margins), highest confidence first."""
    feet = to_court(h, [foot_point(d.bbox) for d in detections])
    people = [Person(d, c) for d, c in zip(detections, feet, strict=True)]
    inside = [p for p in people if inside_court(p.court, side_margin_m, end_margin_m)]
    return sorted(inside, key=lambda p: p.detection.conf, reverse=True)


def slot_order(court: Point, left: bool | None = None) -> list[int]:
    """Our IDs in order of preference for a person at this court position.

    left says whether the person is the left one of the pair on their side; by default it
    is decided from the court half (x < 5 m).
    """
    near = court[1] > NET_Y_M
    left = court[0] < COURT_WIDTH_M / 2 if left is None else left
    side = [1, 2] if near else [3, 4]
    order = side if left else side[::-1]
    return order + [p for p in (1, 2, 3, 4) if p not in order]


def _side(court: Point) -> str:
    return "near" if court[1] > NET_Y_M else "far"


def left_of_partner(people: list[Person]) -> dict[int, bool]:
    """Per person (by id()), whether they are the leftmost on their side of the net.

    A person alone on their side is judged by court half instead.
    """
    left: dict[int, bool] = {}
    for side in ("near", "far"):
        group = sorted((p for p in people if _side(p.court) == side), key=lambda p: p.court[0])
        for i, p in enumerate(group):
            left[id(p)] = i == 0 if len(group) > 1 else p.court[0] < COURT_WIDTH_M / 2
    return left


def outside_lines_m(court: Point) -> float:
    """How far a point is outside the court lines (<= 0 inside)."""
    x, y = court
    return max(-x, x - COURT_WIDTH_M, -y, y - COURT_LENGTH_M)


def _dist(a: Point, b: Point) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


EPS_S = 1e-6  # time comparisons tolerate float error (90/30 vs 3.0)


def buffer_updates(buffer_s: float, dt: float) -> int:
    """Tracker updates that cover buffer_s seconds when updates come every dt seconds."""
    return max(1, round(buffer_s / dt)) if dt > 0 else 1


@dataclass
class Slot:
    """What we know about one of our 4 players."""

    track_id: int | None = None  # tracker ID currently linked to this player
    box: BBox | None = None  # last observed box
    court: Point | None = None  # last observed foot point (metres)
    conf: float = 0.0
    last_frame: int | None = None  # video frame of the last observation (not held)
    last_t: float | None = None  # time (s) of the last observation


@dataclass
class IdKeeper:
    """Keeps our 4 player IDs fixed and links tracker IDs to them.

    All rules use time in seconds (frame timestamps from the source), so they mean the same
    at any frame rate, stride or live processing rate. Per frame, highest confidence first:
    1. A person whose tracker ID is linked to a player keeps that player's ID.
    2. New tracker IDs are matched to missing players (smallest total distance), each on
       the same side as the player's last position and within reach: max(min_dist_m,
       max_speed_mps x time since the previous processed frame). A track that breaks because
       players moved far
       between processed frames (low frame rate) is re-linked here.
    3. Scene cut: the broadcast cuts out the time between points, so players jump to new
       positions further than they could move. If at least 2 linked players are still
       unexplained (their track is gone and no new track within reach) and at least 2 new
       tracks are left, it's a cut: those players are assigned again by slot (reason "cut")
       and nothing is held for them; players whose tracks survived keep their IDs. Never on
       the first frame after the first one (that gap is model warm-up). After a cut IDs are
       positional again for the reassigned players (partners who swapped sides swap IDs).
    4. Players never seen yet (at the start) are filled by slot: near-left 1, near-right 2,
       far-left 3, far-right 4, where left/right is relative to the partner on the same side
       in that frame. A player missing for more than release_s can be taken at any distance
       by a new track on the same side, so IDs recover after long gaps.
    5. A new tracker ID when no player is missing is ignored for good: a 5th person or a
       reflection. Except a duplicate: a new track within dup_dist_m of a tracked player is
       the tracker starting a second track on the same person, so it stays unlinked but
       eligible, and takes over if that player's own track dies.
    6. A missing player keeps their last box for up to hold_s after their last observation,
       flagged held.
    7. Bystanders: a track seen for at least bystander_window_s that stayed within
       bystander_still_m over that window, with its foot point more than bystander_out_m
       outside the court lines (inside the margins, e.g. a photographer behind the far
       baseline), is not a player. Real players near the walls move, and the walls stand on
       the lines. A bystander is skipped while it stays like that; if it held a player's ID,
       that ID is freed (reason "bystander") and ignored tracks get another chance, the most
       active first.

    Tracker IDs of None (unconfirmed detections) can fill a missing player for one frame
    but are never linked.
    """

    min_dist_m: float = 2.0
    max_speed_mps: float = 8.0
    hold_s: float = 1.0
    release_s: float = 3.0
    dup_dist_m: float = 0.5
    bystander_window_s: float = 3.0
    bystander_still_m: float = 0.5
    bystander_out_m: float = 0.2
    slots: dict[int, Slot] = field(default_factory=lambda: {pid: Slot() for pid in (1, 2, 3, 4)})
    ignored: set[int] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)  # every ID (re)assignment
    cuts: list[int] = field(default_factory=list)  # frames where a scene cut was detected
    cut_sources: list[str] = field(default_factory=list)  # "image" or "tracker", per cut
    held_boxes: int = 0
    processed: int = 0  # frames seen so far
    prev_t: float | None = None  # time (s) of the previous processed frame
    history: dict[int, deque] = field(default_factory=dict)  # track -> (t, x, y), last window
    bystanders: set[int] = field(default_factory=set)  # tracks that were bystanders (ever)
    freed: set[int] = field(default_factory=set)  # player IDs freed from a bystander

    def reach_m(self, t: float) -> float:
        """How far a player can move between the previous processed frame and this one."""
        dt = t - self.prev_t if self.prev_t is not None else 0.0
        return max(self.min_dist_m, self.max_speed_mps * dt)

    def _match(self, t: float, people: list[Person], missing: list[int]) -> dict[int, int]:
        """Pairs {person index: player ID} for new tracks and missing players: same side,
        within reach, smallest total distance."""
        seen = [pid for pid in missing if self.slots[pid].court is not None]
        if not people or not seen:
            return {}
        far = 1e9
        cost = np.full((len(people), len(seen)), far)
        for i, p in enumerate(people):
            for j, pid in enumerate(seen):
                slot = self.slots[pid]
                d = _dist(p.court, slot.court)
                if _side(slot.court) == _side(p.court) and d <= self.reach_m(t) + EPS_S:
                    cost[i, j] = d
        rows, cols = linear_sum_assignment(cost)
        return {i: seen[j] for i, j in zip(rows, cols, strict=True) if cost[i, j] < far}

    def _by_slot(
        self, t: float, person: Person, missing: list[int], left: bool | None, cut: bool
    ) -> tuple[int, str] | None:
        """Slot-based (player ID, reason): never-seen players, then released ones."""
        never = [pid for pid in missing if self.slots[pid].court is None]
        released = [
            pid
            for pid in missing
            if self.slots[pid].court is not None
            and t - self.slots[pid].last_t > self.release_s + EPS_S
            and _side(self.slots[pid].court) == _side(person.court)
        ]
        for pool, reason in ((never, "cut" if cut else "initial"), (released, "released")):
            for pid in slot_order(person.court, left):
                if pid in pool:
                    return pid, "bystander" if pid in self.freed and not cut else reason
        return None

    def _link(
        self, frame: int, pid: int, person: Person, reason: str, old_track: int | None
    ) -> None:
        slot = self.slots[pid]
        tid = person.detection.track_id
        if tid is not None and tid != slot.track_id:
            dist = _dist(person.court, slot.court) if slot.court else None
            self.events.append(
                {
                    "frame": frame,
                    "player_id": pid,
                    "old_track": old_track if old_track is not None else slot.track_id,
                    "new_track": tid,
                    "reason": reason,
                    "distance_m": round(dist, 2) if dist is not None else None,
                }
            )
            slot.track_id = tid

    def _observe(self, t: float, people: list[Person]) -> None:
        """Keep each track's positions over the last bystander_window_s."""
        seen = set()
        for p in people:
            tid = p.detection.track_id
            if tid is None:
                continue
            seen.add(tid)
            hist = self.history.setdefault(tid, deque())
            hist.append((t, *p.court))
            # keep one point at or before the window start, so coverage can be checked
            while len(hist) > 1 and hist[1][0] <= t - self.bystander_window_s + EPS_S:
                hist.popleft()
        for tid in [k for k, h in self.history.items() if k not in seen]:
            if t - self.history[tid][-1][0] > self.bystander_window_s:
                del self.history[tid]

    def movement_m(self, tid: int) -> float:
        """Extent (bounding-box diagonal) of a track's foot points over the window."""
        hist = self.history.get(tid)
        if not hist:
            return 0.0
        a = np.array([(x, y) for _, x, y in hist])
        return float(np.linalg.norm(a.max(axis=0) - a.min(axis=0)))

    def is_bystander(self, tid: int | None, t: float) -> bool:
        hist = self.history.get(tid) if tid is not None else None
        if not hist or t - hist[0][0] < self.bystander_window_s - EPS_S:
            return False  # not seen for a whole window yet
        x, y = np.median([(x, y) for _, x, y in hist], axis=0)
        return (
            self.movement_m(tid) < self.bystander_still_m
            and outside_lines_m((x, y)) > self.bystander_out_m
        )

    def _drop_bystanders(self, frame: int, t: float, people: list[Person]) -> list[Person]:
        """Remove bystanders from this frame's people; free any ID one of them holds."""
        out = {p.detection.track_id for p in people if self.is_bystander(p.detection.track_id, t)}
        if not out:
            return people
        self.bystanders |= out
        for pid, slot in self.slots.items():
            if slot.track_id in out:
                self.events.append(
                    {
                        "frame": frame,
                        "player_id": pid,
                        "old_track": slot.track_id,
                        "new_track": None,
                        "reason": "bystander",
                        "distance_m": None,
                    }
                )
                self.slots[pid] = Slot()
                self.freed.add(pid)
        if self.freed:  # a 5th person ignored while the bystander held the ID may be a player
            self.ignored -= {p.detection.track_id for p in people}
        return [p for p in people if p.detection.track_id not in out]

    def _ignore_or_keep(self, person: Person, assigned: dict[int, Person]) -> None:
        """Nobody is missing: a new track is a 5th person / reflection unless a duplicate."""
        tid = person.detection.track_id
        duplicate = any(_dist(person.court, q.court) <= self.dup_dist_m for q in assigned.values())
        if tid is not None and not duplicate:
            self.ignored.add(tid)

    def update(
        self,
        frame: int,
        t: float,
        people: list[Person],
        image_cut: bool | None = None,
        suspicious: bool = False,
    ) -> list[PlayerBox]:
        """frame: video frame number; t: its time in seconds (from the source).

        image_cut: the image-based cut detector's decision for this frame (None: no
        detector). True resets all 4 players (reassigned by slot, reason "cut"), even if
        tracks survived the cut. False allows the tracker's own cut rule only when the
        image looked suspicious (weaker evidence)."""
        after_warmup = self.processed == 1
        self.processed += 1
        self._observe(t, people)
        people = self._drop_bystanders(frame, t, people)
        before_cut: dict[int, int | None] = {}
        forced = bool(image_cut) and self.processed > 1
        if forced:
            self.cuts.append(frame)
            self.cut_sources.append("image")
            before_cut = {pid: s.track_id for pid, s in self.slots.items()}
            self.slots = {pid: Slot() for pid in self.slots}
            self.freed.clear()
        linked = {s.track_id: pid for pid, s in self.slots.items() if s.track_id is not None}
        assigned: dict[int, Person] = {}
        new: list[Person] = []
        for p in sorted(people, key=lambda p: p.detection.conf, reverse=True):
            tid = p.detection.track_id
            if tid is not None and tid in linked and linked[tid] not in assigned:
                assigned[linked[tid]] = p
            elif tid is None or tid not in self.ignored:
                new.append(p)

        # 2. Re-associate new tracks with missing players within reach.
        missing = [pid for pid in self.slots if pid not in assigned]
        if not missing:
            for p in new:
                self._ignore_or_keep(p, assigned)
            new = []
        pairs = self._match(t, new, missing)
        leftover = [p for i, p in enumerate(new) if i not in pairs]
        for i, p in enumerate(new):  # highest confidence first, as before
            if i in pairs:
                self._link(frame, pairs[i], p, "nearest", None)
                assigned[pairs[i]] = p

        # 3. Scene cut: players still unexplained and new tracks still unused.
        unexplained = [pid for pid in linked.values() if pid not in assigned]
        new_tracks = {p.detection.track_id for p in leftover} - {None}
        tracker_allowed = image_cut is None or suspicious
        tracker_cut = (
            not forced
            and not after_warmup
            and tracker_allowed
            and len(unexplained) >= 2
            and len(new_tracks) >= 2
        )
        cut = forced or tracker_cut
        if tracker_cut:
            self.cuts.append(frame)
            self.cut_sources.append("tracker")
            for pid in unexplained:
                before_cut[pid] = self.slots[pid].track_id
                self.slots[pid] = Slot()

        # 4./5. Slot-based fills, then ignore 5th people. A freed ID goes to the most active
        # track first (players move; a 5th person standing around doesn't).
        left = left_of_partner(people)
        if self.freed:
            leftover.sort(key=lambda p: self.movement_m(p.detection.track_id), reverse=True)
        for p in leftover:
            missing = [pid for pid in self.slots if pid not in assigned]
            if not missing:
                self._ignore_or_keep(p, assigned)
                continue
            choice = self._by_slot(t, p, missing, left.get(id(p)), cut)
            if choice is None:
                continue
            pid, reason = choice
            self._link(frame, pid, p, reason, before_cut.get(pid))
            assigned[pid] = p
            self.freed.discard(pid)

        boxes = []
        for pid, p in assigned.items():
            slot = self.slots[pid]
            slot.box, slot.court = p.detection.bbox, p.court
            slot.conf, slot.last_frame, slot.last_t = p.detection.conf, frame, t
            boxes.append(
                PlayerBox(
                    player_id=pid, bbox=slot.box, conf=round(slot.conf, 4), side=_side(slot.court)
                )
            )
        # 6. Hold missing players' last boxes.
        for pid, slot in self.slots.items():
            if pid in assigned or slot.last_t is None:
                continue
            if t - slot.last_t <= self.hold_s + EPS_S:
                boxes.append(
                    PlayerBox(
                        player_id=pid,
                        bbox=slot.box,
                        conf=round(slot.conf, 4),
                        side=_side(slot.court),
                        held=True,
                    )
                )
                self.held_boxes += 1
        self.prev_t = t
        return sorted(boxes, key=lambda b: b.player_id)

    def stats(self) -> dict:
        return {
            "held_boxes": self.held_boxes,
            "reassociations": sum(1 for e in self.events if e["reason"] in ("nearest", "released")),
            "cuts": len(self.cuts),
            "ignored_tracks": len(self.ignored),
            "bystander_tracks": len(self.bystanders),
        }


def load_model(name: str, weights_dir: Path | None):
    """YOLO weights from weights_dir/name, or by name alone (weights_dir None), e.g. on
    Kaggle/Colab. Ultralytics downloads known weights either way."""
    from ultralytics import YOLO  # imported here so the rest of the module doesn't need torch

    if weights_dir is None:
        return YOLO(name)
    weights_dir.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_dir / name))


def track(
    video: str | Path,
    start: int = 0,
    end: int | None = None,
    corners: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    stride: int = 1,
) -> tuple[PlayersFile, dict[str, Any]]:
    """Run the baseline on frames start..end of a video. Returns (players file, stats).

    With stride N only every Nth frame from start is processed; the others get players null
    (not processed). The tracker then sees a video at fps / N. A thin wrapper over
    PlayersStage and the runner.
    """
    from pipeline.players.stage import PlayersStage
    from pipeline.runner import JsonFileSink, Runner
    from pipeline.sources import VideoFileSource

    sink = JsonFileSink()
    configs = {"players": {**(overrides or {}), "corners": corners}}
    source = VideoFileSource(video, start, end, stride)
    report = Runner(source, [PlayersStage()], [sink], configs).run()
    stats = dict(report["stages"]["players"])
    stats.update(seconds=report["seconds"], processed_frames=report["frames"], fps=report["fps"])
    return sink.files["players.json"], stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Player detection + tracking baseline.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None, help="Last frame (inclusive).")
    parser.add_argument(
        "--corners", type=Path, default=None, help="Default: court_dir/<video>.yaml"
    )
    parser.add_argument("--model", default=None, help="Override configs/players.yaml model.")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    args = parser.parse_args()

    overrides = {k: v for k, v in {"model": args.model, "imgsz": args.imgsz}.items() if v}
    players, stats = track(args.video, args.start, args.end, args.corners, overrides, args.stride)
    players.save(args.out / "players.json")
    print(f"Wrote {args.out / 'players.json'}")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
