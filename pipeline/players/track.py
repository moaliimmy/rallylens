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
   new track when nobody is missing is ignored for good (a 5th person or a reflection).
   A player the tracker loses keeps their last box for up to hold_s, flagged held.
   `side` is measured every frame from the foot point (held boxes keep their last side).

Settings come from configs/players.yaml, corners from configs/court/<video>.yaml.

Usage: python -m pipeline.players.track --video VIDEO --out DIR [--start 0 --end 406]
       [--model yolo11s.pt] [--imgsz 1280] [--stride 1]
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from pipeline import config
from pipeline.court.homography import (
    COURT_WIDTH_M,
    NET_Y_M,
    compute_homography,
    corners_path,
    foot_point,
    inside_court,
    load_corners,
    to_court,
)
from pipeline.schemas import PlayerBox, PlayersFile, PlayersFrame
from pipeline.video import read_video_meta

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


def _dist(a: Point, b: Point) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


@dataclass
class Slot:
    """What we know about one of our 4 players."""

    track_id: int | None = None  # tracker ID currently linked to this player
    box: BBox | None = None  # last observed box
    court: Point | None = None  # last observed foot point (metres)
    conf: float = 0.0
    last_frame: int | None = None  # video frame of the last observation (not held)


@dataclass
class IdKeeper:
    """Keeps our 4 player IDs fixed and links tracker IDs to them.

    Per frame, highest confidence first:
    - A person whose tracker ID is linked to a player keeps that player's ID.
    - A person with a new tracker ID, when some players are missing this frame, takes the
      ID of the missing player whose last position is nearest, on the same side and within
      max_dist_m (a re-association). Players never seen yet (at the start) are filled by
      slot instead: near-left 1, near-right 2, far-left 3, far-right 4, where left/right is
      relative to the partner on the same side in that frame. A player missing for
      more than release_s can also be taken at any distance by a track on the same side,
      so IDs recover after long gaps.
    - A new tracker ID when no player is missing is ignored for good: a 5th person or a
      reflection. Except a duplicate: a new track within dup_dist_m of a tracked player is
      the tracker starting a second track on the same person, so it stays unlinked but
      eligible, and takes over if that player's own track dies.
    - A missing player keeps their last box for up to hold_s after their last observation,
      flagged held.
    - Scene cut: the broadcast cuts out the time between points, so players jump to new
      positions and the tracker starts new tracks for them (a player standing in about the
      same place may keep their track). A frame where at least 2 linked tracks are gone and
      at least 2 new tracks appear is treated as a cut: the players whose tracks are gone
      are assigned again by slot (reason "cut") and nothing is held for them; players whose
      tracks survived keep their IDs. After a cut IDs are positional again for the
      reassigned players (partners who swapped sides swap IDs).

    Tracker IDs of None (unconfirmed detections) can fill a missing player for one frame
    but are never linked.
    """

    fps: float
    max_dist_m: float = 2.0
    hold_s: float = 1.0
    release_s: float = 3.0
    dup_dist_m: float = 0.5
    slots: dict[int, Slot] = field(default_factory=lambda: {pid: Slot() for pid in (1, 2, 3, 4)})
    ignored: set[int] = field(default_factory=set)
    events: list[dict] = field(default_factory=list)  # every ID (re)assignment
    cuts: list[int] = field(default_factory=list)  # frames where a scene cut was detected
    held_boxes: int = 0

    def _choose(
        self, frame: int, person: Person, missing: list[int], left: bool | None = None
    ) -> tuple[int, str] | None:
        """(player ID, reason) for a person with a new tracker ID, or None."""
        seen = [pid for pid in missing if self.slots[pid].court is not None]
        close = [
            (_dist(person.court, self.slots[pid].court), pid)
            for pid in seen
            if _side(self.slots[pid].court) == _side(person.court)
        ]
        close = [(d, pid) for d, pid in close if d <= self.max_dist_m]
        if close:
            return min(close)[1], "nearest"
        never = [pid for pid in missing if self.slots[pid].court is None]
        release_frames = round(self.release_s * self.fps)
        released = [
            pid
            for pid in seen
            if frame - self.slots[pid].last_frame > release_frames
            and _side(self.slots[pid].court) == _side(person.court)
        ]
        first = "cut" if self.cuts and self.cuts[-1] == frame else "initial"
        for pool, reason in ((never, first), (released, "released")):
            for pid in slot_order(person.court, left):
                if pid in pool:
                    return pid, reason
        return None

    def update(self, frame: int, people: list[Person]) -> list[PlayerBox]:
        linked = {s.track_id: pid for pid, s in self.slots.items() if s.track_id is not None}
        tids = {p.detection.track_id for p in people} - {None}
        before_cut: dict[int, int | None] = {}
        gone = [pid for tid, pid in linked.items() if tid not in tids]
        if len(gone) >= 2 and len(tids - set(linked) - self.ignored) >= 2:
            self.cuts.append(frame)
            for pid in gone:
                before_cut[pid] = self.slots[pid].track_id
                self.slots[pid] = Slot()
            linked = {tid: pid for tid, pid in linked.items() if pid not in gone}
        assigned: dict[int, Person] = {}
        new: list[Person] = []
        for p in sorted(people, key=lambda p: p.detection.conf, reverse=True):
            tid = p.detection.track_id
            if tid is not None and tid in linked and linked[tid] not in assigned:
                assigned[linked[tid]] = p
            elif tid is None or tid not in self.ignored:
                new.append(p)
        left = left_of_partner(people)
        for p in new:
            tid = p.detection.track_id
            missing = [pid for pid in self.slots if pid not in assigned]
            if not missing:
                duplicate = any(
                    _dist(p.court, q.court) <= self.dup_dist_m for q in assigned.values()
                )
                if tid is not None and not duplicate:
                    self.ignored.add(tid)
                continue
            choice = self._choose(frame, p, missing, left.get(id(p)))
            if choice is None:
                continue
            pid, reason = choice
            slot = self.slots[pid]
            if tid is not None and tid != slot.track_id:
                dist = _dist(p.court, slot.court) if slot.court else None
                self.events.append(
                    {
                        "frame": frame,
                        "player_id": pid,
                        "old_track": before_cut.get(pid, slot.track_id),
                        "new_track": tid,
                        "reason": reason,
                        "distance_m": round(dist, 2) if dist is not None else None,
                    }
                )
                slot.track_id = tid
            assigned[pid] = p

        boxes = []
        for pid, p in assigned.items():
            slot = self.slots[pid]
            slot.box, slot.court = p.detection.bbox, p.court
            slot.conf, slot.last_frame = p.detection.conf, frame
            boxes.append(
                PlayerBox(
                    player_id=pid, bbox=slot.box, conf=round(slot.conf, 4), side=_side(slot.court)
                )
            )
        hold_frames = round(self.hold_s * self.fps)
        for pid, slot in self.slots.items():
            if pid in assigned or slot.last_frame is None:
                continue
            if frame - slot.last_frame <= hold_frames:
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
        return sorted(boxes, key=lambda b: b.player_id)

    def stats(self) -> dict:
        return {
            "held_boxes": self.held_boxes,
            "reassociations": sum(1 for e in self.events if e["reason"] in ("nearest", "released")),
            "cuts": len(self.cuts),
            "ignored_tracks": len(self.ignored),
        }


def load_model(name: str, weights_dir: Path):
    from ultralytics import YOLO  # imported here so the rest of the module doesn't need torch

    weights_dir.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_dir / name))  # Ultralytics downloads known weights to this path


def track(
    video: str | Path,
    start: int = 0,
    end: int | None = None,
    corners: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    stride: int = 1,
) -> tuple[PlayersFile, dict[str, float]]:
    """Run the baseline on frames start..end of a video. Returns (players file, stats).

    With stride N only every Nth frame from start is processed; the others get players null
    (not processed). The tracker then sees a video at fps / N.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    cfg = {**config.load_config("players"), **(overrides or {})}
    meta = read_video_meta(video, start, end)
    h = compute_homography(load_corners(corners or corners_path(video)))
    model = load_model(cfg["model"], config.path("weights_dir"))

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta.start_frame)
    keeper = IdKeeper(
        fps=meta.fps,
        max_dist_m=cfg["reassoc_max_dist_m"],
        hold_s=cfg["hold_s"],
        release_s=cfg["release_s"],
        dup_dist_m=cfg["dup_dist_m"],
    )
    frames: list[PlayersFrame] = []
    stats: dict[str, Any] = {"detections": 0, "outside_court": 0}
    t0 = time.perf_counter()
    t_first = t0  # set after the first frame, which includes model warm-up
    processed = 0
    for frame in range(meta.start_frame, meta.start_frame + meta.n_frames):
        if (frame - meta.start_frame) % stride:
            cap.grab()  # skip without decoding
            frames.append(PlayersFrame(frame=frame, players=None))
            continue
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"video ended at frame {frame}")
        result = model.track(
            img,
            persist=True,
            classes=[0],
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            tracker=cfg["tracker"],
            device=cfg["device"],
            verbose=False,
        )[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        detections = [
            Detection(tuple(map(float, xyxy)), float(c), tid)
            for xyxy, c, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), ids, strict=True)
        ]
        people = in_court(detections, h, cfg["court_side_margin_m"], cfg["court_end_margin_m"])
        stats["detections"] += len(detections)
        stats["outside_court"] += len(detections) - len(people)
        frames.append(PlayersFrame(frame=frame, players=keeper.update(frame, people)))
        processed += 1
        if frame == meta.start_frame:
            t_first = time.perf_counter()
    cap.release()
    end_time = time.perf_counter()
    stats.update(
        seconds=round(end_time - t0, 1),
        processed_frames=processed,
        # Processed frames per second after the first (decode + detect + track + selection).
        fps=round((processed - 1) / (end_time - t_first), 2) if processed > 1 else 0.0,
        **keeper.stats(),
        id_events=keeper.events,
        cut_frames=keeper.cuts,
    )
    return PlayersFile(video=meta, frames=frames), stats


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
