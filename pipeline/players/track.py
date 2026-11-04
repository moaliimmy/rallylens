"""Players stage baseline: pretrained Ultralytics YOLO person detector + built-in ByteTrack.

No training. Per frame:
1. YOLO detects people (COCO class 0) and ByteTrack links them into tracks.
2. Each box's foot point (bottom-centre) is mapped to court metres with the court
   homography. Only people inside the court (plus court_margin_m) are kept, at most
   max_players, highest confidence first. This drops spectators, referees and ball kids.
3. Tracker IDs are mapped to our IDs 1-4. A new track takes the free ID of its position
   slot when it appears: near-left 1, near-right 2, far-left 3, far-right 4 (near = court
   y > 10 m, left = court x < 5 m). It keeps that ID for as long as the tracker keeps the
   track, even if partners swap sides. If the slot's ID is taken, it takes the other ID on
   the same side, then any free ID. `side` is measured every frame from the foot point.

Settings come from configs/players.yaml, corners from configs/court/<video>.yaml.

Usage: python -m pipeline.players.track --video VIDEO --out DIR [--start 0 --end 406]
       [--model yolo11s.pt] [--imgsz 1280]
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


def in_court(detections: list[Detection], h, margin_m: float) -> list[Person]:
    """People whose foot point is inside the court (+margin), highest confidence first."""
    feet = to_court(h, [foot_point(d.bbox) for d in detections])
    people = [Person(d, c) for d, c in zip(detections, feet, strict=True)]
    inside = [p for p in people if inside_court(p.court, margin_m)]
    return sorted(inside, key=lambda p: p.detection.conf, reverse=True)


def slot_order(court: Point) -> list[int]:
    """Our IDs in order of preference for a person at this court position."""
    near = court[1] > NET_Y_M
    left = court[0] < COURT_WIDTH_M / 2
    side = [1, 2] if near else [3, 4]
    order = side if left else side[::-1]
    return order + [p for p in (1, 2, 3, 4) if p not in order]


@dataclass
class IdMapper:
    """Maps tracker IDs to our player IDs 1-4 (see the module docstring)."""

    pid_of: dict[int, int] = field(default_factory=dict)
    changes: int = 0  # times a track had to take a different ID than before

    def assign(self, people: list[Person]) -> list[int]:
        pids: list[int | None] = [None] * len(people)
        used: set[int] = set()
        for i, p in enumerate(people):  # keep known tracks' IDs first
            pid = self.pid_of.get(p.detection.track_id)
            if pid is not None and pid not in used:
                pids[i] = pid
                used.add(pid)
        for i, p in enumerate(people):
            if pids[i] is not None:
                continue
            pid = next(q for q in slot_order(p.court) if q not in used)
            tid = p.detection.track_id
            if tid is not None:
                if tid in self.pid_of:
                    self.changes += 1
                self.pid_of[tid] = pid
            pids[i] = pid
            used.add(pid)
        return pids


def players_frame(frame: int, people: list[Person], mapper: IdMapper) -> PlayersFrame:
    boxes = [
        PlayerBox(
            player_id=pid,
            bbox=p.detection.bbox,
            conf=round(p.detection.conf, 4),
            side="near" if p.court[1] > NET_Y_M else "far",
        )
        for p, pid in zip(people, mapper.assign(people), strict=True)
    ]
    return PlayersFrame(frame=frame, players=sorted(boxes, key=lambda b: b.player_id))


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
    mapper = IdMapper()
    frames: list[PlayersFrame] = []
    stats = {"detections": 0, "outside_court": 0, "over_max": 0}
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
        people = in_court(detections, h, cfg["court_margin_m"])
        stats["detections"] += len(detections)
        stats["outside_court"] += len(detections) - len(people)
        stats["over_max"] += max(0, len(people) - cfg["max_players"])
        frames.append(players_frame(frame, people[: cfg["max_players"]], mapper))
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
        id_reassignments=mapper.changes,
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
