"""Convert PadelTracker100 labels into our contract files (see docs/dataset.md).

Writes players.json, ball.json, pose.json and shots.json for one match and an inclusive
frame range. Label files are streamed with ijson and reading stops after the last frame
needed, so short ranges near the start of a match are fast and use little memory. All
output for the range is held in memory, so convert long stretches in blocks of a few
thousand frames (the split blocks in configs/splits.yaml work well).

Rules (the dataset has no player IDs, hit frames or hitters, so some are derived):

- Frame numbers come from file_name, never image_id. A frame with no `images` entry
  (FinalM 325-389) is unlabelled: players/poses null, ball visible null.
- People: if a frame has more than 4, keep the 4 that best match the previous frame's 4
  players (smallest total centre distance). With no previous frame, keep the 4 largest
  boxes. "Largest" alone isn't used because a spectator at the image edge can be bigger
  than a far-side player.
- Provisional player IDs with 4 people: the 2 boxes with the lowest bottom edge are near,
  the others far; then left/right by centre x. near-left 1, near-right 2, far-left 3,
  far-right 4. With fewer than 4, each person takes the ID of the nearest player in the
  previous frame. These IDs are court positions, NOT stable identities: they swap when
  partners cross sides, and teams change ends between games. So they don't meet the
  contract's player_id definition (an identity for the whole video), and ID metrics
  against this GT are only valid on hand-labelled identity segments.
- Keypoints: v=0 becomes null; labelled keypoints get confidence 1.0.
- Ball: the bbox centre. With 2-3 balls, keep the one closest to the last known ball
  position. Frames after the match's last ball-labelled frame are unlabelled.
- Shots: a run of consecutive frames with the same class is one shot. Dropshot is stored
  as other; original_label keeps the dataset label. hit_frame and player_id are the
  (frame, player) with the smallest wrist-to-ball distance in the run, counting only
  distances up to HITTER_MAX_DIST x that player's bbox height in that frame. Both are null
  when no frame in the run has a ball that close to a wrist. shots.json is only written
  when the whole range is inside the shot-labelled frames.
"""

import csv
import itertools
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ijson

from pipeline import config
from pipeline.schemas import (
    COCO_KEYPOINTS,
    BallFile,
    BallFrame,
    Keypoint,
    PlayerBox,
    PlayerPose,
    PlayersFile,
    PlayersFrame,
    PoseFile,
    PoseFrame,
    Shot,
    ShotsFile,
    ShotType,
    StageFile,
    VideoMeta,
    validate_match,
)
from pipeline.video import read_video_meta


@dataclass(frozen=True)
class MatchInfo:
    last_ball_frame: int  # no ball labels after this frame
    last_shot_frame: int  # no shot labels after this frame


# From docs/dataset.md.
MATCHES: dict[str, MatchInfo] = {
    "FinalF_1": MatchInfo(last_ball_frame=45_933, last_shot_frame=20_099),
    "FinalM_1": MatchInfo(last_ball_frame=21_472, last_shot_frame=20_099),
}

WRISTS = (COCO_KEYPOINTS.index("left_wrist"), COCO_KEYPOINTS.index("right_wrist"))
# A wrist further than this x the player's bbox height from the ball can't be the hitter.
HITTER_MAX_DIST = 0.5
SHOT_TYPES: dict[str, ShotType] = {
    "Serve": "serve",
    "Forehand": "forehand",
    "Backhand": "backhand",
    "Smash": "smash",
    "Dropshot": "other",
    "Other": "other",
}

Point = tuple[float, float]


@dataclass
class GroundTruth:
    files: dict[str, StageFile]
    stats: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def label_path(labels_dir: Path, match: str, kind: str) -> Path:
    suffix = "csv" if kind == "shots" else "json"
    return labels_dir / f"2022_BCN_{match}_{kind}.{suffix}"


def _frame_number(file_name: str) -> int:
    return int(re.search(r"(\d+)", file_name).group(1))


def read_coco(path: Path, start: int, end: int) -> tuple[set[int], dict[int, list[dict]]]:
    """Return (labelled frames, annotations by frame) for frames start..end of a COCO file."""
    with path.open("rb") as f:
        frame_of = {
            img["id"]: _frame_number(img["file_name"]) for img in ijson.items(f, "images.item")
        }
    labelled = {fr for fr in frame_of.values() if start <= fr <= end}
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with path.open("rb") as f:
        for ann in ijson.items(f, "annotations.item", use_float=True):
            frame = frame_of[ann["image_id"]]
            # Annotations are sorted by image_id, and image_id grows with the frame number.
            if frame > end:
                break
            if frame >= start:
                by_frame[frame].append(ann)
    return labelled, by_frame


def read_shot_rows(path: Path, start: int, end: int) -> dict[int, str | None]:
    """Shot label per labelled frame in start..end: the class name, or None for no shot."""
    rows: dict[int, str | None] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            frame = _frame_number(row["file_name"])
            if frame > end:
                break
            if frame >= start:
                rows[frame] = row["category"] if row["has_shot"] == "1" else None
    return rows


def _centre(ann: dict) -> Point:
    x, y, w, h = ann["bbox"]
    return x + w / 2, y + h / 2


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _matching_cost(points: list[Point], targets: list[Point]) -> float:
    """Smallest total distance pairing each point with a different target."""
    return min(
        sum(_dist(p, t) for p, t in zip(points, perm, strict=False))
        for perm in itertools.permutations(targets, len(points))
    )


def select_players(people: list[dict], previous: dict[int, Point]) -> list[dict]:
    """Keep at most 4 people (see the module docstring for the rule)."""
    if len(people) <= 4:
        return people
    if len(previous) == 4:
        targets = list(previous.values())
        return list(
            min(
                itertools.combinations(people, 4),
                key=lambda four: _matching_cost([_centre(a) for a in four], targets),
            )
        )
    return sorted(people, key=lambda a: a["bbox"][2] * a["bbox"][3], reverse=True)[:4]


def assign_ids(people: list[dict], previous: dict[int, Point]) -> dict[int, dict]:
    """Provisional player IDs 1-4 (see the module docstring)."""
    by_bottom = sorted(people, key=lambda a: a["bbox"][1] + a["bbox"][3], reverse=True)
    if len(people) == 4 or not previous:
        near = sorted(by_bottom[:2], key=lambda a: _centre(a)[0])
        far = sorted(by_bottom[2:], key=lambda a: _centre(a)[0])
        return dict(zip((1, 2, 3, 4), near + far, strict=False))
    ids = list(previous)
    best = min(
        itertools.permutations(ids, len(people)),
        key=lambda perm: sum(
            _dist(_centre(a), previous[i]) for a, i in zip(people, perm, strict=True)
        ),
    )
    return dict(zip(best, people, strict=True))


def keypoints(flat: list[float]) -> list[Keypoint | None]:
    triples = zip(flat[0::3], flat[1::3], flat[2::3], strict=True)
    return [(x, y, 1.0) if v > 0 else None for x, y, v in triples]


def _players_and_pose(
    frames: range, labelled: set[int], by_frame: dict[int, list[dict]], stats: dict[str, int]
) -> tuple[list[PlayersFrame], list[PoseFrame]]:
    players_frames, pose_frames = [], []
    previous: dict[int, Point] = {}
    for frame in frames:
        if frame not in labelled:
            players_frames.append(PlayersFrame(frame=frame, players=None))
            pose_frames.append(PoseFrame(frame=frame, poses=None))
            continue
        people = by_frame.get(frame, [])
        kept = select_players(people, previous)
        stats["people_dropped"] += len(people) - len(kept)
        ids = assign_ids(kept, previous) if kept else {}
        players, poses = [], []
        for pid, ann in sorted(ids.items()):
            x, y, w, h = ann["bbox"]
            side = "near" if pid <= 2 else "far"
            players.append(PlayerBox(player_id=pid, bbox=(x, y, x + w, y + h), conf=1.0, side=side))
            poses.append(PlayerPose(player_id=pid, keypoints=keypoints(ann["keypoints"])))
        players_frames.append(PlayersFrame(frame=frame, players=players))
        pose_frames.append(PoseFrame(frame=frame, poses=poses))
        if ids:
            previous = {pid: _centre(ann) for pid, ann in ids.items()}
    return players_frames, pose_frames


@dataclass(frozen=True)
class BallLabel:
    """The ground-truth ball of one frame. visible None = frame not labelled."""

    frame: int
    visible: bool | None
    bbox: tuple[float, float, float, float] | None = None  # COCO x, y, w, h (pixels)

    @property
    def centre(self) -> Point | None:
        return _centre({"bbox": self.bbox}) if self.bbox else None


def _ball_labels(
    frames: range,
    labelled: set[int],
    by_frame: dict[int, list[dict]],
    last_ball_frame: int,
    stats: dict[str, int],
) -> list[BallLabel]:
    """One BallLabel per frame. With 2-3 balls, the one closest to the last known ball."""
    out = []
    last: Point | None = None
    for frame in frames:
        if frame not in labelled or frame > last_ball_frame:
            out.append(BallLabel(frame, None))
            continue
        anns = by_frame.get(frame, [])
        if not anns:
            out.append(BallLabel(frame, False))
            continue
        if len(anns) > 1:
            stats["multi_ball_frames"] += 1
        ann = min(anns, key=lambda a: _dist(_centre(a), last)) if last else anns[0]
        last = _centre(ann)
        out.append(BallLabel(frame, True, tuple(ann["bbox"])))
    return out


def _ball(
    frames: range,
    labelled: set[int],
    by_frame: dict[int, list[dict]],
    last_ball_frame: int,
    stats: dict[str, int],
) -> list[BallFrame]:
    out = []
    for b in _ball_labels(frames, labelled, by_frame, last_ball_frame, stats):
        if b.visible:
            x, y = b.centre
            out.append(
                BallFrame(frame=b.frame, x=x, y=y, visible=True, conf=1.0, interpolated=False)
            )
        else:
            out.append(
                BallFrame(
                    frame=b.frame, x=None, y=None, visible=b.visible, conf=None, interpolated=False
                )
            )
    return out


def read_ball_labels(match: str, start: int, end: int, labels_dir: Path) -> list[BallLabel]:
    """Ground-truth balls for frames start..end of a match, with the converter's rules
    (streamed, so long ranges use little memory)."""
    labelled, by_frame = read_coco(label_path(labels_dir, match, "ball"), start, end)
    stats: dict[str, int] = defaultdict(int)
    return _ball_labels(
        range(start, end + 1), labelled, by_frame, MATCHES[match].last_ball_frame, stats
    )


def _runs(frames: range, rows: dict[int, str | None]) -> Iterator[tuple[str, int, int]]:
    """(label, first, last) for each run of consecutive frames with the same shot label."""
    label, first = None, None
    for frame in [*frames, None]:
        current = rows.get(frame) if frame is not None else None
        if label is not None and current != label:
            yield label, first, frame - 1 if frame is not None else frames[-1]
            label = None
        if current is not None and label is None:
            label, first = current, frame


def _hitter(
    first: int,
    last: int,
    ball: dict[int, Point],
    wrists: dict[int, dict[int, tuple[list[Point], float]]],
) -> tuple[int | None, int | None]:
    """(hit_frame, player_id) with the smallest wrist-to-ball distance in first..last.

    wrists[frame][player_id] = (wrist points, bbox height). Distances above
    HITTER_MAX_DIST x bbox height are ignored.
    """
    best: tuple[float, int, int] | None = None
    for frame in range(first, last + 1):
        if frame not in ball:
            continue
        for pid, (points, height) in wrists.get(frame, {}).items():
            for p in points:
                d = _dist(p, ball[frame])
                if d <= HITTER_MAX_DIST * height and (best is None or d < best[0]):
                    best = (d, frame, pid)
    return (best[1], best[2]) if best else (None, None)


def _shots(
    frames: range,
    rows: dict[int, str | None],
    ball_frames: list[BallFrame],
    players_frames: list[PlayersFrame],
    pose_frames: list[PoseFrame],
) -> list[Shot]:
    ball = {b.frame: (b.x, b.y) for b in ball_frames if b.visible}
    heights = {
        f.frame: {b.player_id: b.bbox[3] - b.bbox[1] for b in f.players}
        for f in players_frames
        if f.players
    }
    wrists = {
        p.frame: {
            pose.player_id: (
                [pose.keypoints[i][:2] for i in WRISTS if pose.keypoints[i]],
                heights[p.frame][pose.player_id],
            )
            for pose in p.poses
        }
        for p in pose_frames
        if p.poses
    }
    shots = []
    for shot_id, (label, first, last) in enumerate(_runs(frames, rows)):
        hit_frame, player_id = _hitter(first, last, ball, wrists)
        shots.append(
            Shot(
                shot_id=shot_id,
                player_id=player_id,
                hit_frame=hit_frame,
                start_frame=first,
                end_frame=last,
                shot_type=SHOT_TYPES[label],
                conf=1.0,
                original_label=label,
            )
        )
    return shots


def convert_labels(
    match: str, start: int, end: int, labels_dir: Path, video: VideoMeta
) -> GroundTruth:
    """Build the contract files for frames start..end (inclusive) without writing them."""
    info = MATCHES[match]
    frames = range(start, end + 1)
    stats: dict[str, Any] = defaultdict(int)
    gt = GroundTruth(files={}, stats=stats)

    labelled, by_frame = read_coco(label_path(labels_dir, match, "pose"), start, end)
    players_frames, pose_frames = _players_and_pose(frames, labelled, by_frame, stats)
    del by_frame
    gt.files["players.json"] = PlayersFile(video=video, frames=players_frames)
    gt.files["pose.json"] = PoseFile(video=video, frames=pose_frames)

    labelled, by_frame = read_coco(label_path(labels_dir, match, "ball"), start, end)
    ball_frames = _ball(frames, labelled, by_frame, info.last_ball_frame, stats)
    gt.files["ball.json"] = BallFile(video=video, frames=ball_frames)

    stats["frames"] = len(frames)
    stats["unlabelled_frames"] = sum(1 for f in players_frames if f.players is None)
    if end > info.last_shot_frame:
        gt.notes.append(
            f"shots.json not written: shots are only labelled up to frame {info.last_shot_frame}"
        )
        return gt
    rows = read_shot_rows(label_path(labels_dir, match, "shots"), start, end)
    shots = _shots(frames, rows, ball_frames, players_frames, pose_frames)
    gt.files["shots.json"] = ShotsFile(video=video, shots=shots)
    stats["shots"] = len(shots)
    stats["shots_without_hitter"] = sum(1 for s in shots if s.player_id is None)
    return gt


def convert(
    match: str,
    start: int,
    end: int,
    out_dir: str | Path,
    dataset_root: str | Path | None = None,
    video: str | Path | None = None,
) -> GroundTruth:
    """Convert frames start..end of a match, write the files to out_dir and validate them."""
    if match not in MATCHES:
        raise ValueError(f"unknown match {match!r}, expected one of {sorted(MATCHES)}")
    root = Path(dataset_root) if dataset_root else config.dataset_root()
    video = Path(video) if video else root / f"2022_BCN_{match}.mp4"
    gt = convert_labels(match, start, end, root / "labels", read_video_meta(video, start, end))

    out_dir = Path(out_dir)
    stale = out_dir / "shots.json"
    if "shots.json" not in gt.files and stale.exists():
        stale.unlink()
        gt.notes.append(f"removed stale {stale}")
    for name, file in gt.files.items():
        file.save(out_dir / name)
    validate_match(out_dir)
    return gt
