import csv
import json
from pathlib import Path

from pipeline.data.padeltracker import convert, convert_labels
from pipeline.schemas import VideoMeta, validate_match

DATA = Path(__file__).parent / "data"


def test_convert_sample_clip(tmp_path) -> None:
    gt = convert("FinalF_1", 0, 149, tmp_path, dataset_root=DATA, video=DATA / "sample_5s.mp4")
    assert set(validate_match(tmp_path)) == {"players.json", "ball.json", "pose.json", "shots.json"}

    players = gt.files["players.json"].frames
    assert len(players) == 150
    assert all([p.player_id for p in f.players] == [1, 2, 3, 4] for f in players)

    raw = json.loads((DATA / "labels" / "2022_BCN_FinalF_1_pose.json").read_text(encoding="utf-8"))
    raw_missing = sum(a["keypoints"][2::3].count(0) for a in raw["annotations"])
    poses = gt.files["pose.json"].frames
    assert sum(p.keypoints.count(None) for f in poses for p in f.poses) == raw_missing

    shots = gt.files["shots.json"].shots
    assert shots and all(s.original_label for s in shots)
    assert [s.shot_type for s in shots] == [s.original_label.lower() for s in shots]


# Synthetic FinalM-style labels: frames 325-389 missing, a spectator, three balls.

NEAR_LEFT = [600, 650, 50, 200]
NEAR_RIGHT = [1300, 650, 50, 200]
FAR_LEFT = [800, 250, 40, 100]
FAR_RIGHT = [1150, 250, 40, 100]
SPECTATOR = [1818, 290, 80, 83]  # bigger than a far player, at the image edge
FRAMES = [*range(320, 325), *range(390, 393), *range(21_471, 21_475)]


def person(bbox: list[float]) -> dict:
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    kps = [cx, cy, 0] + [cx, cy, 2] * 16  # nose not visible
    return {"bbox": bbox, "keypoints": kps, "category_id": 1}


def ball(x: float, y: float) -> dict:
    return {"bbox": [x - 4, y - 4, 8, 8], "category_id": 1}


def write_coco(path: Path, anns_by_frame: dict[int, list[dict]]) -> None:
    images, annotations = [], []
    for image_id, frame in enumerate(FRAMES, start=1):
        images.append({"id": image_id, "file_name": f"frame_{frame:06d}.PNG"})
        for ann in anns_by_frame.get(frame, []):
            annotations.append({**ann, "id": len(annotations) + 1, "image_id": image_id})
    path.write_text(json.dumps({"images": images, "annotations": annotations}), encoding="utf-8")


def synthetic_labels(labels: Path) -> None:
    labels.mkdir()
    four = [person(b) for b in (FAR_RIGHT, NEAR_LEFT, FAR_LEFT, NEAR_RIGHT)]  # unordered
    people = {f: four for f in FRAMES}
    people[391] = [*four[:2], person(SPECTATOR), *four[2:]]
    write_coco(labels / "2022_BCN_FinalM_1_pose.json", people)

    hitter = (1325.0, 750.0)  # centre (and wrists) of the near-right player
    balls = {f: [ball(*hitter)] for f in FRAMES if f != 324}
    balls[391] = [ball(100, 100), ball(1330, 752), ball(1800, 900)]
    write_coco(labels / "2022_BCN_FinalM_1_ball.json", balls)

    with (labels / "2022_BCN_FinalM_1_shots.csv").open("w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["file_name", "has_shot", "category"])
        for frame in FRAMES:
            shot = 390 <= frame <= 392
            w.writerow([f"frame_{frame:06d}.PNG", int(shot), "Dropshot" if shot else 0])


def video(start: int, end: int) -> VideoMeta:
    return VideoMeta(
        path="x.mp4", fps=30, width=1920, height=1080, start_frame=start, n_frames=end - start + 1
    )


def test_missing_frames_spectator_and_multiple_balls(tmp_path) -> None:
    synthetic_labels(tmp_path / "labels")
    gt = convert_labels("FinalM_1", 320, 392, tmp_path / "labels", video(320, 392))
    for name, file in gt.files.items():
        file.save(tmp_path / "out" / name)
    validate_match(tmp_path / "out")

    players = {f.frame: f.players for f in gt.files["players.json"].frames}
    poses = {f.frame: f.poses for f in gt.files["pose.json"].frames}
    balls = {f.frame: f for f in gt.files["ball.json"].frames}
    assert all(players[f] is None and poses[f] is None for f in range(325, 390))
    assert all(balls[f].visible is None for f in range(325, 390))

    assert gt.stats["people_dropped"] == 1
    by_id = {p.player_id: p.bbox for p in players[391]}
    assert by_id[2] == (1300, 650, 1350, 850)
    assert SPECTATOR[0] not in [b[0] for b in by_id.values()]
    assert all(p.keypoints[0] is None for p in poses[391])

    assert balls[324].visible is False and balls[324].x is None
    assert (balls[391].x, balls[391].y) == (1330, 752)

    (shot,) = gt.files["shots.json"].shots
    assert (shot.shot_type, shot.original_label) == ("other", "Dropshot")
    assert shot.player_id == 2 and 390 <= shot.hit_frame <= 392


def test_ball_unlabelled_after_last_labelled_frame(tmp_path) -> None:
    synthetic_labels(tmp_path / "labels")
    gt = convert_labels("FinalM_1", 21_471, 21_474, tmp_path / "labels", video(21_471, 21_474))
    visible = [f.visible for f in gt.files["ball.json"].frames]
    assert visible == [True, True, None, None]
    assert "shots.json" not in gt.files and gt.notes


def test_no_hitter_when_ball_far_from_every_wrist(tmp_path) -> None:
    synthetic_labels(tmp_path / "labels")
    # Mid-court ball: >0.5 x bbox height from every wrist (near 200 px, far 100 px tall).
    write_coco(
        tmp_path / "labels" / "2022_BCN_FinalM_1_ball.json", {f: [ball(960, 540)] for f in FRAMES}
    )
    gt = convert_labels("FinalM_1", 320, 392, tmp_path / "labels", video(320, 392))
    (shot,) = gt.files["shots.json"].shots
    assert shot.player_id is None and shot.hit_frame is None
    assert gt.stats["shots_without_hitter"] == 1
