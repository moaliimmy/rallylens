import pytest

from pipeline.pose.estimate import crop_box, pick_person, to_keypoints
from pipeline.pose.evaluate import pck
from pipeline.schemas import (
    PlayerBox,
    PlayerPose,
    PlayersFile,
    PlayersFrame,
    PoseFile,
    PoseFrame,
    VideoMeta,
)


def test_crop_box_pads_and_clamps() -> None:
    assert crop_box((100, 100, 200, 300), 1920, 1080, 0.1) == (90, 80, 211, 321)
    assert crop_box((5, 5, 105, 205), 1920, 1080, 0.2) == (0, 0, 126, 246)
    assert crop_box((1900, 1000, 1920, 1080), 1920, 1080, 0.5)[2:] == (1920, 1080)


def test_pick_person_by_overlap() -> None:
    target = (20, 20, 70, 170)
    boxes = [(0, 0, 30, 60), (22, 18, 72, 168), (60, 100, 90, 190)]
    assert pick_person(boxes, target) == 1
    assert pick_person([], target) is None
    assert pick_person([(200, 200, 210, 210)], target) is None


def test_to_keypoints_offset_and_threshold() -> None:
    kps = to_keypoints([[1, 2], [3, 4]], [0.9, 0.1], (100, 50), min_conf=0.3)
    assert kps == [(101, 52, 0.9), None]


VIDEO = VideoMeta(path="x.mp4", fps=30, width=1920, height=1080, n_frames=2)
NEAR = PlayerBox(player_id=1, bbox=(100, 500, 200, 700), conf=1, side="near")  # 200 px tall
FAR = PlayerBox(player_id=3, bbox=(900, 200, 950, 300), conf=1, side="far")  # 100 px tall


def kps(x: float, y: float, missing: int = 0) -> list:
    return [None] * missing + [(x, y, 1.0)] * (17 - missing)


def test_pck_pairs_by_box_and_splits_near_far() -> None:
    gt_players = PlayersFile(
        video=VIDEO, frames=[PlayersFrame(frame=f, players=[NEAR, FAR]) for f in (0, 1)]
    )
    gt_pose = PoseFile(
        video=VIDEO,
        frames=[
            PoseFrame(frame=f, poses=[PlayerPose(player_id=1, keypoints=kps(150, 600, 1)),
                                      PlayerPose(player_id=3, keypoints=kps(925, 250))])
            for f in (0, 1)
        ],
    )  # fmt: skip
    # Predicted IDs differ from GT (2 and 4) - pairing is by box, not ID.
    pred_players = PlayersFile(
        video=VIDEO,
        frames=[
            PlayersFrame(frame=0, players=[NEAR.model_copy(update={"player_id": 2}),
                                           FAR.model_copy(update={"player_id": 4})]),
            PlayersFrame(frame=1, players=None),  # not processed: skipped
        ],
    )  # fmt: skip
    pred_pose = PoseFile(
        video=VIDEO,
        frames=[
            PoseFrame(frame=0, poses=[PlayerPose(player_id=2, keypoints=kps(150 + 39, 600)),
                                      PlayerPose(player_id=4, keypoints=kps(925 + 21, 250))]),
            PoseFrame(frame=1, poses=None),
        ],
    )  # fmt: skip
    m = pck(pred_pose, pred_players, gt_pose, gt_players, alpha=0.2)
    assert m["frames"] == 1
    assert m["near"] == 1  # 39 px <= 0.2 x 200
    assert m["far"] == 0  # 21 px > 0.2 x 100
    assert m["keypoints_evaluated"] == 16 + 17  # GT null keypoint not counted
    assert m["pck"] == pytest.approx(16 / 33)
    assert m["paired_pct"] == 100
