import math

import pytest

from pipeline.players.evaluate import average_precision, evaluate, id_changes, iou
from pipeline.schemas import PlayerBox, PlayersFile, PlayersFrame, VideoMeta

N = 5
VIDEO = VideoMeta(path="x.mp4", fps=30, width=1920, height=1080, n_frames=N)
BOXES = {
    1: ((600, 650, 650, 850), "near"),
    2: ((1300, 650, 1350, 850), "near"),
    3: ((800, 250, 840, 350), "far"),
    4: ((1150, 250, 1190, 350), "far"),
}


def frame(i: int, ids: dict[int, int] | None = None, drop: int | None = None, extra=None):
    """Players for frame i; ids maps GT position -> player_id written out."""
    ids = ids or {k: k for k in BOXES}
    boxes = [
        PlayerBox(player_id=ids[k], bbox=b, conf=0.9, side=s)
        for k, (b, s) in BOXES.items()
        if k != drop
    ]
    return PlayersFrame(frame=i, players=boxes + (extra or []))


def file(frames) -> PlayersFile:
    return PlayersFile(video=VIDEO, frames=frames)


GT = file([frame(i) for i in range(N)])


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0


def test_perfect_prediction() -> None:
    m = evaluate(GT, GT)
    for key in ("all", "near", "far"):
        assert m[key]["precision"] == m[key]["recall"] == m[key]["ap50"] == 1
    assert m["exactly_4_pct"] == 100
    assert "id_changes" not in m  # only with identity labels
    assert id_changes(GT, GT)["id_changes"] == {1: 0, 2: 0, 3: 0, 4: 0}


def test_missed_and_false_boxes() -> None:
    fp = PlayerBox(player_id=4, bbox=(10, 10, 50, 100), conf=0.3, side="far")
    last = frame(N - 1, drop=4, extra=[fp])  # far player 4 missed, a false box instead
    pred = file([frame(0, drop=1), *[frame(i) for i in range(1, N - 1)], last])
    m = evaluate(pred, GT)
    assert m["near"]["recall"] == pytest.approx(9 / 10)
    assert m["far"]["recall"] == pytest.approx(9 / 10)
    assert m["all"]["precision"] == pytest.approx(18 / 19)
    assert m["far"]["precision"] == pytest.approx(9 / 10)
    assert m["exactly_4_pct"] == pytest.approx(80)


def test_id_swap_counted_per_player() -> None:
    swap = {1: 2, 2: 1, 3: 3, 4: 4}
    pred = file([frame(0), frame(1), frame(2, ids=swap), frame(3, ids=swap), frame(4, ids=swap)])
    # In these tests the GT ids are true identities, so GT can serve as identity labels.
    assert id_changes(pred, GT)["id_changes"] == {1: 1, 2: 1, 3: 0, 4: 0}
    assert evaluate(pred, GT)["all"]["recall"] == 1  # detection metrics don't depend on IDs


def test_unprocessed_pred_frames_skipped() -> None:
    pred = file(
        [PlayersFrame(frame=i, players=None) if i % 2 else f for i, f in enumerate(GT.frames)]
    )
    m = evaluate(pred, GT)
    assert m["frames"] == 3 and m["all"]["recall"] == 1


def test_unlabelled_gt_frames_skipped() -> None:
    gt = file([PlayersFrame(frame=0, players=None), *[frame(i) for i in range(1, N)]])
    m = evaluate(file([PlayersFrame(frame=0, players=[]), *GT.frames[1:]]), gt)
    assert m["frames"] == N - 1 and m["all"]["recall"] == 1


def test_average_precision_edge_cases() -> None:
    assert average_precision([], 3) == 0
    assert math.isnan(average_precision([(0.9, False)], 0))
    assert average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(
        0.5 + 0.5 * 2 / 3
    )
