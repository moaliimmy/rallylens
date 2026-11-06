"""Ball model part 1: frame extraction, dataset, TrackNet, evaluation, training, YOLO export.
Small and CPU-only (synthetic frames or the sample clip)."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from pipeline.ball.data import BallDataset, read_labels, split_ranges
from pipeline.ball.evaluate import match_predictions
from pipeline.ball.frames import extract
from pipeline.ball.tracknet import TrackNet, decode_heatmap
from pipeline.ball.train import cosine_lr, focal_loss, load_cfg, pick_epochs, train, wbce_loss
from pipeline.ball.yolo_eval import evaluate_yolo
from pipeline.ball.yolo_export import export
from pipeline.data.padeltracker import convert_labels, read_ball_labels
from pipeline.video import read_video_meta

DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "sample_5s.mp4"
W, H = 64, 32


def make_frames(root: Path, labels: dict[int, tuple], match: str = "FinalF_1") -> Path:
    """Synthetic extracted frames: grey background with a white 3x3 ball at the label."""
    mdir = root / match
    mdir.mkdir(parents=True)
    with (mdir / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "visible", "x", "y"])
        for frame, lab in sorted(labels.items()):
            img = np.full((H, W, 3), 90, np.uint8)
            if lab is None:
                w.writerow([frame, "", "", ""])
            elif lab is False:
                w.writerow([frame, 0, "", ""])
            else:
                x, y = lab
                img[y - 1 : y + 2, x - 1 : x + 2] = 255
                w.writerow([frame, 1, x, y])
            cv2.imwrite(str(mdir / f"frame_{frame:06d}.jpg"), img)
    return root


def moving_ball(n: int) -> dict[int, tuple]:
    return {f: (8 + 2 * f % 48, 10 + f % 12) for f in range(n)}


# --- ground truth + extraction ---------------------------------------------------------


def test_read_ball_labels_matches_converter() -> None:
    meta = read_video_meta(SAMPLE, 0, 149)
    gt = convert_labels("FinalF_1", 0, 149, DATA / "labels", meta).files["ball.json"]
    labels = read_ball_labels("FinalF_1", 0, 149, DATA / "labels")
    for b, f in zip(labels, gt.frames, strict=True):
        assert (b.frame, b.visible) == (f.frame, f.visible)
        if b.visible:
            assert b.centre == pytest.approx((f.x, f.y))


def test_extract_writes_scaled_labels_and_resumes(tmp_path) -> None:
    counts = extract(SAMPLE, "FinalF_1", 0, 9, tmp_path, DATA / "labels", (64, 36))
    assert counts["frames_written"] == 10
    mdir = tmp_path / "FinalF_1"
    assert cv2.imread(str(mdir / "frame_000009.jpg")).shape == (36, 64, 3)
    labels = read_labels(mdir / "labels.csv")
    first = read_ball_labels("FinalF_1", 0, 0, DATA / "labels")[0]
    assert labels[0][1] == pytest.approx(first.centre[0] * 64 / 1920, abs=0.01)
    assert labels[0][2] == pytest.approx(first.centre[1] * 36 / 1080, abs=0.01)
    (mdir / "frame_000004.jpg").unlink()  # an interrupted run
    again = extract(SAMPLE, "FinalF_1", 0, 9, tmp_path, DATA / "labels", (64, 36))
    assert (again["frames_written"], again["frames_skipped"]) == (1, 9)


# --- dataset ---------------------------------------------------------------------------


def test_sample_is_three_frames_with_target_for_the_last(tmp_path) -> None:
    labels = moving_ball(10)
    ds = BallDataset(make_frames(tmp_path, labels), ranges={"FinalF_1": [[0, 9]]}, sigma=1.5)
    assert [t for _, t in ds.samples] == list(range(2, 10))  # t-2 must be in the range
    x, heat, meta = ds[0]
    assert x.shape == (9, H, W) and heat.shape == (1, H, W)
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    py, px = np.unravel_index(int(heat[0].argmax()), (H, W))
    assert (px, py) == labels[2] and meta["frame"] == 2 and meta["visible"]
    # the ball is brightest in the last 3 channels at the target's position
    assert float(x[6:, py, px].mean()) > 0.9


def test_unlabelled_targets_skipped_no_ball_is_empty_heatmap(tmp_path) -> None:
    labels = {**moving_ball(8), 5: None, 6: False}
    ds = BallDataset(make_frames(tmp_path, labels), ranges={"FinalF_1": [[0, 7]]})
    frames = [t for _, t in ds.samples]
    assert 5 not in frames and 6 in frames
    _, heat, meta = ds[frames.index(6)]
    assert float(heat.max()) == 0.0 and not meta["visible"]


def test_samples_never_cross_a_range_start(tmp_path) -> None:
    ds = BallDataset(
        make_frames(tmp_path, moving_ball(20)), ranges={"FinalF_1": [[0, 6], [10, 19]]}
    )
    assert [t for _, t in ds.samples] == [2, 3, 4, 5, 6] + list(range(12, 20))


def test_flip_moves_the_target(tmp_path) -> None:
    labels = {f: (10, 8) for f in range(3)}
    ds = BallDataset(make_frames(tmp_path, labels), ranges={"FinalF_1": [[0, 2]]}, augment=True)
    xs = set()
    for seed in range(12):
        torch.manual_seed(seed)
        _, heat, meta = ds[0]
        px = int(heat[0].argmax()) % W
        assert px == round(meta["x"])  # heatmap and meta agree
        xs.add(px)
    assert xs == {10, W - 1 - 10}


def test_test_split_refused_and_splits_read() -> None:
    with pytest.raises(ValueError, match="final evaluation"):
        BallDataset("unused", splits=["test"])
    assert split_ranges(["val"])["FinalF_1"] == [[14034, 17021]]
    assert split_ranges(["test"], "cross_match/FinalF_1_to_FinalM_1") == {"FinalM_1": [[0, 20099]]}


# --- model + decoding + metrics --------------------------------------------------------


def test_tracknet_shapes() -> None:
    model = TrackNet(in_frames=3, base=4)
    assert model(torch.rand(2, 9, 32, 64)).shape == (2, 1, 32, 64)


def test_decode_heatmap_subpixel_and_threshold() -> None:
    heat = np.zeros((32, 64), np.float32)
    heat[10, 20] = heat[10, 21] = 0.9  # centre between two pixels
    heat[20, 50] = 0.6  # a weaker second blob is ignored
    x, y, conf = decode_heatmap(heat, 0.5)
    assert (x, y, conf) == (pytest.approx(20.5), pytest.approx(10.0), pytest.approx(0.9))
    assert decode_heatmap(heat * 0.5, 0.5) is None


def test_match_predictions_counts() -> None:
    preds = [(10, 10), (30, 10), None, None, (5, 5)]
    targets = [(True, 12, 10), (True, 10, 10), (True, 1, 1), (False, -1, -1), (False, -1, -1)]
    m = match_predictions(preds, targets, 4)
    assert m["counts"] == {"tp": 1, "fp_far": 1, "fn": 1, "tn": 1, "fp_no_ball": 1}
    assert m["precision"] == pytest.approx(1 / 3) and m["recall"] == pytest.approx(1 / 2)
    assert m["visible"]["precision"] == pytest.approx(1 / 2)
    assert m["not_visible"] == {"frames": 2, "false_alarm_rate": 0.5}


def test_losses_prefer_the_right_heatmap() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 4, 4] = 1.0
    good = torch.full_like(target, -6.0)
    good[0, 0, 4, 4] = 6.0
    bad = -good
    for loss in (wbce_loss, focal_loss):
        assert loss(good, target) < loss(bad, target)


# --- training + YOLO export ------------------------------------------------------------


def tiny_cfg(**train_overrides) -> dict:
    cfg = load_cfg()
    cfg["model"]["base"] = 4
    cfg["train"].update(batch=2, num_workers=0, device="cpu", probe_iters=2, augment=False)
    cfg["train"].update(train_overrides)
    cfg["ranges"] = {"train": {"FinalF_1": [[0, 11]]}, "val": {"FinalF_1": [[12, 15]]}}
    return cfg


def test_train_saves_best_and_last_every_epoch(tmp_path) -> None:
    frames = make_frames(tmp_path / "frames", moving_ball(16))
    result = train(tiny_cfg(epochs=2), frames, tmp_path / "ckpt")
    assert result["finished"] and result["iter"] == result["total_iters"] == 10  # 5 x 2
    best = torch.load(result["checkpoint"], weights_only=False)
    assert "4px" in best["val"] and best["cfg"]["model"]["base"] == 4
    last = torch.load(result["last"], weights_only=False)
    assert (last["epoch"], last["step"], last["finished"]) == (2, 0, True)


def test_time_guard_stops_cleanly_and_resume_matches_one_run(tmp_path) -> None:
    frames = make_frames(tmp_path / "frames", moving_ball(16))
    whole = train(tiny_cfg(epochs=2), frames, tmp_path / "whole")
    cut = train(tiny_cfg(epochs=2, time_limit_hours=1e-9), frames, tmp_path / "cut")
    assert cut["stopped"] == "time limit" and not cut["finished"]
    assert cut["iter"] == 3  # stopped mid-epoch, right after timing was measured
    last = torch.load(cut["last"], weights_only=False)
    assert (last["epoch"], last["step"]) == (0, 3)
    resumed = train(tiny_cfg(), frames, tmp_path / "cut", resume=cut["last"])
    assert resumed["finished"] and resumed["iter"] == 10
    a = torch.load(whole["last"], weights_only=False)["model"]
    b = torch.load(resumed["last"], weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k].float(), b[k].float(), atol=1e-5), k


def test_auto_epochs_and_schedule() -> None:
    assert pick_epochs(8 * 3600, 1700) == 16 and pick_epochs(10, 1000) == 1
    assert cosine_lr(1e-3, 0, None) == 1e-3 == cosine_lr(1e-3, 0, 100)
    assert cosine_lr(1e-3, 50, 100) == pytest.approx(5e-4) and cosine_lr(1e-3, 100, 100) == 0


def test_auto_epochs_run(tmp_path) -> None:
    frames = make_frames(tmp_path / "frames", moving_ball(16))
    result = train(tiny_cfg(epochs="auto", target_hours=1e-9), frames, tmp_path / "ckpt")
    assert result["epochs"] == 1 and result["iter"] == 5 and result["finished"]


def test_yolo_eval_uses_tracknet_targets_and_scales(tmp_path) -> None:
    extract(SAMPLE, "FinalF_1", 0, 20, tmp_path, DATA / "labels", (512, 288))
    ds = BallDataset(tmp_path, ranges={"FinalF_1": [[0, 20]]})
    truth = {b.frame: b for b in read_ball_labels("FinalF_1", 0, 20, DATA / "labels")}
    seen = []

    def perfect(img):  # a detector that knows the answer, in 1280x720 pixels
        assert img.shape == (720, 1280, 3)
        b = truth[[t for _, t in ds.samples][len(seen)]]
        seen.append(b.frame)
        return (b.centre[0] * 1280 / 1920, b.centre[1] * 720 / 1080, 0.9) if b.visible else None

    m = evaluate_yolo(perfect, ds, {"FinalF_1": SAMPLE}, (1280, 720))
    assert m["samples"] == len(ds) == len(seen)
    assert m["4px"]["f1"] == 1.0 and m["4px"]["not_visible"]["false_alarm_rate"] == 0.0
    assert m["by_conf"]["0.7"]["f1_4px"] == 1.0 and m["ms_per_frame"] is not None


def test_yolo_export_boxes_and_negatives(tmp_path) -> None:
    sets = {"train": [[0, 9]], "val": [[10, 19]]}
    counts = export(
        SAMPLE, "FinalF_1", DATA / "labels", tmp_path, sets, every=1, size=(640, 360), neg_ratio=1.0
    )
    labels = read_ball_labels("FinalF_1", 0, 19, DATA / "labels")
    assert counts["positives"] + counts["negatives"] == sum(b.visible is not None for b in labels)
    b = next(b for b in labels if b.visible)
    line = (tmp_path / "labels" / "train" / f"FinalF_1_{b.frame:06d}.txt").read_text().split()
    cx, cy = b.centre
    assert line[0] == "0"
    assert float(line[1]) == pytest.approx(cx / 1920, abs=1e-5)
    assert float(line[2]) == pytest.approx(cy / 1080, abs=1e-5)
    assert float(line[3]) * 640 >= 8.0  # at least min_box_px
    assert (tmp_path / "images" / "val" / "FinalF_1_000010.jpg").exists()
    with pytest.raises(ValueError):
        export(SAMPLE, "FinalF_1", DATA / "labels", tmp_path, {"test": [[0, 9]]})
