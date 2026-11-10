"""Shot classification (pipeline/shots/): candidates, features, labels, models, stage."""

import numpy as np
import pytest

from pipeline.schemas import (
    BallFrame,
    CourtFrame,
    CourtPlayer,
    PlayerBox,
    PlayerPose,
    PlayersFrame,
    PoseFrame,
    ShotsFile,
    VideoMeta,
)
from pipeline.shots.candidates import CLASSES, GTShot, event_config, labels_for, propose
from pipeline.shots.context import from_frames
from pipeline.shots.dataset import split_blocks
from pipeline.shots.dropshot import DropshotConfig, check
from pipeline.shots.features import (
    BALL_CH,
    HIP_CH,
    N_CH,
    N_STATIC,
    FeatureConfig,
    extract,
    mirror,
    summary,
)
from pipeline.shots.models import (
    ShotModel,
    decide,
    fit_tree,
    gru_shot_model,
    make_tree,
    train_gru,
)
from pipeline.shots.stage import ShotsStage

L_HIP, R_HIP, L_SH, L_WR, R_WR = 11, 12, 5, 9, 10
HIT_T = 1.0
WRIST = (560.0, 500.0)


def body(dx: float = 0.0) -> list:
    """17 keypoints: hips at y 600 (x 490 / 510), shoulders at y 500 (torso 100 px),
    right wrist at WRIST (+dx), everything else near the hips."""
    kp = [(500.0 + dx, 550.0, 0.9)] * 17
    kp[L_HIP], kp[R_HIP] = (490.0 + dx, 600.0, 0.9), (510.0 + dx, 600.0, 0.9)
    kp[L_SH], kp[6] = (480.0 + dx, 500.0, 0.9), (520.0 + dx, 500.0, 0.9)
    kp[L_WR], kp[R_WR] = (450.0 + dx, 560.0, 0.9), (WRIST[0] + dx, WRIST[1], 0.9)
    return kp


def ball_at(t: float) -> tuple[float, float]:
    """Comes in from the upper right to the wrist at HIT_T, leaves up and to the left."""
    if t <= HIT_T:
        return WRIST[0] + 600 * (HIT_T - t), WRIST[1] - 300 * (HIT_T - t)
    return WRIST[0] - 400 * (t - HIT_T), WRIST[1] - 700 * (t - HIT_T)


def scene(fps: float = 30.0, seconds: float = 2.0, side: str = "near", moving: bool = False):
    n = int(round(seconds * fps)) + 1
    frames, times = list(range(n)), [i / fps for i in range(n)]
    players, pose, ball, court = [], [], [], []
    for f, t in zip(frames, times, strict=True):
        dx = 100 * t if moving else 0.0
        box = PlayerBox(player_id=1, bbox=(450 + dx, 350, 550 + dx, 750), conf=0.9, side=side)
        players.append(PlayersFrame(frame=f, players=[box]))
        pose.append(PoseFrame(frame=f, poses=[PlayerPose(player_id=1, keypoints=body(dx))]))
        x, y = ball_at(t)
        ball.append(BallFrame(frame=f, x=x, y=y, visible=True, conf=0.9, interpolated=False))
        court.append(CourtFrame(frame=f, players=[CourtPlayer(player_id=1, x=7.0, y=17.0)],
                                ball=None))  # fmt: skip
    video = VideoMeta(path="v.mp4", fps=fps, width=1920, height=1080, n_frames=n)
    return frames, times, players, pose, ball, court, video


def arrays_of(**kw):
    frames, times, players, pose, ball, court, video = scene(**kw)
    return from_frames(frames, times, players, pose, ball, court, video=video)


def cand(**kw):
    c = {"t": HIT_T, "frame": 30, "x": WRIST[0], "y": WRIST[1], "player_id": 1, "side": "near",
         "s_in": 670.0, "s_out": 806.0, "speedup": 1.2, "turn_deg": 90.0, "wrist_rel": 0.0,
         "parabola_px": 5.0, "prev_dt": 1.0}  # fmt: skip
    return {**c, **kw}


# candidates and labels


def test_propose_finds_the_hit_at_the_wrist() -> None:
    cands = propose(arrays_of(), event_config())
    assert len(cands) == 1
    c = cands[0]
    assert abs(c["t"] - HIT_T) < 0.05 and c["player_id"] == 1 and c["side"] == "near"
    assert c["prev_dt"] == np.inf


def test_labels_one_to_one_within_tolerance_and_none() -> None:
    shots = [
        GTShot(98, 110, 100, "forehand", "Forehand"),
        GTShot(200, 215, None, "other", "Dropshot"),  # no hit frame: anywhere in the shot
    ]
    labels, matched = labels_for([99, 101, 150, 203, 219], shots, tol=3)
    assert labels == ["forehand", "none", "none", "other", "none"]  # 101: 100 is taken by 99
    assert matched == [0, None, None, 1, None]
    assert shots[1].original_label == "Dropshot" and "dropshot" not in CLASSES


def test_split_blocks_refuse_test() -> None:
    blocks = split_blocks("FinalF_1", ["train", "val"])
    assert blocks["train"][0] == 0 and blocks["val"][0] > blocks["train"][1]
    with pytest.raises(ValueError, match="test"):
        split_blocks("FinalF_1", ["train", "test"])


# features


def test_features_normalised_to_the_body() -> None:
    seq, static = extract(arrays_of(), cand(), FeatureConfig())
    assert seq.shape == (16, N_CH) and static.shape == (N_STATIC,)
    k = seq.reshape(16, -1)[:, : 3 * 17].reshape(16, 17, 3)
    assert np.allclose(k[:, L_HIP, :2], [-0.1, 0.0], atol=1e-5)  # hips centred, torso = 1
    assert np.allclose(k[:, R_HIP, :2], [0.1, 0.0], atol=1e-5)
    assert np.allclose(k[:, L_SH, 1], -1.0, atol=1e-5)
    assert np.allclose(k[:, :, 2], 0.9, atol=1e-5)
    st = FeatureConfig().step_times()
    at = int(np.argmin(np.abs(st)))
    bx, by = ball_at(HIT_T + st[at])
    rel = [(bx - 500.0) / 100.0, (by - 600.0) / 100.0]  # ball - hip, torso units
    assert np.allclose(seq[at, BALL_CH : BALL_CH + 2], rel, atol=1e-3)
    assert seq[:, BALL_CH + 4].all()


def test_far_player_mirrored_without_swapping_left_right() -> None:
    near, s_near = extract(arrays_of(side="near"), cand(), FeatureConfig())
    far, s_far = extract(arrays_of(side="far"), cand(side="far"), FeatureConfig())
    kn, kf = near[:, :51].reshape(16, 17, 3), far[:, :51].reshape(16, 17, 3)
    assert np.allclose(kf[:, :, 0], -kn[:, :, 0])  # x mirrored ...
    assert np.allclose(kf[:, :, 1:], kn[:, :, 1:])  # ... y and conf unchanged
    assert np.allclose(kf[:, R_WR, 0], -kn[:, R_WR, 0])  # right wrist stays the right wrist
    assert np.allclose(far[:, BALL_CH], -near[:, BALL_CH])
    assert s_far[0] == 1 and s_near[0] == 0 and s_far[1] == -s_near[1]


def test_features_depend_on_time_not_frame_rate() -> None:
    a = extract(arrays_of(fps=30, moving=True), cand(), FeatureConfig())
    b = extract(arrays_of(fps=15, moving=True), cand(frame=15), FeatureConfig())
    assert np.allclose(a[0], b[0], atol=1e-4)
    assert np.allclose(a[1], b[1], atol=1e-4)
    assert np.abs(a[0][:, HIP_CH]).max() > 0.1  # the player moved: footwork channel


def test_summary_shape_and_mirror() -> None:
    rng = np.random.default_rng(0)
    seq = rng.normal(size=(5, 16, N_CH)).astype(np.float32)
    static = rng.normal(size=(5, N_STATIC)).astype(np.float32)
    assert summary(seq, static, FeatureConfig()).shape == (5, 6 * N_CH + N_STATIC)
    m, ms = mirror(seq, static)
    k, km = seq[..., :51].reshape(5, 16, 17, 3), m[..., :51].reshape(5, 16, 17, 3)
    assert np.allclose(km[..., L_WR, 0], -k[..., R_WR, 0])  # swapped and mirrored
    assert np.allclose(km[..., L_WR, 1:], k[..., R_WR, 1:])
    back, bs = mirror(m, ms)
    assert np.allclose(back, seq) and np.allclose(bs, static)


# models


def toy_data(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(CLASSES), n)
    seq = rng.normal(0, 0.1, (n, 16, N_CH)).astype(np.float32)
    seq[:, :, 0] += y[:, None]  # learnable
    static = rng.normal(0, 0.1, (n, N_STATIC)).astype(np.float32)
    return seq, static, y


@pytest.mark.parametrize("kind", ["rf", "xgb"])
def test_tree_models_fit_save_load(kind, tmp_path) -> None:
    seq, static, y = toy_data()
    fcfg = FeatureConfig()
    params = {"n_estimators": 20}
    model = fit_tree(make_tree(kind, params), summary(seq, static, fcfg), y)
    ShotModel(kind, vars(fcfg), model=model).save(tmp_path / "m.joblib")
    p = ShotModel.load(tmp_path / "m.joblib").predict_proba(seq, static)
    assert p.shape == (len(y), len(CLASSES)) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert (p.argmax(1) == y).mean() > 0.9


def test_gru_trains_and_round_trips(tmp_path) -> None:
    seq, static, y = toy_data()
    p = {"hidden": 16, "dropout": 0.0, "epochs": 2, "batch": 32, "lr": 0.01, "weight_decay": 0.0,
         "noise": 0.01, "time_shift": 1, "mirror_p": 0.5, "device": "cpu"}  # fmt: skip
    net = train_gru((seq, static, y), (seq, static, y), p, lambda a, b: float((a == b).mean()))
    m = gru_shot_model(net, FeatureConfig(), N_CH, N_STATIC, p)
    m.save(tmp_path / "g.joblib")
    out = ShotModel.load(tmp_path / "g.joblib").predict_proba(seq, static)
    assert out.shape == (len(y), len(CLASSES)) and np.allclose(out.sum(1), 1, atol=1e-5)


def test_decide_threshold_and_min_gap() -> None:
    none = CLASSES.index("none")
    proba = np.zeros((4, len(CLASSES)))
    proba[0, [0, none]] = 0.7, 0.3  # forehand, kept
    proba[1, [1, none]] = 0.6, 0.4  # 0.2 s later, weaker: suppressed
    proba[2, [2, none]] = 0.4, 0.6  # below threshold
    proba[3, [3, none]] = 0.9, 0.1  # serve, far enough
    pred = decide(proba, np.array([1.0, 1.2, 2.0, 3.0]), np.zeros(4), 0.5, 0.4)
    assert [CLASSES[i] for i in pred] == ["forehand", "none", "none", "serve"]


# dropshot rule


def test_dropshot_rule() -> None:
    cfg = DropshotConfig()
    hitter = (5.0, 16.0)  # 6 m from the net
    slow_short = [(1.6, 5.0, 8.0)]  # bounce 2 m past the net after 1.6 s: 8 m / 1.6 s = 5 m/s
    assert check(0.0, hitter, slow_short, cfg)["dropshot"]
    assert not check(0.0, hitter, [(0.4, 5.0, 8.0)], cfg)["dropshot"]  # fast: 20 m/s
    assert not check(0.0, hitter, [(1.6, 5.0, 2.0)], cfg)["dropshot"]  # deep
    assert not check(0.0, hitter, [(1.6, 5.0, 12.0)], cfg)["dropshot"]  # own half
    assert not check(0.0, None, slow_short, cfg)["dropshot"]


# stage


class FakeModel:
    kind = "fake"
    fcfg = FeatureConfig()

    def predict_proba(self, seq, static):
        p = np.zeros((len(seq), len(CLASSES)), np.float32)
        p[:, CLASSES.index("forehand")] = 0.8
        p[:, CLASSES.index("none")] = 0.2
        return p


class Cut:
    is_cut = False


def feed(stage: ShotsStage, sc) -> ShotsFile:
    """Drive a stage like the runner + JSON sink do: process(), rewrite(), make_file()."""
    frames, times, players, pose, ball, court, video = sc
    for f, t in zip(frames, times, strict=True):
        assert stage.process(f, None, {"timestamp": t, "cuts": Cut()}) is None
    for name, per_frame in (("players", players), ("pose", pose), ("ball", ball), ("court", court)):
        for r in per_frame:
            assert stage.rewrite(name, r.frame, r) is r
    return stage.make_file(video, [None] * len(frames))


def test_shots_stage_serve_rule() -> None:
    """The scene's only shot starts the rally from 3 m in front of the back wall: a serve
    when the model gives it some P(serve), not when it gives none."""
    sc = scene()

    class ServeLike(FakeModel):
        def predict_proba(self, seq, static):
            p = super().predict_proba(seq, static)
            p[:, CLASSES.index("forehand")] -= 0.1
            p[:, CLASSES.index("serve")] = 0.1
            return p

    for model, expected in ((ServeLike(), "serve"), (FakeModel(), "forehand")):
        stage = ShotsStage()
        stage.init({"model": model, "corners": None}, sc[-1])
        assert [s.shot_type for s in feed(stage, sc).shots] == [expected]


def test_shots_stage_writes_a_valid_file(tmp_path) -> None:
    frames, times, players, pose, ball, court, video = scene()
    stage = ShotsStage()
    stage.init({"model": FakeModel(), "corners": None, "serve": {"enabled": False}}, video)
    out = feed(stage, scene())
    (shot,) = out.shots
    assert shot.shot_type == "forehand" and shot.player_id == 1
    assert abs(shot.hit_frame - 30) <= 1 and shot.original_label is None
    assert shot.start_frame == 15 and shot.end_frame == 39  # hit - 0.5 s, + 0.3 s
    out.save(tmp_path / "shots.json")
    assert ShotsFile.load(tmp_path / "shots.json") == out
    assert stage.stats["shots"] == 1 and stage.stats["types"] == {"forehand": 1}


def test_run_args_shots() -> None:
    from pipeline.run import parse_args

    base = ["--video", "v.mp4", "--out", "o"]
    assert parse_args([*base, "--ball", "gt", "--shots", "model"]).shots == "model"
    with pytest.raises(SystemExit):
        parse_args([*base, "--shots", "model"])  # needs --ball
    with pytest.raises(SystemExit):
        parse_args([*base, "--ball", "gt", "--shots", "model", "--use-gt-shots"])


# serve rule


def serve_case():
    """One match, two rallies (break between them). Candidates (t, hitter court y):
    rally 0: 0.0 s pre-serve bounce (y 18, decided none), 0.6 s real serve (y 18, decided
    none, P(serve) 0.3), 1.6 s return (y 2, decided forehand); rally 1: 10.0 s forehand
    from mid-court (y 8) that the classifier called a serve."""
    from pipeline.shots.serve import SERVE

    none, fh = CLASSES.index("none"), CLASSES.index("forehand")
    proba = np.zeros((4, len(CLASSES)), np.float32)
    proba[0, [none, SERVE]] = 0.98, 0.02
    proba[1, [none, SERVE, fh]] = 0.6, 0.3, 0.1
    proba[2, [fh, none]] = 0.8, 0.2
    proba[3, [SERVE, fh, none]] = 0.5, 0.3, 0.2
    pred = np.array([none, none, fh, SERVE])
    t = np.array([0.0, 0.6, 1.6, 10.0])
    return pred, proba, t, np.zeros(4), np.array([0, 0, 0, 1]), np.array([18.0, 18.0, 2.0, 8.0])


def test_serve_rule_promotes_rally_start_and_demotes_elsewhere() -> None:
    from pipeline.shots.serve import ServeConfig, apply

    pred, proba, t, g, rally, y = serve_case()
    out = apply(pred, proba, t, g, rally, y, ServeConfig())
    assert [CLASSES[i] for i in out] == ["none", "serve", "forehand", "forehand"]
    off = apply(pred, proba, t, g, rally, y, ServeConfig(enabled=False))
    assert (off == pred).all()
    keep = apply(pred, proba, t, g, rally, y, ServeConfig(demote=False))
    assert CLASSES[keep[3]] == "serve"
    deep = apply(pred, proba, t, g, rally, y, ServeConfig(baseline_m=1.0))  # nobody that deep
    assert CLASSES[deep[1]] == "none"


def test_behind_baseline_both_ends() -> None:
    from pipeline.shots.serve import behind_baseline

    assert behind_baseline(np.array([0.5, 3.0, 10.0, 17.0, 19.5, np.nan]), 3.5).tolist() == [
        True, True, False, True, True, False,
    ]  # fmt: skip


# evaluation at several tolerances


def e2e_data():
    """One match: GT forehand hit at 100 and serve at 200; candidates at 105 and 200."""
    return {
        "match": np.array(["M", "M"]),
        "frame": np.array([105, 200]),
        "gt_split": np.array(["val", "val"]),
        "gt_match": np.array(["M", "M"]),
        "gt_first": np.array([95, 195]),
        "gt_last": np.array([110, 205]),
        "gt_hit": np.array([100, 200]),
        "gt_type": np.array(["forehand", "serve"]),
        "gt_label": np.array(["Forehand", "Serve"]),
    }


def test_end_to_end_tolerance_and_per_type() -> None:
    from pipeline.shots.evaluate import end_to_end

    pred = np.array([CLASSES.index("forehand"), CLASSES.index("serve")])
    tight = end_to_end(e2e_data(), pred, "val", 3)
    loose = end_to_end(e2e_data(), pred, "val", 6)
    assert tight["hits_matched"] == 1 and loose["hits_matched"] == 2  # 105 is 5 frames off
    assert tight["per_type"]["serve"]["f1"] == 1.0
    assert tight["per_type"]["forehand"] == {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "right": 0, "pred": 1, "true": 1,
    }  # fmt: skip
    assert loose["per_type"]["forehand"]["f1"] == 1.0 and loose["type_accuracy"] == 1.0


# reproducibility


def test_tree_models_repeat_exactly() -> None:
    seq, static, y = toy_data()
    X = summary(seq, static, FeatureConfig())
    for kind in ("rf", "xgb"):
        a = fit_tree(make_tree(kind, {"n_estimators": 10}, seed=3), X, y).predict_proba(X)
        b = fit_tree(make_tree(kind, {"n_estimators": 10}, seed=3), X, y).predict_proba(X)
        assert np.array_equal(a, b)
    assert make_tree("xgb", {}).get_params()["n_jobs"] == 4  # fixed thread count


def test_gru_repeats_exactly() -> None:
    seq, static, y = toy_data(60)
    p = {"hidden": 8, "dropout": 0.1, "epochs": 2, "batch": 16, "lr": 0.01, "weight_decay": 0.0,
         "noise": 0.01, "time_shift": 1, "device": "cpu", "threads": 1, "seed": 5}  # fmt: skip
    a = train_gru((seq, static, y), None, p).state_dict()
    b = train_gru((seq, static, y), None, p).state_dict()
    assert all(np.array_equal(a[k].numpy(), b[k].numpy()) for k in a)


def test_fingerprint_and_environment() -> None:
    from pipeline.shots.dataset import fingerprint
    from pipeline.shots.train import environment

    d = {"y": np.array([1, 2]), "match": np.array(["a", "b"]), "t": np.array([0.5, 1.0])}
    assert fingerprint(d) == fingerprint({k: v.copy() for k, v in d.items()})
    assert fingerprint(d) != fingerprint({**d, "t": np.array([0.5, 1.0 + 1e-12])})
    env = environment({"numpy": "0.0.0"})
    assert env["libraries"]["numpy"] and env["python"]
    assert env["pin_mismatch"]["numpy"]["pinned"] == "0.0.0"


def test_time_folds_are_contiguous_per_match() -> None:
    from pipeline.shots.train import time_folds

    d = {"match": np.array(["A"] * 10 + ["B"] * 10), "t": np.tile(np.arange(10.0), 2)}
    folds = time_folds(d, np.ones(20, bool), 5)
    assert folds[:10].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert (folds[10:] == folds[:10]).all()
