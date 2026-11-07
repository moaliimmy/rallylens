"""The frame-by-frame pipeline must keep giving the same output.

tests/data/golden/ holds the pipeline's output on frames 0-59 of the test clip. It was made
by the old (whole-file) pipeline before refactor/streaming and regenerated on feat/identity,
where player ids became identities (s1: the two near players swap ids 1 and 2) and
id_events.json gained cut_sources:
- s1: stride 1, players + pose + court, with the GT ball;
- s2: stride 2, players + court.
Needs the YOLO weights in weights_dir (skipped otherwise, e.g. in CI); about 20 s on a CPU.
"""

import json
import math
from pathlib import Path

import pytest

from pipeline import config
from pipeline.run import main

DATA = Path(__file__).parent / "data"
GOLDEN = DATA / "golden"
CORNERS = config.CONFIG_DIR / "court" / "2022_BCN_FinalF_1_sample.yaml"
WEIGHTS = config.path("weights_dir")

pytestmark = [
    pytest.mark.weights,  # CI: pytest -m "not weights and not data"
    pytest.mark.skipif(
        not (WEIGHTS / "yolo11n.pt").exists() or not (WEIGHTS / "yolo11n-pose.pt").exists(),
        reason="YOLO weights not downloaded",
    ),
]

BASE = ["--video", str(DATA / "sample_5s.mp4"), "--start", "0", "--end", "59"]
BASE += ["--corners", str(CORNERS)]


def assert_same(got, want, where: str = "") -> None:
    """Equal JSON values; floats may differ by 1e-6 (JSON float printing)."""
    if isinstance(want, float) or isinstance(got, float):
        assert isinstance(got, (int, float)) and math.isclose(got, want, abs_tol=1e-6), where
    elif isinstance(want, dict):
        assert isinstance(got, dict) and got.keys() == want.keys(), f"{where}: keys differ"
        for k in want:
            assert_same(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{where}: length differs"
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            assert_same(g, w, f"{where}[{i}]")
    else:
        assert got == want, f"{where}: {got!r} != {want!r}"


def compare_dirs(out: Path, golden: Path) -> None:
    for path in sorted(golden.glob("*.json")):
        got = json.loads((out / path.name).read_text(encoding="utf-8"))
        want = json.loads(path.read_text(encoding="utf-8"))
        if path.name != "id_events.json":
            got["video"]["path"] = want["video"]["path"]  # absolute vs relative path only
        assert_same(got, want, path.name)


def test_stride_1_players_pose_court_gt_ball(tmp_path) -> None:
    args = ["--out", str(tmp_path), "--stages", "players,pose,court", "--use-gt-ball"]
    main(BASE + args + ["--match", "FinalF_1", "--dataset-root", str(DATA)])
    compare_dirs(tmp_path, GOLDEN / "s1")


def test_stride_2_players_court(tmp_path) -> None:
    main(BASE + ["--out", str(tmp_path), "--stride", "2", "--stages", "players,court"])
    compare_dirs(tmp_path, GOLDEN / "s2")


def test_batched_players_match_frame_by_frame() -> None:
    """Batch 2 (one YOLO call per 2 frames + ByteTrack per frame) gives the same players as
    frame-by-frame model.track(). imgsz 640 keeps memory low; the logic is the same."""
    from pipeline.players.stage import PlayersStage
    from pipeline.runner import JsonFileSink, Runner
    from pipeline.sources import VideoFileSource

    files = []
    for batch in (1, 2):
        sink = JsonFileSink()
        source = VideoFileSource(DATA / "sample_5s.mp4", 0, 29)
        configs = {"players": {"corners": str(CORNERS), "imgsz": 640}}
        Runner(source, [PlayersStage()], [sink], configs, batch=batch).run()
        files.append(sink.files["players.json"])
    for a, b in zip(files[0].frames, files[1].frames, strict=True):
        assert [p.player_id for p in a.players] == [p.player_id for p in b.players], a.frame
        for p, q in zip(a.players, b.players, strict=True):
            assert max(abs(x - y) for x, y in zip(p.bbox, q.bbox, strict=True)) < 1.0, a.frame
