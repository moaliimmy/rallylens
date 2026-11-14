"""Phase 6: rallies + tactics builders, and their cross-file consistency."""

from pipeline import schemas as s
from pipeline.rallies.build import build_rallies
from pipeline.schemas import validate_match
from pipeline.tactics.build import build_report

VIDEO = s.VideoMeta(path="x.mp4", fps=30.0, width=1920, height=1080, start_frame=0, n_frames=300)


def _shot(sid, pid, hit, kind):
    return s.Shot(
        shot_id=sid, player_id=pid, hit_frame=hit, start_frame=hit - 3,
        end_frame=hit + 3, shot_type=kind, conf=0.8, original_label=None,
    )  # fmt: skip


def _shots():
    # Rally 0: serve + 2 returns (hits 10,20,30). Rally 1 after a >2 s gap (hits 200,210).
    return s.ShotsFile(video=VIDEO, shots=[
        _shot(0, 1, 10, "serve"),
        _shot(1, 3, 20, "forehand"),
        _shot(2, 1, 30, "smash"),
        _shot(3, 2, 200, "forehand"),
        _shot(4, 4, 210, "backhand"),
    ])  # fmt: skip


def _court():
    # Court files must cover every frame 0..n_frames-1 (contract). Player 1 drifts along
    # the net (so distance_m > 0); player 3 stays at the back.
    frames = []
    for f in range(VIDEO.n_frames):
        players = [
            s.CourtPlayer(player_id=1, x=3.0 + f / VIDEO.n_frames, y=11.0, held=False),
            s.CourtPlayer(player_id=3, x=6.0, y=3.0, held=False),
        ]
        frames.append(s.CourtFrame(frame=f, players=players, ball=None))
    H = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    corners = ((0.0, 0.0), (1920.0, 0.0), (1920.0, 1080.0), (0.0, 1080.0))
    return s.CourtFile(video=VIDEO, homography=H, image_corners=corners, frames=frames)


def test_rallies_split_and_server():
    rallies = build_rallies(_shots(), None, [], video=VIDEO)
    assert len(rallies.rallies) == 2
    r0, r1 = rallies.rallies
    assert r0.shot_ids == [0, 1, 2]
    assert r1.shot_ids == [3, 4]
    assert r0.server_id == 1  # the serve shot's hitter
    assert r0.start_frame <= r0.end_frame


def test_scene_cut_splits_rally():
    # A cut at frame 15 should split what would otherwise be one rally.
    rallies = build_rallies(_shots(), None, [15], video=VIDEO)
    assert len(rallies.rallies) == 3  # [0] | [1,2] | [3,4]


def test_report_stats_and_insights():
    shots = _shots()
    rallies = build_rallies(shots, None, [], video=VIDEO)
    report = build_report(shots, rallies, _court(), video=VIDEO)

    by_id = {p.player_id: p for p in report.players}
    assert by_id[1].shot_counts == {"serve": 1, "smash": 1}
    assert by_id[1].net_time_pct == 100.0  # player 1 is always within 3 m of the net
    assert by_id[3].net_time_pct == 0.0  # player 3 is always at the back
    assert by_id[1].distance_m is not None

    assert 1 <= len(report.insights) <= 5
    rally_ids = {r.rally_id for r in rallies.rallies}
    for ins in report.insights:
        assert set(ins.evidence_rally_ids) <= rally_ids  # evidence points at real rallies


def test_cross_file_validation(tmp_path):
    shots = _shots()
    rallies = build_rallies(shots, None, [], video=VIDEO)
    report = build_report(shots, rallies, _court(), video=VIDEO)
    shots.save(tmp_path / "shots.json")
    rallies.save(tmp_path / "rallies.json")
    report.save(tmp_path / "report.json")
    validate_match(tmp_path)  # raises if the files disagree
