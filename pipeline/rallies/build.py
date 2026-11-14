"""Build rallies.json from the shots (and ball events / scene cuts) of a finished run.

A rally is a run of shots that belong to the same point: consecutive hits that are close in
time and not separated by a scene cut. This is offline post-processing (like rendering): it
reads the contract files the pipeline already wrote, so it needs no models and no GPU.

The dataset has no rally boundaries or outcomes, so `end_reason` and `winning_side` are left
`null` here (they need the rally-winner labelling sheet, STATUS.md Phase 6). `server_id` is
the server: the hitter of a `serve` shot at the rally start, otherwise the first hitter.
"""

from pipeline.schemas import RalliesFile, Rally, ShotsFile, VideoMeta

DEFAULT_GAP_S = 2.0  # a gap longer than this between hits ends the rally


def _hit(shot) -> int:
    """The frame a shot happened: its hit frame, or its start if the hit is unknown."""
    return shot.hit_frame if shot.hit_frame is not None else shot.start_frame


def build_rallies(
    shots: ShotsFile,
    ball=None,
    cut_frames: list[int] | None = None,
    *,
    video: VideoMeta,
    gap_s: float = DEFAULT_GAP_S,
) -> RalliesFile:
    """Group the run's shots into rallies.

    shots: the shots.json of this run.
    ball: the ball.json of this run (optional; reserved for future outcome inference).
    cut_frames: absolute frames where a scene cut starts (a cut ends the current rally).
    video: the shared file header.
    gap_s: a silence longer than this (seconds) between two hits splits the rally.
    """
    fps = video.fps or 30.0
    gap_frames = gap_s * fps
    cuts = sorted(cut_frames or [])

    def cut_between(a: int, b: int) -> bool:
        return any(a < c <= b for c in cuts)

    ordered = sorted(shots.shots, key=_hit)
    groups: list[list] = []
    current: list = []
    for shot in ordered:
        if current:
            prev, now = _hit(current[-1]), _hit(shot)
            if now - prev > gap_frames or cut_between(prev, now):
                groups.append(current)
                current = []
        current.append(shot)
    if current:
        groups.append(current)

    rallies: list[Rally] = []
    for rally_id, group in enumerate(groups):
        serve = next((s for s in group if s.shot_type == "serve"), None)
        server = serve.player_id if serve is not None else group[0].player_id
        rallies.append(
            Rally(
                rally_id=rally_id,
                start_frame=min(s.start_frame for s in group),
                end_frame=max(s.end_frame for s in group),
                server_id=server,
                shot_ids=[s.shot_id for s in group],
                end_reason=None,
                winning_side=None,
            )
        )
    return RalliesFile(video=video, rallies=rallies)
