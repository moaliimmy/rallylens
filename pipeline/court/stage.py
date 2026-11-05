"""CourtStage: this frame's player foot points and ball in court metres.

Same logic as before the streaming refactor (see pipeline/court/project.py). The ball comes
from context["ball"] (a BallFrame from an earlier stage) if present, otherwise from an
optional ball file given in the config, which is also used for frames that weren't
processed, so stride runs with a GT ball keep the ball on every frame as before.
"""

from pathlib import Path
from typing import Any

import numpy as np

from pipeline.court.homography import (
    Point,
    compute_homography,
    corners_path,
    foot_point,
    load_corners,
    to_court,
)
from pipeline.schemas import (
    BallFile,
    BallFrame,
    CourtFile,
    CourtFrame,
    CourtPlayer,
    CourtPoint,
    PlayersFrame,
    VideoMeta,
)
from pipeline.stage import Stage


class CourtStage(Stage):
    name = "court"
    file_name = "court_coords.json"

    def init(self, cfg: dict[str, Any], video: VideoMeta) -> None:
        """cfg["corners"]: list of 4 points, or a corners file (default court_dir/<video>.yaml).
        cfg["ball"]: optional BallFile (e.g. ground truth)."""
        corners = cfg.get("corners") or corners_path(video.path)
        if isinstance(corners, (str, Path)):
            corners = load_corners(Path(corners))
        self.corners: list[Point] = [tuple(map(float, c)) for c in corners]
        self.h = compute_homography(self.corners)
        ball: BallFile | None = cfg.get("ball")
        self.balls = {f.frame: f for f in ball.frames} if ball else {}

    def _ball(self, ball: BallFrame | None) -> CourtPoint | None:
        if ball is None or ball.x is None:
            return None
        ((bx, by),) = to_court(self.h, [(ball.x, ball.y)])
        return CourtPoint(x=round(bx, 3), y=round(by, 3))

    def frame_result(self, pf: PlayersFrame, ball: BallFrame | None) -> CourtFrame:
        court_players = None
        if pf.players is not None:
            feet = to_court(self.h, [foot_point(b.bbox) for b in pf.players])
            court_players = [
                CourtPlayer(player_id=b.player_id, x=round(x, 3), y=round(y, 3), held=b.held)
                for b, (x, y) in zip(pf.players, feet, strict=True)
            ]
        return CourtFrame(frame=pf.frame, players=court_players, ball=self._ball(ball))

    def process(self, frame_idx: int, frame: np.ndarray, context: dict[str, Any]) -> CourtFrame:
        ball = context["ball"] if "ball" in context else self.balls.get(frame_idx)
        return self.frame_result(context["players"], ball)

    def null_result(self, frame_idx: int) -> CourtFrame:
        return CourtFrame(frame=frame_idx, players=None, ball=self._ball(self.balls.get(frame_idx)))

    def make_file(self, video: VideoMeta, results: list[CourtFrame]) -> CourtFile:
        return CourtFile(
            video=video,
            homography=tuple(tuple(float(v) for v in row) for row in self.h),
            image_corners=tuple(self.corners),
            frames=results,
        )
