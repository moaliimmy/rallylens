"""Court stage: map player foot points and the ball to court metres -> court_coords.json.

Foot point = bottom-centre of the player box. The ball (ground truth or predicted ball.json,
if given) is its image position projected onto the ground plane, so it's only approximate
while the ball is in the air (see docs/data_contract.md). Frames whose players are null
(not processed) get players null.

The per-frame logic is CourtStage (pipeline/court/stage.py); project() applies it to
whole files.
"""

from pipeline.court.homography import Point
from pipeline.court.stage import CourtStage
from pipeline.schemas import BallFile, CourtFile, PlayersFile


def project(players: PlayersFile, corners: list[Point], ball: BallFile | None = None) -> CourtFile:
    stage = CourtStage()
    stage.init({"corners": corners, "ball": ball}, players.video)
    frames = [stage.frame_result(pf, stage.balls.get(pf.frame)) for pf in players.frames]
    return stage.make_file(players.video, frames)
