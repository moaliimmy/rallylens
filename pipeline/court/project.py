"""Court stage: map player foot points and the ball to court metres -> court_coords.json.

Foot point = bottom-centre of the player box. The ball (ground truth or predicted ball.json,
if given) is its image position projected onto the ground plane, so it's only approximate
while the ball is in the air (see docs/data_contract.md). Frames whose players are null
(not processed) get players null.
"""

from pipeline.court.homography import Point, compute_homography, foot_point, to_court
from pipeline.schemas import BallFile, CourtFile, CourtFrame, CourtPlayer, CourtPoint, PlayersFile


def project(players: PlayersFile, corners: list[Point], ball: BallFile | None = None) -> CourtFile:
    h = compute_homography(corners)
    balls = {f.frame: f for f in ball.frames} if ball else {}
    frames = []
    for pf in players.frames:
        court_players = None
        if pf.players is not None:
            feet = to_court(h, [foot_point(b.bbox) for b in pf.players])
            court_players = [
                CourtPlayer(player_id=b.player_id, x=round(x, 3), y=round(y, 3), held=b.held)
                for b, (x, y) in zip(pf.players, feet, strict=True)
            ]
        court_ball = None
        b = balls.get(pf.frame)
        if b is not None and b.x is not None:
            ((bx, by),) = to_court(h, [(b.x, b.y)])
            court_ball = CourtPoint(x=round(bx, 3), y=round(by, 3))
        frames.append(CourtFrame(frame=pf.frame, players=court_players, ball=court_ball))
    return CourtFile(
        video=players.video,
        homography=tuple(tuple(float(v) for v in row) for row in h),
        image_corners=tuple(corners),
        frames=frames,
    )
