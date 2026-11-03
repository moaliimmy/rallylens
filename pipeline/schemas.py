"""Pydantic models for every pipeline stage's JSON file.

The format is documented in docs/data_contract.md. Change both together.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"

# Keypoint order in pose.json (COCO-17).
COCO_KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

FrameIndex = Annotated[int, Field(ge=0)]
PlayerId = Annotated[int, Field(ge=1, le=4)]
Conf = Annotated[float, Field(ge=0.0, le=1.0)]
Pixel = tuple[float, float]  # x, y in image pixels
Keypoint = tuple[float, float, Conf]  # x, y in image pixels, confidence
Side = Literal["near", "far"]
ShotType = Literal["forehand", "backhand", "smash", "serve", "dropshot", "other"]
EndReason = Literal["winner", "net", "out"]


def _check_frames(indices: list[int], n_frames: int) -> None:
    if indices != list(range(n_frames)):
        raise ValueError("frames must list every frame 0..n_frames-1 exactly once, in order")


def _check_unique(ids: list[int], name: str) -> None:
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate {name} in {ids}")


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VideoMeta(Schema):
    path: str
    fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    n_frames: int = Field(ge=0)


class StageFile(Schema):
    """Header shared by every stage file."""

    schema_version: str = SCHEMA_VERSION
    video: VideoMeta

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(), encoding="utf-8")


# players.json


class PlayerBox(Schema):
    player_id: PlayerId
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    conf: Conf
    side: Side


class PlayersFrame(Schema):
    frame: FrameIndex
    players: list[PlayerBox]

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.players], "player_id")
        return self


class PlayersFile(StageFile):
    frames: list[PlayersFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video.n_frames)
        return self


# ball.json


class BallFrame(Schema):
    frame: FrameIndex
    x: float | None
    y: float | None
    visible: bool
    conf: Conf | None
    interpolated: bool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.x is None) != (self.y is None):
            raise ValueError("x and y must both be set or both be null")
        if self.visible and self.interpolated:
            raise ValueError("a ball cannot be both visible and interpolated")
        if (self.visible or self.interpolated) != (self.x is not None):
            raise ValueError("x, y must be set exactly when visible or interpolated")
        if self.visible != (self.conf is not None):
            raise ValueError("conf must be set exactly when visible")
        return self


class BallFile(StageFile):
    frames: list[BallFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video.n_frames)
        return self


# pose.json


class PlayerPose(Schema):
    player_id: PlayerId
    keypoints: list[Keypoint | None] = Field(min_length=17, max_length=17)


class PoseFrame(Schema):
    frame: FrameIndex
    poses: list[PlayerPose]

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.poses], "player_id")
        return self


class PoseFile(StageFile):
    frames: list[PoseFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video.n_frames)
        return self


# court_coords.json


class CourtPoint(Schema):
    x: float  # metres across the court, 0..10
    y: float  # metres along the court, 0..20


class CourtPlayer(Schema):
    player_id: PlayerId
    x: float
    y: float


class CourtFrame(Schema):
    frame: FrameIndex
    players: list[CourtPlayer]
    ball: CourtPoint | None

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.players], "player_id")
        return self


class CourtFile(StageFile):
    homography: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ]
    image_corners: tuple[Pixel, Pixel, Pixel, Pixel]
    frames: list[CourtFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video.n_frames)
        return self


# shots.json


class Shot(Schema):
    shot_id: int = Field(ge=0)
    player_id: PlayerId
    hit_frame: FrameIndex
    start_frame: FrameIndex
    end_frame: FrameIndex
    shot_type: ShotType
    conf: Conf

    @model_validator(mode="after")
    def _frame_order(self) -> Self:
        if not self.start_frame <= self.hit_frame <= self.end_frame:
            raise ValueError("need start_frame <= hit_frame <= end_frame")
        return self


class ShotsFile(StageFile):
    shots: list[Shot]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        _check_unique([s.shot_id for s in self.shots], "shot_id")
        return self


# rallies.json


class Rally(Schema):
    rally_id: int = Field(ge=0)
    start_frame: FrameIndex
    end_frame: FrameIndex
    server_id: PlayerId | None
    shot_ids: list[int]
    end_reason: EndReason | None

    @model_validator(mode="after")
    def _frame_order(self) -> Self:
        if self.start_frame > self.end_frame:
            raise ValueError("need start_frame <= end_frame")
        return self


class RalliesFile(StageFile):
    rallies: list[Rally]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        _check_unique([r.rally_id for r in self.rallies], "rally_id")
        return self


# report.json


class PlayerStats(Schema):
    player_id: PlayerId
    shot_counts: dict[ShotType, int]
    distance_m: float | None
    mean_position: CourtPoint | None


class Insight(Schema):
    text: str
    metric: str
    value: float
    evidence_rally_ids: list[int]


class ReportFile(StageFile):
    players: list[PlayerStats]
    insights: list[Insight]

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.players], "player_id")
        return self
