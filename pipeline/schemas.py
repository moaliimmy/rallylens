"""Pydantic models for every pipeline stage's JSON file.

The format is documented in docs/data_contract.md. Change both together.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION = "1.3"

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
# A person's identity, kept for the whole video (see docs/data_contract.md, Players).
PlayerId = Annotated[int, Field(ge=1, le=4)]
Conf = Annotated[float, Field(ge=0.0, le=1.0)]
Pixel = tuple[float, float]  # x, y in image pixels
Keypoint = tuple[float, float, Conf]  # x, y in image pixels, confidence
Side = Literal["near", "far"]  # half of the court, measured per frame
ShotType = Literal["forehand", "backhand", "smash", "serve", "dropshot", "other"]
BallEventType = Literal["hit", "bounce", "wall"]
EndReason = Literal["winner", "error", "net", "out", "double_bounce", "fault", "other"]


def _check_frames(indices: list[int], video: "VideoMeta") -> None:
    first = video.start_frame
    if indices != list(range(first, first + video.n_frames)):
        raise ValueError(
            "frames must list each frame start_frame..start_frame+n_frames-1 once, in order"
        )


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
    start_frame: int = Field(default=0, ge=0)  # first video frame covered by the file
    n_frames: int = Field(ge=0)  # number of frames covered, from start_frame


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
    """One player in one frame.

    player_id is the person's identity: 1 = team A drive, 2 = team A revés, 3 = team B
    drive, 4 = team B revés (team A = near team in the first segment; see
    pipeline/players/identity.py). The same player keeps the same id for the whole video,
    even when partners cross or teams change ends. side is fixed per player within a segment
    (between scene cuts) and changes when they change ends.

    Ground truth converted from PadelTracker100 uses positional ids instead (see
    pipeline/data/padeltracker.py), so ID metrics against it are only valid on
    hand-labelled identity segments.
    """

    player_id: PlayerId
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    conf: Conf
    side: Side
    held: bool = False  # last known box carried forward because the tracker lost the player


class PlayersFrame(Schema):
    frame: FrameIndex
    players: list[PlayerBox] | None  # null = frame not labelled / not processed

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.players or []], "player_id")
        return self


class PlayersFile(StageFile):
    frames: list[PlayersFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video)
        return self


# ball.json


class BallFrame(Schema):
    frame: FrameIndex
    x: float | None
    y: float | None
    visible: bool | None  # null = frame not labelled / not processed
    conf: Conf | None
    interpolated: bool

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.x is None) != (self.y is None):
            raise ValueError("x and y must both be set or both be null")
        if self.visible is None:
            if self.x is not None or self.conf is not None or self.interpolated:
                raise ValueError("an unlabelled frame needs x, y, conf null and interpolated false")
            return self
        if self.visible and self.interpolated:
            raise ValueError("a ball cannot be both visible and interpolated")
        if (self.visible or self.interpolated) != (self.x is not None):
            raise ValueError("x, y must be set exactly when visible or interpolated")
        if self.visible != (self.conf is not None):
            raise ValueError("conf must be set exactly when visible")
        return self


class BallEvent(Schema):
    frame: FrameIndex
    type: BallEventType
    conf: Conf
    x: float  # ball position at the event, image pixels
    y: float


class BallFile(StageFile):
    frames: list[BallFrame]
    events: list[BallEvent] = []  # hits and bounces found in the trajectory, by frame

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video)
        first, n = self.video.start_frame, self.video.n_frames
        frames = [e.frame for e in self.events]
        if frames != sorted(frames):
            raise ValueError("events must be sorted by frame")
        if any(not first <= f < first + n for f in frames):
            raise ValueError("event frames must be inside the video range")
        return self


# pose.json


class PlayerPose(Schema):
    player_id: PlayerId
    keypoints: list[Keypoint | None] = Field(min_length=17, max_length=17)


class PoseFrame(Schema):
    frame: FrameIndex
    poses: list[PlayerPose] | None  # null = frame not labelled / not processed

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.poses or []], "player_id")
        return self


class PoseFile(StageFile):
    frames: list[PoseFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video)
        return self


# court_coords.json


class CourtPoint(Schema):
    x: float  # metres across the court, 0..10
    y: float  # metres along the court, 0..20


class CourtPlayer(Schema):
    player_id: PlayerId
    x: float
    y: float
    held: bool = False  # from a held player box (last known position)


class CourtFrame(Schema):
    frame: FrameIndex
    players: list[CourtPlayer] | None  # null = frame not processed
    ball: CourtPoint | None

    @model_validator(mode="after")
    def _unique_players(self) -> Self:
        _check_unique([p.player_id for p in self.players or []], "player_id")
        return self


class CourtFile(StageFile):
    homography: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ]
    image_corners: tuple[Pixel, Pixel, Pixel, Pixel]
    frames: list[CourtFrame]

    @model_validator(mode="after")
    def _covers_video(self) -> Self:
        _check_frames([f.frame for f in self.frames], self.video)
        return self


# shots.json


class Shot(Schema):
    shot_id: int = Field(ge=0)
    player_id: PlayerId | None
    hit_frame: FrameIndex | None
    start_frame: FrameIndex
    end_frame: FrameIndex
    shot_type: ShotType
    conf: Conf
    original_label: str | None  # dataset label for ground truth, null for predictions

    @model_validator(mode="after")
    def _frame_order(self) -> Self:
        if self.start_frame > self.end_frame:
            raise ValueError("need start_frame <= end_frame")
        if self.hit_frame is not None and not self.start_frame <= self.hit_frame <= self.end_frame:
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
    winning_side: Side | None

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
    net_time_pct: float | None = Field(ge=0, le=100)  # % of frames with 7 <= y <= 13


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


# Cross-file checks

STAGE_FILES: dict[str, type[StageFile]] = {
    "players.json": PlayersFile,
    "ball.json": BallFile,
    "pose.json": PoseFile,
    "court_coords.json": CourtFile,
    "shots.json": ShotsFile,
    "rallies.json": RalliesFile,
    "report.json": ReportFile,
}


def validate_match(directory: str | Path) -> dict[str, StageFile]:
    """Validate the stage files in one output directory, alone and against each other.

    Loading a file checks it against its model, including that every player_id is 1-4.
    Then all files must share the same video header, rally shot_ids must exist in
    shots.json, and insight evidence_rally_ids must exist in rallies.json.
    Files that don't exist yet are skipped. Raises ValueError listing every problem,
    otherwise returns the loaded files keyed by file name.
    """
    directory = Path(directory)
    files: dict[str, StageFile] = {}
    errors: list[str] = []
    for name, model in STAGE_FILES.items():
        path = directory / name
        if not path.exists():
            continue
        try:
            files[name] = model.load(path)
        except ValidationError as e:
            errors.append(f"{name}: {e}")

    if files:
        first_name, first = next(iter(files.items()))
        for name, file in files.items():
            if file.video != first.video:
                errors.append(
                    f"{name}: video header {file.video.model_dump()} differs from "
                    f"{first_name} {first.video.model_dump()}"
                )

    rallies = files.get("rallies.json")
    shots = files.get("shots.json")
    if isinstance(rallies, RalliesFile):
        if not isinstance(shots, ShotsFile):
            errors.append("rallies.json: cannot check shot_ids, shots.json is missing or invalid")
        else:
            known = {shot.shot_id for shot in shots.shots}
            for rally in rallies.rallies:
                missing = sorted(set(rally.shot_ids) - known)
                if missing:
                    errors.append(
                        f"rallies.json: rally {rally.rally_id} has shot_ids {missing} "
                        "that are not in shots.json"
                    )

    report = files.get("report.json")
    if isinstance(report, ReportFile):
        if not isinstance(rallies, RalliesFile):
            errors.append(
                "report.json: cannot check evidence_rally_ids, rallies.json is missing or invalid"
            )
        else:
            known = {rally.rally_id for rally in rallies.rallies}
            for i, insight in enumerate(report.insights):
                missing = sorted(set(insight.evidence_rally_ids) - known)
                if missing:
                    errors.append(
                        f"report.json: insight {i} has evidence_rally_ids {missing} "
                        "that are not in rallies.json"
                    )

    if errors:
        raise ValueError("\n".join(errors))
    return files
