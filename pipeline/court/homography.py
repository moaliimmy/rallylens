"""Image pixels <-> court metres from 4 clicked court corners (docs/data_contract.md axes).

Court: 10 m wide (x, left to right as seen from the camera) and 20 m long (y, from the far
baseline at 0 to the near baseline at 20). The net is at y = 10.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml

from pipeline import config

COURT_WIDTH_M = 10.0
COURT_LENGTH_M = 20.0
NET_Y_M = COURT_LENGTH_M / 2
# Contract order: far-left, far-right, near-right, near-left.
CORNER_NAMES = ("far-left", "far-right", "near-right", "near-left")
COURT_CORNERS_M = np.array(
    [[0, 0], [COURT_WIDTH_M, 0], [COURT_WIDTH_M, COURT_LENGTH_M], [0, COURT_LENGTH_M]],
    dtype=np.float64,
)

Point = tuple[float, float]


def corners_path(video: str | Path, court_dir: str | Path | None = None) -> Path:
    """configs/court/<video file stem>.yaml (court_dir from paths.yaml by default)."""
    court_dir = Path(court_dir) if court_dir else config.path("court_dir")
    return court_dir / f"{Path(video).stem}.yaml"


def save_corners(path: str | Path, corners: list[Point], video: str | Path, frame: int) -> None:
    if len(corners) != 4:
        raise ValueError("need exactly 4 corners")
    data = {
        "video": Path(video).name,
        "frame": frame,
        "order": list(CORNER_NAMES),
        "image_corners": [[round(float(x), 1), round(float(y), 1)] for x, y in corners],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=None), encoding="utf-8"
    )


def load_corners(path: str | Path) -> list[Point]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    corners = [tuple(map(float, c)) for c in data["image_corners"]]
    if len(corners) != 4:
        raise ValueError(f"{path}: need exactly 4 image_corners")
    return corners


def compute_homography(image_corners: list[Point]) -> np.ndarray:
    """3x3 H mapping image pixels to court metres."""
    pts = np.asarray(image_corners, dtype=np.float32)
    # A wrong click order gives a self-crossing shape, which is not convex.
    if len(pts) != 4 or cv2.contourArea(pts) < 1 or not cv2.isContourConvex(pts):
        raise ValueError(
            "court corners must form a convex quadrilateral, clicked far-left, far-right, "
            "near-right, near-left"
        )
    h, _ = cv2.findHomography(pts.astype(np.float64), COURT_CORNERS_M)
    if h is None:
        raise ValueError("corners don't define a valid homography (collinear or repeated?)")
    return h


def to_court(h: np.ndarray, points: list[Point]) -> list[Point]:
    """Map image points to court metres."""
    if not points:
        return []
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return [tuple(map(float, p)) for p in cv2.perspectiveTransform(pts, h).reshape(-1, 2)]


def to_image(h: np.ndarray, points: list[Point]) -> list[Point]:
    """Map court metres back to image pixels."""
    return to_court(np.linalg.inv(h), points)


def inside_court(
    point_m: Point, side_margin_m: float = 1.0, end_margin_m: float | None = None
) -> bool:
    """Whether a court point is on the court.

    side_margin_m is allowed outside the side lines (x), end_margin_m outside the baselines
    (y); end_margin_m defaults to side_margin_m.
    """
    end_margin_m = side_margin_m if end_margin_m is None else end_margin_m
    x, y = point_m
    return (
        -side_margin_m <= x <= COURT_WIDTH_M + side_margin_m
        and -end_margin_m <= y <= COURT_LENGTH_M + end_margin_m
    )


def foot_point(bbox: tuple[float, float, float, float]) -> Point:
    """Bottom-centre of an xyxy box: where the player stands."""
    x1, _, x2, y2 = bbox
    return (x1 + x2) / 2, y2
