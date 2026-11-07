"""Top-down court drawings from court_coords.json: a video with player trails and a heatmap
image per player.

The court is drawn as seen from above with the far baseline at the top and the near
baseline (camera side) at the bottom, the same orientation as the video.
"""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.court.homography import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M
from pipeline.schemas import CourtFile
from pipeline.video_out import VideoWriter
from pipeline.viz import BALL, COLOURS

PX_PER_M = 30
MARGIN_M = 1.5
SERVICE_LINE_FROM_NET_M = 6.95
COURT_BG = (140, 70, 20)  # BGR blue
OUTSIDE_BG = (40, 40, 40)
LINE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_px(x: float, y: float) -> tuple[int, int]:
    """Court metres -> canvas pixels."""
    return round((x + MARGIN_M) * PX_PER_M), round((y + MARGIN_M) * PX_PER_M)


def canvas_size() -> tuple[int, int]:
    """(width, height) in pixels, both even (video codecs need that)."""
    w, h = to_px(COURT_WIDTH_M + MARGIN_M, COURT_LENGTH_M + MARGIN_M)
    return w + w % 2, h + h % 2


def draw_lines(img) -> None:
    cv2.rectangle(img, to_px(0, 0), to_px(COURT_WIDTH_M, COURT_LENGTH_M), LINE, 2)
    cv2.line(img, to_px(0, NET_Y_M), to_px(COURT_WIDTH_M, NET_Y_M), LINE, 3)
    near = NET_Y_M + SERVICE_LINE_FROM_NET_M
    far = NET_Y_M - SERVICE_LINE_FROM_NET_M
    for y in (far, near):
        cv2.line(img, to_px(0, y), to_px(COURT_WIDTH_M, y), LINE, 1)
    cv2.line(img, to_px(COURT_WIDTH_M / 2, far), to_px(COURT_WIDTH_M / 2, near), LINE, 1)


def court_image():
    """Empty court: outside area, court surface and lines."""
    w, h = canvas_size()
    img = np.full((h, w, 3), OUTSIDE_BG, dtype=np.uint8)
    cv2.rectangle(img, to_px(0, 0), to_px(COURT_WIDTH_M, COURT_LENGTH_M), COURT_BG, -1)
    draw_lines(img)
    cv2.putText(img, "far", (8, 18), FONT, 0.5, LINE, 1)
    cv2.putText(img, "near (camera)", (8, h - 8), FONT, 0.5, LINE, 1)
    return img


def write_court_video(court: CourtFile, out: str | Path, trail_seconds: float = 2.0) -> int:
    """Top-down video of the processed frames, with each player's recent trail.

    Returns the number of frames written.
    """
    frames = [f for f in court.frames if f.players is not None]
    if not frames:
        return 0
    step = frames[1].frame - frames[0].frame if len(frames) > 1 else 1
    fps = court.video.fps / step
    trail_len = max(1, round(trail_seconds * fps))
    base = court_image()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = base.shape[:2]
    writer = VideoWriter(out, fps, (w, h))  # H.264, browser-playable
    trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for f in frames:
        img = base.copy()
        present = {p.player_id for p in f.players}
        for p in f.players:
            trails[p.player_id] = (trails[p.player_id] + [to_px(p.x, p.y)])[-trail_len:]
        for pid, trail in trails.items():
            if pid in present and len(trail) > 1:
                pts = np.array(trail, dtype=np.int32)
                cv2.polylines(img, [pts], False, COLOURS[pid], 2, cv2.LINE_AA)
        for p in f.players:
            centre = to_px(p.x, p.y)
            # Held positions (tracker lost the player) are hollow.
            cv2.circle(img, centre, 8, COLOURS[p.player_id], 2 if p.held else -1, cv2.LINE_AA)
            cv2.putText(
                img, str(p.player_id), (centre[0] - 4, centre[1] + 4), FONT, 0.4, (0, 0, 0), 1
            )
        if f.ball is not None:
            cv2.circle(img, to_px(f.ball.x, f.ball.y), 4, BALL, -1, cv2.LINE_AA)
        cv2.putText(img, f"frame {f.frame}", (w - 120, 18), FONT, 0.5, LINE, 1)
        writer.write(img)
    writer.release()
    return len(frames)


def heatmap(points: list[tuple[float, float]], sigma_m: float = 0.5):
    """Court image with a position heatmap of the given court points (metres)."""
    img = court_image()
    h, w = img.shape[:2]
    counts = np.zeros((h, w), dtype=np.float32)
    for x, y in points:
        px, py = to_px(x, y)
        if 0 <= px < w and 0 <= py < h:
            counts[py, px] += 1
    if counts.max() == 0:
        return img
    density = cv2.GaussianBlur(counts, (0, 0), sigma_m * PX_PER_M)
    density /= density.max()
    colour = cv2.applyColorMap((density * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip(density * 1.5, 0, 0.85)[..., None]
    img = (img * (1 - alpha) + colour * alpha).astype(np.uint8)
    draw_lines(img)
    return img


def write_heatmaps(court: CourtFile, out_dir: str | Path) -> list[Path]:
    """heatmap_P<id>.png for each player in court_coords.json (held positions left out)."""
    positions: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for f in court.frames:
        for p in f.players or []:
            if not p.held:
                positions[p.player_id].append((p.x, p.y))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for pid, pts in sorted(positions.items()):
        img = heatmap(pts)
        cv2.putText(img, f"P{pid}: {len(pts)} frames", (8, 40), FONT, 0.55, COLOURS[pid], 2)
        path = out_dir / f"heatmap_P{pid}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths
