"""Draw contract files (players, pose, ball, shots) onto the video, for checking them by eye.

The ball is drawn with its trail over the last TRAIL_S seconds (detected points filled,
Kalman-filled points hollow) and its events (HIT / BOUNCE / WALL) are marked for EVENT_S seconds."""

from pathlib import Path

import cv2

from pipeline.schemas import COCO_KEYPOINTS, BallFile, PlayersFile, PoseFile, ShotsFile
from pipeline.video_out import VideoWriter

# COCO-17 skeleton as index pairs.
_K = {name: i for i, name in enumerate(COCO_KEYPOINTS)}
SKELETON = [
    (_K[a], _K[b])
    for a, b in [
        ("left_ankle", "left_knee"), ("left_knee", "left_hip"),
        ("right_ankle", "right_knee"), ("right_knee", "right_hip"),
        ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("nose", "left_eye"), ("nose", "right_eye"),
        ("left_eye", "left_ear"), ("right_eye", "right_ear"),
    ]
]  # fmt: skip
# BGR colour per player ID; none of them blue, so all stay readable on the blue court.
COLOURS = {1: (60, 180, 255), 2: (0, 120, 255), 3: (80, 230, 80), 4: (255, 60, 160)}
BALL = (0, 255, 255)
HIT = (0, 0, 255)
BOUNCE = (255, 255, 0)
WALL = (255, 0, 255)
EVENT_COLOURS = {"hit": HIT, "bounce": BOUNCE, "wall": WALL}
FONT = cv2.FONT_HERSHEY_SIMPLEX
TRAIL_S = 0.5
EVENT_S = 0.5


def draw_ball(img, ball, trail=(), events=()) -> None:
    """The ball (BallFrame), its trail (older BallFrames, oldest first) and recent events."""
    pts = [b for b in trail if b.x is not None]
    for i, b in enumerate(pts):
        r = 2 + round(4 * (i + 1) / len(pts))
        p = (round(b.x), round(b.y))
        cv2.circle(img, p, r, BALL, -1 if b.visible else 1, cv2.LINE_AA)
        if i:
            q = (round(pts[i - 1].x), round(pts[i - 1].y))
            cv2.line(img, q, p, BALL, 1, cv2.LINE_AA)
    if ball is not None and ball.x is not None:
        cv2.circle(
            img, (round(ball.x), round(ball.y)), 10, BALL, 2 if ball.visible else 1, cv2.LINE_AA
        )
    for e in events:
        colour = EVENT_COLOURS[e.type]
        p = (round(e.x), round(e.y))
        cv2.drawMarker(img, p, colour, cv2.MARKER_TILTED_CROSS, 28, 3, cv2.LINE_AA)
        label = f"{e.type.upper()} {e.conf:.2f}"
        cv2.putText(img, label, (p[0] + 16, p[1] - 16), FONT, 0.8, (0, 0, 0), 4)
        cv2.putText(img, label, (p[0] + 16, p[1] - 16), FONT, 0.8, colour, 2)


def draw_frame(
    img, frame: int, players, poses, ball, shots: ShotsFile | None, trail=(), events=()
) -> None:
    """Draw one frame's players (list or None), poses, ball frame (with its trail and recent
    events) and current shot in place."""
    for pose in poses or []:
        colour = COLOURS[pose.player_id]
        pts = [(round(k[0]), round(k[1])) if k else None for k in pose.keypoints]
        for a, b in SKELETON:
            if pts[a] and pts[b]:
                cv2.line(img, pts[a], pts[b], colour, 2, cv2.LINE_AA)
        for p in pts:
            if p:
                cv2.circle(img, p, 3, colour, -1, cv2.LINE_AA)
    for box in players or []:
        x1, y1, x2, y2 = (round(v) for v in box.bbox)
        colour = COLOURS[box.player_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 1 if box.held else 2)
        label = f"P{box.player_id} {box.side}" + (" held" if box.held else "")
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.7, 2)
        cv2.rectangle(img, (x1, y1 - th - 14), (x1 + tw + 6, y1 - 2), (0, 0, 0), -1)
        cv2.putText(img, label, (x1 + 3, y1 - 8), FONT, 0.7, colour, 2)
    draw_ball(img, ball, trail, events)

    status = f"frame {frame}"
    if ball is not None and ball.visible is None:
        status += "  ball: not labelled"
    for shot in shots.shots if shots else []:
        if shot.start_frame <= frame <= shot.end_frame:
            who = f"P{shot.player_id}" if shot.player_id else "P?"
            label = f" ({shot.original_label})" if shot.original_label else ""
            status += f"  SHOT {shot.shot_type}{label} by {who}"
            if frame == shot.hit_frame:
                status += "  << HIT"
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(img, status, (12, 31), FONT, 0.9, (255, 255, 255), 2)


def write_overlay(
    video: str | Path,
    out: str | Path,
    players: PlayersFile | None = None,
    poses: PoseFile | None = None,
    balls: BallFile | None = None,
    shots: ShotsFile | None = None,
) -> int:
    """Write an overlay video; returns the number of frames written.

    With a players file, only frames whose players aren't null are drawn (so a --stride run
    gives a video of the processed frames at fps / stride); otherwise every frame is drawn.
    """
    header = next(f for f in (players, poses, balls, shots) if f is not None).video
    players_at = {f.frame: f.players for f in players.frames} if players else {}
    poses_at = {f.frame: f.poses for f in poses.frames} if poses else {}
    balls_at = {f.frame: f for f in balls.frames} if balls else {}
    events = balls.events if balls else []
    trail_n = max(1, round(TRAIL_S * header.fps))
    event_n = max(1, round(EVENT_S * header.fps))
    frames = range(header.start_frame, header.start_frame + header.n_frames)
    wanted = [f for f in frames if players_at.get(f) is not None] if players else list(frames)
    if not wanted:
        return 0
    step = wanted[1] - wanted[0] if len(wanted) > 1 else 1

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, header.start_frame)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = VideoWriter(out, header.fps / step, (header.width, header.height))  # H.264
    todo = set(wanted)
    written = 0
    for frame in frames:
        if frame > wanted[-1]:
            break
        if frame not in todo:
            cap.grab()  # skip without decoding
            continue
        ok, img = cap.read()
        if not ok:
            break
        trail = [balls_at[f] for f in range(frame - trail_n, frame) if f in balls_at]
        recent = [e for e in events if 0 <= frame - e.frame < event_n]
        draw_frame(
            img,
            frame,
            players_at.get(frame),
            poses_at.get(frame),
            balls_at.get(frame),
            shots,
            trail,
            recent,
        )
        writer.write(img)
        written += 1
    cap.release()
    writer.release()
    return written
