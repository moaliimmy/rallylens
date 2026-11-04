"""Draw contract files (players, pose, ball, shots) onto a video, for checking them by eye.

Usage:
    python scripts/draw_overlay.py --video VIDEO --gt data/gt/sample
        --out data/gt/sample/overlay.mp4

The video must be the one the files were made from: frame f of the files is drawn on
frame f of the video (files covering a range start at video.start_frame).
"""

import argparse
from pathlib import Path

import cv2

from pipeline.schemas import COCO_KEYPOINTS, BallFile, PlayersFile, PoseFile, ShotsFile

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


def load(gt: Path, model, name: str):
    path = gt / name
    return model.load(path) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True, help="Directory with the JSON files.")
    parser.add_argument("--out", type=Path, required=True, help="Output .mp4 path.")
    args = parser.parse_args()

    players = load(args.gt, PlayersFile, "players.json")
    poses = load(args.gt, PoseFile, "pose.json")
    balls = load(args.gt, BallFile, "ball.json")
    shots = load(args.gt, ShotsFile, "shots.json")
    header = next(f for f in (players, poses, balls, shots) if f is not None).video
    players_at = {f.frame: f.players for f in players.frames} if players else {}
    poses_at = {f.frame: f.poses for f in poses.frames} if poses else {}
    balls_at = {f.frame: f for f in balls.frames} if balls else {}

    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, header.start_frame)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    size = (header.width, header.height)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), header.fps, size)
    for frame in range(header.start_frame, header.start_frame + header.n_frames):
        ok, img = cap.read()
        if not ok:
            print(f"video ended early at frame {frame}")
            break
        for pose in poses_at.get(frame) or []:
            colour = COLOURS[pose.player_id]
            pts = [(round(k[0]), round(k[1])) if k else None for k in pose.keypoints]
            for a, b in SKELETON:
                if pts[a] and pts[b]:
                    cv2.line(img, pts[a], pts[b], colour, 2, cv2.LINE_AA)
            for p in pts:
                if p:
                    cv2.circle(img, p, 3, colour, -1, cv2.LINE_AA)
        for box in players_at.get(frame) or []:
            x1, y1, x2, y2 = (round(v) for v in box.bbox)
            colour = COLOURS[box.player_id]
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
            label = f"P{box.player_id} {box.side}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, y1 - th - 14), (x1 + tw + 6, y1 - 2), (0, 0, 0), -1)
            cv2.putText(img, label, (x1 + 3, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        ball = balls_at.get(frame)
        if ball is not None and ball.x is not None:
            cv2.circle(img, (round(ball.x), round(ball.y)), 10, BALL, 2, cv2.LINE_AA)

        status = f"frame {frame}"
        if ball is not None and ball.visible is None:
            status += "  ball: not labelled"
        for shot in shots.shots if shots else []:
            if shot.start_frame <= frame <= shot.end_frame:
                who = f"P{shot.player_id}" if shot.player_id else "P?"
                status += f"  SHOT {shot.shot_type} ({shot.original_label}) by {who}"
                if frame == shot.hit_frame:
                    status += "  << HIT"
        cv2.rectangle(img, (0, 0), (header.width, 44), (0, 0, 0), -1)
        cv2.putText(img, status, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        writer.write(img)
    cap.release()
    writer.release()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
