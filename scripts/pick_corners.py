"""Click the 4 court corners on a video frame and save them to configs/court/<video>.yaml.

Click in this order (data contract): far-left, far-right, near-right, near-left, at the
corners of the court floor (where the court lines meet the back glass). After 4 clicks the
net and service lines are projected from the homography, so you can check them by eye.

Keys: u = undo last click, r = reset, s or Enter = save (after 4 clicks), q or Esc = quit.
A 4x magnifier of the area under the cursor helps place clicks precisely.

Usage: python scripts/pick_corners.py --video VIDEO [--frame 0] [--out PATH]
       python scripts/pick_corners.py --video VIDEO --corners "x,y;x,y;x,y;x,y"  (no window)
"""

import argparse
from pathlib import Path

import cv2

from pipeline.court.homography import (
    CORNER_NAMES,
    NET_Y_M,
    compute_homography,
    corners_path,
    save_corners,
    to_image,
)
from pipeline.video import read_frame

SERVICE_LINE_FROM_NET_M = 6.95
# Court lines in metres, to draw for checking: net, both service lines, centre service line.
CHECK_LINES = [
    ((0, NET_Y_M), (10, NET_Y_M)),
    ((0, NET_Y_M - SERVICE_LINE_FROM_NET_M), (10, NET_Y_M - SERVICE_LINE_FROM_NET_M)),
    ((0, NET_Y_M + SERVICE_LINE_FROM_NET_M), (10, NET_Y_M + SERVICE_LINE_FROM_NET_M)),
    ((5, NET_Y_M - SERVICE_LINE_FROM_NET_M), (5, NET_Y_M + SERVICE_LINE_FROM_NET_M)),
]


def screen_size() -> tuple[int, int]:
    """Screen size in the units OpenCV windows use (after Windows display scaling)."""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except (AttributeError, OSError):  # not Windows
        return 1600, 900


def parse_corners(text: str) -> list[tuple[float, float]]:
    corners = [tuple(float(v) for v in pair.split(",")) for pair in text.split(";")]
    if len(corners) != 4 or any(len(c) != 2 for c in corners):
        raise argparse.ArgumentTypeError('expected "x,y;x,y;x,y;x,y"')
    return corners


MAG_HALF = 40  # magnifier shows 80x80 source pixels
MAG_ZOOM = 4


def magnifier(img, centre: tuple[float, float]):
    """MAG_ZOOM x zoom of the source image around centre, with a crosshair."""
    x, y = round(centre[0]), round(centre[1])
    padded = cv2.copyMakeBorder(img, MAG_HALF, MAG_HALF, MAG_HALF, MAG_HALF, cv2.BORDER_CONSTANT)
    crop = padded[y : y + 2 * MAG_HALF, x : x + 2 * MAG_HALF]
    zoom = cv2.resize(crop, None, fx=MAG_ZOOM, fy=MAG_ZOOM, interpolation=cv2.INTER_NEAREST)
    mid = MAG_HALF * MAG_ZOOM
    cv2.line(zoom, (mid, 0), (mid, 2 * mid), (0, 255, 255), 1)
    cv2.line(zoom, (0, mid), (2 * mid, mid), (0, 255, 255), 1)
    cv2.rectangle(zoom, (0, 0), (2 * mid - 1, 2 * mid - 1), (255, 255, 255), 2)
    return zoom


def draw(img, corners: list[tuple[float, float]], scale: float, cursor=None):
    out = cv2.resize(img, None, fx=scale, fy=scale)

    def px(p):
        return round(p[0] * scale), round(p[1] * scale)

    for i, c in enumerate(corners):
        cv2.circle(out, px(c), 6, (0, 255, 255), -1)
        cv2.putText(out, CORNER_NAMES[i], (px(c)[0] + 8, px(c)[1] - 8), 0, 0.6, (0, 255, 255), 2)
    edges = list(zip(corners, corners[1:], strict=False))
    if len(corners) == 4:
        edges.append((corners[3], corners[0]))
    for a, b in edges:
        cv2.line(out, px(a), px(b), (0, 255, 255), 2)
    if len(corners) == 4:
        h = compute_homography(corners)
        for a, b in CHECK_LINES:
            pa, pb = to_image(h, [a, b])
            cv2.line(out, px(pa), px(pb), (0, 0, 255), 2)
        prompt = "s/Enter = save, u = undo, r = reset. Red = projected net/service lines"
    else:
        prompt = f"Click {CORNER_NAMES[len(corners)]} corner ({len(corners) + 1}/4). u = undo"
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, prompt, (10, 24), 0, 0.65, (255, 255, 255), 2)
    if cursor is not None:
        zoom = magnifier(img, cursor)
        size = zoom.shape[0]
        # Put the magnifier in the top corner away from the cursor.
        x0 = 10 if cursor[0] * scale > out.shape[1] / 2 else out.shape[1] - size - 10
        if size + 44 <= out.shape[0] and size + 10 <= out.shape[1]:
            out[44 : 44 + size, x0 : x0 + size] = zoom
    return out


def pick(img, scale: float) -> list[tuple[float, float]] | None:
    corners: list[tuple[float, float]] = []
    cursor: list[tuple[float, float]] = []
    window = "pick court corners"

    def on_mouse(event, x, y, *_):
        cursor[:] = [(x / scale, y / scale)]
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append((x / scale, y / scale))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            cv2.imshow(window, draw(img, corners, scale, cursor[0] if cursor else None))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("u") and corners:
                corners.pop()
            if key == ord("r"):
                corners.clear()
            if key in (ord("s"), 13) and len(corners) == 4:
                return corners
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Default: court_dir/<video>.yaml")
    parser.add_argument("--scale", type=float, default=None, help="Display scale (auto-fit).")
    parser.add_argument("--corners", type=parse_corners, default=None, help="Skip the window.")
    args = parser.parse_args()

    img = read_frame(args.video, args.frame)
    screen_w, screen_h = screen_size()
    # Leave room for the title bar and taskbar so the whole frame is visible.
    scale = args.scale or min(1.0, 0.9 * screen_w / img.shape[1], 0.8 * screen_h / img.shape[0])
    corners = args.corners or pick(img, scale)
    if corners is None:
        print("Quit without saving.")
        return
    out = args.out or corners_path(args.video)
    save_corners(out, corners, args.video, args.frame)
    print(f"Saved {out}: {[tuple(round(v, 1) for v in c) for c in corners]}")


if __name__ == "__main__":
    main()
