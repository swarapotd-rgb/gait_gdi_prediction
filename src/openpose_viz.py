"""
Pictures of the OpenPose output for the test-video walkthrough in the Streamlit app.

The clinic videos themselves were never released (patient privacy). What the dataset contains
is OpenPose's output for every frame: 25 body points x (x, y, confidence) in the original
640 x 480 camera image. This module redraws that output so we can watch the walk exactly
as OpenPose saw it, and then follow the same frames through our pipeline.
"""
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from preprocess import FPS, JOINT_ORDER, OPENPOSE_IDS

FRAME_W, FRAME_H = 640, 480          # size of the original clinic video frames

# OpenPose BODY_25 point names (index = position in the 75-number row / 3)
BODY25 = ["Nose", "Neck", "R shoulder", "R elbow", "R wrist", "L shoulder", "L elbow", "L wrist",
          "Mid hip", "R hip", "R knee", "R ankle", "L hip", "L knee", "L ankle", "R eye", "L eye",
          "R ear", "L ear", "L big toe", "L small toe", "L heel", "R big toe", "R small toe", "R heel"]
EDGES = [(1, 8), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 0), (0, 15), (15, 17), (0, 16),
         (16, 18), (8, 9), (8, 12), (9, 10), (10, 11), (12, 13), (13, 14), (14, 19), (19, 20), (14, 21),
         (11, 22), (22, 23), (11, 24)]
USED = {OPENPOSE_IDS[j]: j for j in JOINT_ORDER}          # 6 joints the model uses
LEFT_IDS, RIGHT_IDS = {12, 13, 14, 19, 20, 21}, {9, 10, 11, 22, 23, 24}

# colours in BGR (OpenCV)
BG, GRID_C, HUD = (43, 25, 20), (66, 48, 40), (214, 202, 196)
BLUE, ORANGE, BODY, FAINT = (214, 120, 42), (52, 104, 235), (226, 222, 218), (98, 84, 78)
BLUE_LIGHT, ORANGE_LIGHT = (239, 195, 156), (156, 183, 245)


def points(raw75, t):
    """(25, 3) array of x, y, confidence for frame t. NaN or 0 means not detected."""
    p = raw75[t].reshape(25, 3).astype(float)
    bad = np.isnan(p).any(axis=1) | (p[:, 2] <= 0) | ((p[:, 0] == 0) & (p[:, 1] == 0))
    p[bad] = np.nan
    return p


def _edge_colour(a, b, legs_only):
    if a in LEFT_IDS and b in LEFT_IDS or {a, b} <= {12, 13, 14}:
        return BLUE, (a in USED and b in USED)
    if a in RIGHT_IDS and b in RIGHT_IDS or {a, b} <= {9, 10, 11}:
        return ORANGE, (a in USED and b in USED)
    return (FAINT if legs_only else BODY), False


def draw_frame(raw75, t, mode="full", scale=1.0, trail=0, hud=True, half_line=False):
    """
    One frame of OpenPose output drawn on a dark 'camera' background.
    mode: "full"  all 25 points (what OpenPose finds)
          "legs"  the 6 points we keep are bright, everything else faded
    """
    W, H = int(FRAME_W * scale), int(FRAME_H * scale)
    img = np.full((H, W, 3), BG, np.uint8)
    for gx in range(0, FRAME_W, 40):
        cv2.line(img, (int(gx * scale), 0), (int(gx * scale), H), GRID_C, 1)
    for gy in range(0, FRAME_H, 40):
        cv2.line(img, (0, int(gy * scale)), (W, int(gy * scale)), GRID_C, 1)
    if half_line:
        for y in range(0, H, 12):
            cv2.line(img, (W // 2, y), (W // 2, y + 6), (120, 110, 104), 1)

    legs_only = mode == "legs"
    p = points(raw75, t) if t < len(raw75) else np.full((25, 3), np.nan)

    def xy(i):
        return int(p[i, 0] * scale), int(p[i, 1] * scale)

    # motion trail of the two ankles over the previous frames
    for k in range(trail, 0, -1):
        if t - k < 0:
            continue
        q = points(raw75, t - k)
        fade = 1 - k / (trail + 1)
        for idx, col in ((14, BLUE), (11, ORANGE)):
            if not np.isnan(q[idx, 0]):
                c = tuple(int(BG[i] + (col[i] - BG[i]) * fade * 0.8) for i in range(3))
                cv2.circle(img, (int(q[idx, 0] * scale), int(q[idx, 1] * scale)), max(1, int(3 * scale)), c, -1,
                           cv2.LINE_AA)

    if np.isnan(p[:, 0]).all():
        msg = "no person detected"
        size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, 1)[0]
        cv2.putText(img, msg, ((W - size[0]) // 2, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, HUD, 1,
                    cv2.LINE_AA)
    else:
        for a, b in EDGES:
            if np.isnan(p[a, 0]) or np.isnan(p[b, 0]):
                continue
            col, used = _edge_colour(a, b, legs_only)
            thick = max(1, int((4 if used or not legs_only else 1) * scale + 0.5))
            if legs_only and not used and col != FAINT:
                col = BLUE_LIGHT if col == BLUE else ORANGE_LIGHT
                col = tuple(int(BG[i] + (col[i] - BG[i]) * 0.35) for i in range(3))
            cv2.line(img, xy(a), xy(b), col, thick, cv2.LINE_AA)
        if not np.isnan(p[9, 0]) and not np.isnan(p[12, 0]) and legs_only:
            cv2.line(img, xy(9), xy(12), (150, 150, 150), max(1, int(2 * scale)), cv2.LINE_AA)
        for i in range(25):
            if np.isnan(p[i, 0]):
                continue
            conf = float(np.clip(p[i, 2], 0, 1))
            col = BLUE if i in LEFT_IDS else ORANGE if i in RIGHT_IDS else BODY
            if legs_only and i not in USED:
                col = FAINT
            r = (2.5 + 3.5 * conf) * scale * (1.35 if (legs_only and i in USED) else 1)
            cv2.circle(img, xy(i), max(2, int(r)), col, -1, cv2.LINE_AA)
            if legs_only and i in USED:
                cv2.circle(img, xy(i), max(3, int(r)) + 1, (255, 255, 255), 1, cv2.LINE_AA)

    if hud:
        f = 0.42 * max(scale, 0.75)
        cv2.circle(img, (int(14 * scale) + 4, int(16 * scale) + 2), 5, (60, 60, 235), -1, cv2.LINE_AA)
        cv2.putText(img, f"frame {t}  |  {t / FPS:.2f} s", (int(14 * scale) + 16, int(16 * scale) + 7),
                    cv2.FONT_HERSHEY_SIMPLEX, f, HUD, 1, cv2.LINE_AA)
        tag = "kept: 6 leg joints = 12 numbers" if legs_only else "OpenPose output: 25 body points"
        size = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, f, 1)[0]
        cv2.putText(img, tag, (W - size[0] - 12, H - 12), cv2.FONT_HERSHEY_SIMPLEX, f, HUD, 1, cv2.LINE_AA)
    return img


def encode_gif(frames_bgr, ms_per_frame):
    images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]
    buf = BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:], duration=ms_per_frame,
                   loop=0, optimize=False, disposal=1)
    return buf.getvalue()


def camera_gif(raw75, start=0, end=None, step=2, mode="full", scale=0.75, trail=0, max_frames=300):
    """The walk as OpenPose saw it, frame by frame, as a looping GIF (plays in real time)."""
    end = len(raw75) if end is None else min(end, len(raw75))
    idx = list(range(start, end, step))[:max_frames]
    frames = [draw_frame(raw75, t, mode=mode, scale=scale, trail=trail) for t in idx]
    return encode_gif(frames, int(1000 / FPS * step))


def stick(norm_frame, size, lim, text=None):
    """Normalised 6-joint frame drawn on a light square (hips at the cross)."""
    img = np.full((size, size, 3), 248, np.uint8)
    c = size / 2
    cv2.line(img, (int(c), 0), (int(c), size), (226, 226, 226), 1)
    cv2.line(img, (0, int(size * 0.2)), (size, int(size * 0.2)), (226, 226, 226), 1)
    pts = norm_frame.reshape(len(JOINT_ORDER), 2)
    J = {n: i for i, n in enumerate(JOINT_ORDER)}

    def p(n):
        x, y = pts[J[n]]
        return int(c + x / lim * c * 0.85), int(size * 0.2 + y / lim * size * 0.75)

    for a, b, col in (("LHIP", "LKNE", BLUE), ("LKNE", "LANK", BLUE), ("RHIP", "RKNE", ORANGE),
                      ("RKNE", "RANK", ORANGE), ("LHIP", "RHIP", (150, 150, 150))):
        cv2.line(img, p(a), p(b), col, 4, cv2.LINE_AA)
    for n in JOINT_ORDER:
        cv2.circle(img, p(n), 6, BLUE if n[0] == "L" else ORANGE, -1, cv2.LINE_AA)
    cv2.drawMarker(img, (int(c), int(size * 0.2)), (40, 40, 40), cv2.MARKER_CROSS, 14, 2)
    if text:
        cv2.putText(img, text, (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
    return img


def window_gif(window, title, step=2, size=220):
    """One normalised 4-second window as the model sees it, animated."""
    lim = max(1.3, float(np.abs(window).max()) * 1.05)
    frames = [stick(window[t], size, lim, f"{title}   {t / FPS:.1f} s") for t in range(0, len(window), step)]
    return encode_gif(frames, int(1000 / FPS * step))


def before_after_gif(raw75, norm12, first, start, n=100, step=2, height=300):
    """
    Side by side, same moment: left = camera pixels (person moves and changes size),
    right = after normalising (hips fixed at the centre, size in leg lengths).
    raw75 is the untrimmed OpenPose array, norm12 the trimmed + normalised walk starting at frame `first`.
    """
    scale = height / FRAME_H
    lim = max(1.3, float(np.nanmax(np.abs(norm12[start:start + n]))) * 1.05)
    frames = []
    for k in range(0, n, step):
        t = start + k
        left = draw_frame(raw75, first + t, mode="legs", scale=scale, hud=False)
        right = stick(norm12[t], height, lim)
        gap = np.full((height, 14, 3), 255, np.uint8)
        frame = np.hstack([left, gap, right])
        cv2.putText(frame, "camera pixels", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HUD, 1, cv2.LINE_AA)
        cv2.putText(frame, "after normalising", (left.shape[1] + 24, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{(first + t) / FPS:.2f} s", (left.shape[1] + 24, height - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 110, 110), 1, cv2.LINE_AA)
        frames.append(frame)
    return encode_gif(frames, int(1000 / FPS * step))


def frame_table(raw75, t):
    """The 25 rows OpenPose wrote for one frame (what one JSON file holds)."""
    p = raw75[t].reshape(25, 3)
    rows = []
    for i, name in enumerate(BODY25):
        x, y, c = p[i]
        found = not (np.isnan(x) or (x == 0 and y == 0))
        rows.append({"#": i, "body point": name,
                     "x (px)": round(float(x), 1) if found else None,
                     "y (px)": round(float(y), 1) if found else None,
                     "confidence": round(float(c), 2) if found else None,
                     "model uses": "✔ " + USED[i] if i in USED else ""})
    return rows


def how_openpose_works(raw75, t, height=300):
    """
    Three panels rebuilt from the real output of one frame, to explain what OpenPose does:
      1. confidence maps: a bright blob where the network thinks each body part is
      2. part connections: which parts belong together (so it can tell people apart)
      3. the final skeleton: the peak of each blob becomes a point (x, y, confidence)
    """
    p = points(raw75, t)
    ok = ~np.isnan(p[:, 0])
    x0, x1 = np.nanmin(p[ok, 0]), np.nanmax(p[ok, 0])
    y0, y1 = np.nanmin(p[ok, 1]), np.nanmax(p[ok, 1])
    side = max(x1 - x0, y1 - y0) * 1.15
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = height / side

    def xy(i):
        return int((p[i, 0] - cx) * s + height / 2), int((p[i, 1] - cy) * s + height / 2)

    yy, xx = np.mgrid[0:height, 0:height]
    heat = np.zeros((height, height), np.float32)
    sigma = height / 45
    for i in np.where(ok)[0]:
        px, py = xy(i)
        heat = np.maximum(heat, p[i, 2] * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * sigma ** 2)))
    heat_img = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    paf = np.full((height, height, 3), BG, np.uint8)
    for a, b in EDGES:
        if not (ok[a] and ok[b]):
            continue
        col = _edge_colour(a, b, False)[0]
        pa, pb = np.array(xy(a)), np.array(xy(b))
        n = max(2, int(np.linalg.norm(pb - pa) / 9))
        for k in range(n):
            q0, q1 = pa + (pb - pa) * (k / n), pa + (pb - pa) * ((k + 0.6) / n)
            cv2.arrowedLine(paf, tuple(map(int, q0)), tuple(map(int, q1)), col, 2, cv2.LINE_AA, tipLength=0.5)

    skel = np.full((height, height, 3), BG, np.uint8)
    for a, b in EDGES:
        if ok[a] and ok[b]:
            col, _ = _edge_colour(a, b, False)
            cv2.line(skel, xy(a), xy(b), col, 3, cv2.LINE_AA)
    for i in np.where(ok)[0]:
        col = BLUE if i in LEFT_IDS else ORANGE if i in RIGHT_IDS else BODY
        cv2.circle(skel, xy(i), 5, col, -1, cv2.LINE_AA)

    gap = np.full((height, 12, 3), 255, np.uint8)
    return cv2.cvtColor(np.hstack([heat_img, gap, paf, gap, skel]), cv2.COLOR_BGR2RGB)
