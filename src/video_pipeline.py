"""
Step-by-step version of the demo pipeline, used by the Streamlit app (app.py).

It does exactly what demo.py does, but keeps every intermediate result so the app can
show each stage: raw video -> pose detection -> raw keypoints -> gap filling ->
normalisation -> 4-second windows -> model input -> prediction.
"""
import os

import cv2
import numpy as np
import torch

from demo import MEDIAPIPE_IDS, get_pose_model
from preprocess import FPS, JOINT_ORDER, MAX_WINDOW_MISSING, WINDOW, fill_missing, normalise

# MediaPipe body lines used to draw the full skeleton on the video
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
              (28, 30), (30, 32), (28, 32)]
# Lines between the 6 joints the model uses
LEG_EDGES = [("LHIP", "LKNE"), ("LKNE", "LANK"), ("RHIP", "RKNE"), ("RKNE", "RANK"), ("LHIP", "RHIP")]
J = {name: i for i, name in enumerate(JOINT_ORDER)}

# Colours (BGR for OpenCV): left leg blue, right leg orange, rest grey
LEFT_BGR, RIGHT_BGR, BODY_BGR = (214, 120, 42), (52, 104, 235), (180, 180, 180)


# --------------------------------------------------------------------------------------
# Stage 1-2: read the video and detect the pose in every frame
# --------------------------------------------------------------------------------------
def extract_pose(video_path, max_seconds=30, thumb_width=320, progress=None):
    """
    Returns a dict with:
      keypoints  (T, 12)  pixel x, y of the 6 leg joints at 25 fps (NaN = not detected)
      landmarks  (T, 33, 2) all MediaPipe points, for drawing the full skeleton
      thumbs     list of small JPEG frames (one per 25-fps frame) for the visuals
      src_fps, n_src_frames, width, height, thumb_scale
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = thumb_width / max(width, 1)

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=get_pose_model()),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    kps, lms, thumbs = [], [], []
    next_t, frame_i, max_frames = 0.0, 0, int(max_seconds * FPS)
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while len(kps) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_i / src_fps
            frame_i += 1
            if t + 1e-9 < next_t:                       # resample to 25 fps
                continue
            next_t += 1.0 / FPS
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                 int(t * 1000))
            kp = np.full(len(JOINT_ORDER) * 2, np.nan)
            lm = np.full((33, 2), np.nan)
            if result.pose_landmarks:
                pts = result.pose_landmarks[0]
                for k, p in enumerate(pts):
                    if p.visibility is None or p.visibility > 0.3:
                        lm[k] = (p.x * width, p.y * height)
                for i, name in enumerate(JOINT_ORDER):
                    kp[2 * i:2 * i + 2] = lm[MEDIAPIPE_IDS[name]]
            kps.append(kp)
            lms.append(lm)
            small = cv2.resize(frame, (thumb_width, max(1, int(height * scale))))
            thumbs.append(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            if progress and total:
                progress(min(frame_i / min(total, max_seconds * src_fps), 1.0))
    cap.release()
    return {"keypoints": np.array(kps), "landmarks": np.array(lms), "thumbs": thumbs,
            "src_fps": src_fps, "n_src_frames": frame_i, "width": width, "height": height,
            "thumb_scale": scale}


# --------------------------------------------------------------------------------------
# Stage 3-6: the same preprocessing as training, keeping every intermediate result
# --------------------------------------------------------------------------------------
def preprocess_stages(keypoints):
    """
    Returns a dict with every stage:
      offset    frames removed at the start (before the person appears)
      raw       (T, 12) pixels, NaN where a joint was not found
      missing   (T, 12) True where a value was missing
      filled    (T, 12) gaps filled by linear interpolation
      norm      (T, 12) centred on the hips, divided by leg length
      windows   list of dicts: start, end, missing (fraction), kept (bool)
      inputs    (n_kept, 100, 12) the windows the model will see
    """
    missing_all = np.isnan(keypoints) | (keypoints == 0)
    seen = ~missing_all.all(axis=1)
    if not seen.any():
        raise ValueError("No person was detected in the video.")
    first, last = int(np.argmax(seen)), int(len(seen) - np.argmax(seen[::-1]))
    raw = keypoints[first:last].astype(float)
    raw[missing_all[first:last]] = np.nan
    missing = np.isnan(raw)
    if len(raw) < WINDOW:
        raise ValueError(f"Need at least {WINDOW} frames ({WINDOW / FPS:.0f} s) with the person visible, "
                         f"got {len(raw)}. Use a longer video with the whole body in frame.")
    filled = fill_missing(raw)
    norm = normalise(filled)

    windows = []
    for i in range(len(norm) // WINDOW):
        s, e = i * WINDOW, (i + 1) * WINDOW
        frac = float(missing[s:e].mean())
        windows.append({"start": s, "end": e, "missing": frac, "kept": frac <= MAX_WINDOW_MISSING})
    kept = [w for w in windows if w["kept"]]
    fallback = False
    if not kept:                       # same fallback as demo.py
        kept, fallback = windows, True
    inputs = np.stack([norm[w["start"]:w["end"]] for w in kept]).astype(np.float32)
    return {"offset": first, "raw": raw, "missing": missing, "filled": filled, "norm": norm,
            "windows": windows, "inputs": inputs, "used_windows": kept, "fallback": fallback}


# --------------------------------------------------------------------------------------
# Stage 7-8: what the model sees, and why it predicts what it does
# --------------------------------------------------------------------------------------
def scaled_input(model, window):
    """The window after the model's own input standardisation (what the network actually sees)."""
    with torch.no_grad():
        x = torch.as_tensor(window[None], dtype=torch.float32)
        return model.scaler(x)[0].numpy()


def saliency(model, window):
    """
    How much each joint coordinate at each moment influenced the prediction.
    = size of the gradient of the predicted GDI with respect to the input.
    """
    x = torch.as_tensor(window[None], dtype=torch.float32).requires_grad_(True)
    with torch.enable_grad():
        model(x).sum().backward()
    return x.grad[0].abs().numpy()                     # (frames, 12)


def activations(model, window):
    """
    Output of the model's first layer over time.
    CNN: 32 movement detectors (filters). LSTM: 64 memory units.
    Returns (channels, frames).
    """
    x = torch.as_tensor(window[None], dtype=torch.float32)
    with torch.no_grad():
        if hasattr(model, "conv"):
            act = model.conv[0](model.scaler(x).transpose(1, 2))[0]      # (32, 100)
        else:
            act = model.lstm(model.scaler(x))[0][0].T                     # (64, 100)
    return act.numpy()


# --------------------------------------------------------------------------------------
# Animated GIFs (drawn with OpenCV so they are fast)
# --------------------------------------------------------------------------------------
def _encode_gif(frames_bgr, ms_per_frame):
    from io import BytesIO
    from PIL import Image
    images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr]
    buf = BytesIO()
    images[0].save(buf, format="GIF", save_all=True, append_images=images[1:],
                   duration=ms_per_frame, loop=0, optimize=False, disposal=1)
    return buf.getvalue()


def skeleton_video_gif(video, stages, window_index=0, step=2):
    """The original video frames with the detected skeleton drawn on top."""
    w = stages["used_windows"][min(window_index, len(stages["used_windows"]) - 1)]
    s = stages["offset"] + w["start"]
    scale = video["thumb_scale"]
    frames = []
    for t in range(s, min(s + WINDOW, len(video["thumbs"])), step):
        img = cv2.imdecode(np.frombuffer(video["thumbs"][t], np.uint8), cv2.IMREAD_COLOR)
        lm = video["landmarks"][t] * scale
        for a, b in BODY_EDGES:
            if not (np.isnan(lm[a]).any() or np.isnan(lm[b]).any()):
                color = LEFT_BGR if (a, b) in [(23, 25), (25, 27)] else \
                    RIGHT_BGR if (a, b) in [(24, 26), (26, 28)] else BODY_BGR
                thick = 3 if color != BODY_BGR else 1
                cv2.line(img, tuple(map(int, lm[a])), tuple(map(int, lm[b])), color, thick, cv2.LINE_AA)
        for idx, color in [(23, LEFT_BGR), (25, LEFT_BGR), (27, LEFT_BGR),
                           (24, RIGHT_BGR), (26, RIGHT_BGR), (28, RIGHT_BGR)]:
            if not np.isnan(lm[idx]).any():
                cv2.circle(img, tuple(map(int, lm[idx])), 4, color, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(map(int, lm[idx])), 4, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
    return _encode_gif(frames, int(1000 / FPS * step))


def stick_figure_gif(window, step=2, size=260, title=None):
    """
    Animated stick figure of one normalised 4-second window (hips at the centre,
    body size scaled by leg length). This is the movement the model 'watches'.
    """
    pts = window.reshape(len(window), len(JOINT_ORDER), 2)
    lim = max(1.4, float(np.nanmax(np.abs(pts))) * 1.1)
    frames = []
    for t in range(0, len(pts), step):
        img = np.full((size, size, 3), 252, np.uint8)
        c = size / 2

        def p(name):
            x, y = pts[t, J[name]]
            return int(c + x / lim * c * 0.9), int(size * 0.18 + y / lim * size * 0.8)

        cv2.line(img, (0, int(size * 0.18)), (size, int(size * 0.18)), (225, 225, 225), 1)
        for a, b in LEG_EDGES:
            color = LEFT_BGR if a[0] == "L" and b[0] == "L" else \
                RIGHT_BGR if a[0] == "R" and b[0] == "R" else (120, 120, 120)
            cv2.line(img, p(a), p(b), color, 4, cv2.LINE_AA)
        for name in JOINT_ORDER:
            cv2.circle(img, p(name), 5, LEFT_BGR if name[0] == "L" else RIGHT_BGR, -1, cv2.LINE_AA)
        cv2.putText(img, f"{t / FPS:4.1f} s", (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (80, 80, 80), 1, cv2.LINE_AA)
        if title:
            cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
        frames.append(img)
    return _encode_gif(frames, int(1000 / FPS * step))


def load_video_file(path):
    """Read a whole video file into bytes (used for st.video)."""
    with open(path, "rb") as f:
        return f.read()


def list_demo_videos(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith((".mp4", ".mov", ".avi", ".m4v")))
