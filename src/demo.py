"""
Live demo: predict GDI from a walking video.

Pipeline:  video -> MediaPipe finds the body joints in every frame -> same cleaning and
           normalisation as the training data -> 100-frame windows -> trained model
           -> average of the window predictions = predicted GDI.

Run:
  python src/demo.py --video my_walk.mp4                 # real video (uses models/lstm.pt)
  python src/demo.py --video my_walk.mp4 --model models/cnn.pt
  python src/demo.py --from_test 5                       # backup demo: 5 test-set videos

Recording tips: phone held steady, whole body visible head to feet, walk across the
frame for at least 8-10 seconds, plain background, good light.

NOTE: this is a demonstration of the pipeline, not a medical result. MediaPipe joints are
slightly different from the OpenPose joints the model was trained on, and the training data
comes from patients at one clinic.
"""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

from models import load_model, predict
from preprocess import (FPS, JOINT_ORDER, WINDOW, fill_missing, good_windows, make_windows,
                        normalise, trim_empty_frames)

# MediaPipe Pose landmark numbers for our 6 joints (same order as JOINT_ORDER)
MEDIAPIPE_IDS = {"LHIP": 23, "LKNE": 25, "LANK": 27, "RHIP": 24, "RKNE": 26, "RANK": 28}
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
POSE_MODEL_PATH = "models/pose_landmarker_full.task"


def get_pose_model():
    """Download MediaPipe's pose model file once (about 9 MB)."""
    if not os.path.exists(POSE_MODEL_PATH):
        os.makedirs(os.path.dirname(POSE_MODEL_PATH), exist_ok=True)
        print("Downloading MediaPipe pose model...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
    return POSE_MODEL_PATH


def extract_keypoints(video_path):
    """
    Returns a (frames, 12) array of pixel x, y for the 6 leg joints, sampled at 25 fps
    to match the training data. Frames where no person is found are NaN.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=get_pose_model()),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    rows, next_t, frame_i = [], 0.0, 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_i / src_fps
            frame_i += 1
            if t + 1e-9 < next_t:          # skip frames to resample to 25 fps
                continue
            next_t += 1.0 / FPS
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, int(t * 1000))
            row = np.full(len(JOINT_ORDER) * 2, np.nan)
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                for i, j in enumerate(JOINT_ORDER):
                    p = lm[MEDIAPIPE_IDS[j]]
                    if p.visibility is None or p.visibility > 0.3:
                        row[2 * i], row[2 * i + 1] = p.x * w, p.y * h   # to pixels, like OpenPose
            rows.append(row)
    cap.release()
    print(f"Read {frame_i} frames at {src_fps:.0f} fps -> {len(rows)} frames at {FPS} fps")
    return np.array(rows)


def keypoints_to_windows(seq):
    """Apply exactly the same preprocessing as the training data."""
    seq = trim_empty_frames(seq)
    if len(seq) < WINDOW:
        raise SystemExit(f"Need at least {WINDOW} usable frames ({WINDOW / FPS:.0f} s of walking), "
                         f"got {len(seq)}. Record a longer video with the whole body visible.")
    clean = normalise(fill_missing(seq))
    windows = good_windows(seq, clean)
    if not windows:
        print("Warning: the legs were hidden in many frames; using all windows anyway.")
        windows = make_windows(clean)
    return np.stack(windows)


def describe(gdi):
    if gdi >= 90:
        return "close to typical walking"
    if gdi >= 80:
        return "mild deviation from typical walking"
    if gdi >= 70:
        return "moderate deviation from typical walking"
    return "large deviation from typical walking"


def demo_video(args):
    model, y_mean, y_std = load_model(args.model)
    windows = keypoints_to_windows(extract_keypoints(args.video))
    preds = predict(model, windows, y_mean, y_std)
    gdi = float(preds.mean())
    print(f"\nWindows analysed: {len(windows)} (each {WINDOW} frames = {WINDOW / FPS:.0f} s)")
    print("Per-window predictions:", ", ".join(f"{p:.1f}" for p in preds))
    print(f"\nPredicted GDI: {gdi:.1f}  ->  {describe(gdi)}")
    print("(Pipeline demonstration only - not a medical assessment.)")


def demo_test_set(args):
    """Backup demo: predict on unseen test-set videos and compare with the true GDI."""
    model, y_mean, y_std = load_model(args.model)
    X = np.load(os.path.join(args.data_dir, "X_test.npy"))
    y = np.load(os.path.join(args.data_dir, "y_test.npy"))
    meta = pd.read_csv(os.path.join(args.data_dir, "meta_test.csv"))
    meta["pred"] = predict(model, X, y_mean, y_std)
    meta["true"] = y
    per_video = meta.groupby("videoid")[["true", "pred"]].mean()
    sample = per_video.sample(min(args.from_test, len(per_video)), random_state=None)
    print(f"{'Video':>10} {'True GDI':>9} {'Predicted':>10} {'Error':>7}")
    for vid, r in sample.iterrows():
        print(f"{vid:>10} {r.true:9.1f} {r.pred:10.1f} {r.pred - r.true:+7.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="path to a walking video")
    ap.add_argument("--model", default="models/lstm.pt")
    ap.add_argument("--from_test", type=int, help="backup demo on N test-set videos")
    ap.add_argument("--data_dir", default="data/processed")
    args = ap.parse_args()
    if args.from_test:
        demo_test_set(args)
    elif args.video:
        demo_video(args)
    else:
        ap.error("give --video <file> or --from_test <N>")


if __name__ == "__main__":
    main()
