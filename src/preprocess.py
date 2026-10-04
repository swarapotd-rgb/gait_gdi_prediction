"""
Step 1 of the pipeline: clean the raw OpenPose keypoints and make train/val/test files.

Input (from the mobile-gaitlab dataset):
  - a folder of per-video CSVs:  <video_dir>/<videoid>.csv
      rows = frames (25 fps), 75 columns = 25 OpenPose keypoints x (x, y, confidence)
  - a labels CSV (alldata_processed.csv) with columns: videoid, Patient_ID, side, GDI

Output (in data/processed/):
  X_train.npy, X_val.npy, X_test.npy   shape (windows, WINDOW, 12)
  y_train.npy, y_val.npy, y_test.npy   shape (windows,)  -> GDI
  meta_train.csv, ...                  which video / patient each window came from

Run:
  python src/preprocess.py --video_dir data/raw/video_csvs --labels data/raw/alldata_processed.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---------------------------------------------------------------------------
# Agreed data format (must match README "Data format" and Person B's code)
# ---------------------------------------------------------------------------
FPS = 25            # frames per second of the original videos
WINDOW = 100        # frames per sample (4 seconds of walking)
MAX_MISSING = 0.30  # drop a video if more than 30% of its keypoint values are missing
MAX_WINDOW_MISSING = 0.25  # drop a 100-frame window if more than 25% of its values are missing
SEED = 42

# OpenPose BODY_25 joint numbers
OPENPOSE_IDS = {"LHIP": 12, "LKNE": 13, "LANK": 14, "RHIP": 9, "RKNE": 10, "RANK": 11}
# Feature order in every X file: each joint gives (x, y) -> 12 features per frame
JOINT_ORDER = ["LHIP", "LKNE", "LANK", "RHIP", "RKNE", "RANK"]
FEATURE_NAMES = [f"{j}_{c}" for j in JOINT_ORDER for c in ("x", "y")]
# Column index of each joint inside our 12-feature array
COL = {j: (2 * i, 2 * i + 1) for i, j in enumerate(JOINT_ORDER)}


def load_video(path):
    """Read one video CSV as a (frames, 75) array. Empty files (no person ever found) give 0 rows."""
    if os.path.getsize(path) == 0:
        return np.empty((0, 75))
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    return raw if raw.shape[1] == 75 else np.empty((0, 75))


def select_joints(raw):
    """Keep only x, y of the 6 leg joints from a (frames, 75) OpenPose array."""
    cols = []
    for j in JOINT_ORDER:
        k = OPENPOSE_IDS[j]
        cols += [3 * k, 3 * k + 1]          # x and y (skip confidence)
    return raw[:, cols].astype(float)


def trim_empty_frames(seq):
    """Remove frames at the start/end where no leg joint was detected at all."""
    seen = ~np.all(np.isnan(seq) | (seq == 0), axis=1)
    if not seen.any():
        return seq[:0]
    first, last = np.argmax(seen), len(seen) - np.argmax(seen[::-1])
    return seq[first:last]


def missing_fraction(seq):
    """Fraction of values that are missing (OpenPose writes 0 or NaN)."""
    return float(np.mean(np.isnan(seq) | (seq == 0)))


def fill_missing(seq):
    """Fill missing values (0 or NaN) with linear interpolation over time."""
    df = pd.DataFrame(seq).replace(0, np.nan)
    df = df.interpolate(limit_direction="both")
    return df.to_numpy()


def normalise(seq):
    """
    Make walkers comparable regardless of body size or distance from the camera.
      1. Centre: subtract the mid-point of the two hips in every frame.
      2. Scale: divide by average leg length (hip-to-ankle distance over the video).
    seq: (frames, 12) in JOINT_ORDER. Person B imports this exact function for the demo.
    """
    seq = seq.copy().astype(float)
    xy = seq.reshape(len(seq), len(JOINT_ORDER), 2)        # (frames, joints, 2)
    hip_mid = (xy[:, JOINT_ORDER.index("LHIP")] + xy[:, JOINT_ORDER.index("RHIP")]) / 2
    xy = xy - hip_mid[:, None, :]

    left_leg = np.linalg.norm(xy[:, JOINT_ORDER.index("LHIP")] - xy[:, JOINT_ORDER.index("LANK")], axis=1)
    right_leg = np.linalg.norm(xy[:, JOINT_ORDER.index("RHIP")] - xy[:, JOINT_ORDER.index("RANK")], axis=1)
    leg_length = np.nanmean(np.concatenate([left_leg, right_leg]))
    if not np.isfinite(leg_length) or leg_length == 0:
        leg_length = 1.0
    xy = xy / leg_length
    return xy.reshape(len(seq), -1)


def make_windows(seq, window=WINDOW):
    """Cut a video into non-overlapping windows of `window` frames. Leftover frames are dropped."""
    n = len(seq) // window
    return [seq[i * window:(i + 1) * window] for i in range(n)]


def good_windows(raw_seq, clean_seq, window=WINDOW, max_missing=MAX_WINDOW_MISSING):
    """
    Keep only windows where the patient was actually visible.
    raw_seq is before filling (to measure missing values), clean_seq is after filling + normalising.
    A window with more than `max_missing` missing values is mostly guessed, so it is dropped
    (e.g. before the patient walks into the frame). Same rule as the original research code.
    """
    missing = np.isnan(raw_seq) | (raw_seq == 0)
    keep = []
    for i in range(len(clean_seq) // window):
        part = slice(i * window, (i + 1) * window)
        if missing[part].mean() <= max_missing:
            keep.append(clean_seq[part])
    return keep


def load_labels(path):
    """One row per video: videoid, patient_id, GDI (average of left and right side)."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["GDI"])
    labels = (df.groupby("videoid", as_index=False)
                .agg(patient_id=("Patient_ID", "first"), GDI=("GDI", "mean")))
    labels["videoid"] = labels["videoid"].astype(str)
    return labels


def process_video(path):
    """Load one video CSV and return its list of clean, normalised windows (empty if unusable)."""
    seq = trim_empty_frames(select_joints(load_video(path)))
    if len(seq) < WINDOW or missing_fraction(seq) > MAX_MISSING:
        return []
    return good_windows(seq, normalise(fill_missing(seq)))


def patient_split(patient_ids, seed=SEED):
    """70/15/15 split where all windows of a patient stay in the same set."""
    idx = np.arange(len(patient_ids))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss.split(idx, groups=patient_ids))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=patient_ids[temp_idx]))
    return train_idx, temp_idx[val_rel], temp_idx[test_rel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default="data/raw/video_csvs")
    ap.add_argument("--labels", default="data/raw/alldata_processed.csv")
    ap.add_argument("--out_dir", default="data/processed")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    labels = load_labels(args.labels)
    print(f"Videos with a GDI label: {len(labels)}  |  patients: {labels.patient_id.nunique()}")

    X, y, meta = [], [], []
    skipped = {"no_file": 0, "too_short_or_missing": 0}
    for row in labels.itertuples():
        path = os.path.join(args.video_dir, f"{row.videoid}.csv")
        if not os.path.exists(path):
            skipped["no_file"] += 1
            continue
        windows = process_video(path)
        if not windows:
            skipped["too_short_or_missing"] += 1
            continue
        for w in windows:
            X.append(w)
            y.append(row.GDI)
            meta.append((row.videoid, row.patient_id))

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.float32)
    meta = pd.DataFrame(meta, columns=["videoid", "patient_id"])
    print(f"Skipped videos: {skipped}")
    print(f"Windows made: {len(X)} from {meta.videoid.nunique()} videos")

    tr, va, te = patient_split(meta.patient_id.to_numpy())

    # Check: no patient appears in two sets (prevents data leakage)
    p = meta.patient_id.to_numpy()
    assert not set(p[tr]) & set(p[va])
    assert not set(p[tr]) & set(p[te])
    assert not set(p[va]) & set(p[te])

    for name, idx in (("train", tr), ("val", va), ("test", te)):
        np.save(os.path.join(args.out_dir, f"X_{name}.npy"), X[idx])
        np.save(os.path.join(args.out_dir, f"y_{name}.npy"), y[idx])
        meta.iloc[idx].to_csv(os.path.join(args.out_dir, f"meta_{name}.csv"), index=False)
        print(f"{name:5s}: X {X[idx].shape}, patients {meta.iloc[idx].patient_id.nunique()}, "
              f"GDI mean {y[idx].mean():.1f}")


if __name__ == "__main__":
    main()
