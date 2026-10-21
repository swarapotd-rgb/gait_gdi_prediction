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
# Data format shared by every script (see README "Data format")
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
J = {j: i for i, j in enumerate(JOINT_ORDER)}             # joint name -> position (0-5)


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


def walk_range(seq):
    """First and last+1 frame where at least one leg joint was detected (0, 0 if never)."""
    seen = ~np.all(np.isnan(seq) | (seq == 0), axis=1)
    if not seen.any():
        return 0, 0
    return int(np.argmax(seen)), int(len(seen) - np.argmax(seen[::-1]))


def trim_empty_frames(seq):
    """Remove frames at the start/end where no leg joint was detected at all."""
    first, last = walk_range(seq)
    return seq[first:last]


def missing_fraction(seq):
    """Fraction of values that are missing (OpenPose writes 0 or NaN)."""
    return float(np.mean(np.isnan(seq) | (seq == 0)))


def fill_missing(seq):
    """Fill missing values (0 or NaN) with linear interpolation over time."""
    df = pd.DataFrame(seq).replace(0, np.nan)
    df = df.interpolate(limit_direction="both")
    return df.to_numpy()


def centre(seq):
    """Subtract the point midway between the two hips in every frame, so the hips sit at (0, 0)."""
    xy = seq.astype(float).reshape(len(seq), len(JOINT_ORDER), 2)
    hip_mid = (xy[:, J["LHIP"]] + xy[:, J["RHIP"]]) / 2
    return (xy - hip_mid[:, None, :]).reshape(seq.shape)


def leg_length(seq):
    """Average hip-to-ankle distance over the whole video, both legs (1.0 if it cannot be measured)."""
    xy = seq.reshape(len(seq), len(JOINT_ORDER), 2)
    legs = np.concatenate([np.linalg.norm(xy[:, J[hip]] - xy[:, J[ankle]], axis=1)
                           for hip, ankle in (("LHIP", "LANK"), ("RHIP", "RANK"))])
    length = np.nanmean(legs) if len(legs) else np.nan
    return float(length) if np.isfinite(length) and length != 0 else 1.0


def normalise(seq):
    """
    Make walkers comparable regardless of body size or distance from the camera:
    centre on the hips, then divide by the average leg length. seq: (frames, 12) in JOINT_ORDER.
    """
    centred = centre(seq)
    return centred / leg_length(centred)


def cut_windows(missing, window=WINDOW, max_missing=MAX_WINDOW_MISSING):
    """
    Cut a video into non-overlapping windows of `window` frames (leftover frames are dropped).
    `missing` marks the values that were missing before filling. A window with more than
    `max_missing` missing values is mostly guessed, so it is not kept (same rule as the
    original research code).
    """
    windows = []
    for i in range(len(missing) // window):
        s, e = i * window, (i + 1) * window
        frac = float(missing[s:e].mean())
        windows.append({"start": s, "end": e, "missing": frac, "kept": frac <= max_missing})
    return windows


def video_stages(raw75):
    """
    Run every cleaning step on one video and keep each result (the app shows them one by one).
      first, last  the walk: frames before `first` and from `last` on had no leg joint at all
      raw          (T, 12) leg joints in pixels, NaN where missing
      missing      (T, 12) True where a value was missing
      filled       gaps filled by linear interpolation
      norm         centred on the hips and divided by leg length
      windows      every 4-second window: start, end, missing fraction, kept
      inputs       (n_kept, WINDOW, 12) the windows the model sees
    """
    legs = select_joints(raw75)
    first, last = walk_range(legs)
    raw = legs[first:last]
    missing = np.isnan(raw) | (raw == 0)
    raw = np.where(missing, np.nan, raw)
    filled = fill_missing(raw)
    norm = normalise(filled)
    windows = cut_windows(missing)
    kept = [w for w in windows if w["kept"]]
    inputs = np.array([norm[w["start"]:w["end"]] for w in kept], dtype=np.float32).reshape(-1, WINDOW, 12)
    return {"first": first, "last": last, "raw": raw, "missing": missing, "filled": filled,
            "norm": norm, "windows": windows, "kept": kept, "inputs": inputs}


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
    stages = video_stages(load_video(path))
    if len(stages["raw"]) < WINDOW or stages["missing"].mean() > MAX_MISSING:
        return []
    return list(stages["inputs"])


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
