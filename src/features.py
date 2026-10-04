"""
Step 2: turn each 100-frame window into a short list of gait features for the classic ML models.

Features (for left and right leg):
  - knee angle: range, mean, min       (stiff or crouched knees)
  - ankle height range                 (how much the foot lifts)
  - step frequency (steps per second)  (cadence)
  - left minus right differences       (symmetry)
  - mean and standard deviation of every joint's x and y
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from preprocess import COL, FEATURE_NAMES, FPS


def joint(win, name):
    """(frames, 2) array of one joint's x, y from a (frames, 12) window."""
    cx, cy = COL[name]
    return win[:, [cx, cy]]


def knee_angle(hip, knee, ankle):
    """Angle at the knee (degrees) in every frame. 180 = straight leg."""
    a, b = hip - knee, ankle - knee
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def steps_per_second(ankle_y):
    """Count up-down cycles of the ankle. Each peak is roughly one step of that leg."""
    signal = ankle_y - ankle_y.mean()
    peaks, _ = find_peaks(signal, distance=8, prominence=0.02)
    return len(peaks) / (len(ankle_y) / FPS)


def window_features(win):
    f = {}
    for side in ("L", "R"):
        hip, knee, ank = joint(win, f"{side}HIP"), joint(win, f"{side}KNE"), joint(win, f"{side}ANK")
        ang = knee_angle(hip, knee, ank)
        f[f"{side}_knee_angle_range"] = ang.max() - ang.min()
        f[f"{side}_knee_angle_mean"] = ang.mean()
        f[f"{side}_knee_angle_min"] = ang.min()
        f[f"{side}_ankle_height_range"] = ank[:, 1].max() - ank[:, 1].min()
        f[f"{side}_steps_per_sec"] = steps_per_second(ank[:, 1])

    for name in ("knee_angle_range", "knee_angle_mean", "knee_angle_min", "ankle_height_range"):
        f[f"diff_{name}"] = abs(f[f"L_{name}"] - f[f"R_{name}"])

    for i, col in enumerate(FEATURE_NAMES):
        f[f"{col}_mean"] = win[:, i].mean()
        f[f"{col}_std"] = win[:, i].std()
    return f


def make_features(X):
    """X: (windows, frames, 12) -> DataFrame with one row per window."""
    df = pd.DataFrame([window_features(w) for w in X])
    return df.fillna(0.0)
