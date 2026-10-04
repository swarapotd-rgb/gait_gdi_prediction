"""
Step 0: explore the raw dataset. Prints the key facts and saves plots for the slides/write-up.

Run:  python src/explore.py --video_dir data/raw/video_csvs --labels data/raw/alldata_processed.csv
Outputs: results/data_summary.txt, results/gdi_histogram.png, results/knee_normal_vs_abnormal.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import knee_angle
from preprocess import (COL, FPS, MAX_MISSING, WINDOW, fill_missing, load_labels, load_video,
                        missing_fraction, select_joints, trim_empty_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default="data/raw/video_csvs")
    ap.add_argument("--labels", default="data/raw/alldata_processed.csv")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    labels = load_labels(args.labels)
    lengths, missing, usable, found, empty = [], [], [], 0, 0
    for vid in labels.videoid:
        path = os.path.join(args.video_dir, f"{vid}.csv")
        if not os.path.exists(path):
            continue
        found += 1
        seq = trim_empty_frames(select_joints(load_video(path)))
        if len(seq) == 0:           # OpenPose never found the patient in this video
            empty += 1
            continue
        lengths.append(len(seq))
        missing.append(missing_fraction(seq))
        if len(seq) >= WINDOW and missing[-1] <= MAX_MISSING:
            usable.append(vid)
    lengths, missing = np.array(lengths), np.array(missing)

    summary = [
        f"Videos with a GDI label: {len(labels)}",
        f"Video files found: {found}  (empty - patient never detected: {empty})",
        f"Different patients: {labels.patient_id.nunique()}",
        f"Frames per video: min {lengths.min()}, max {lengths.max()}, mean {lengths.mean():.0f} "
        f"(= {lengths.mean() / FPS:.1f} s at {FPS} fps)",
        f"GDI: min {labels.GDI.min():.1f}, max {labels.GDI.max():.1f}, "
        f"mean {labels.GDI.mean():.1f}, std {labels.GDI.std():.1f}",
        f"Missing leg-joint values per video: mean {missing.mean() * 100:.1f}%, "
        f"videos over 30% missing: {(missing > MAX_MISSING).sum()}",
        f"Usable videos (at least {WINDOW} frames, at most {MAX_MISSING:.0%} missing): {len(usable)}",
    ]
    text = "\n".join(summary)
    print(text)
    with open(os.path.join(args.results_dir, "data_summary.txt"), "w") as f:
        f.write(text + "\n")

    # GDI histogram
    plt.figure(figsize=(6, 4))
    plt.hist(labels.GDI, bins=30, color="#4C72B0", edgecolor="white")
    plt.axvline(100, color="k", ls="--", lw=1, label="typical walking (100)")
    plt.xlabel("GDI"); plt.ylabel("Number of videos")
    plt.title("Distribution of GDI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "gdi_histogram.png"), dpi=150)
    plt.close()

    # Highest-GDI vs lowest-GDI usable video
    available = labels[labels.videoid.isin(usable)]
    picks = [("Near-normal", available.loc[available.GDI.idxmax()]),
             ("Abnormal", available.loc[available.GDI.idxmin()])]
    # Knee angle over time: does not depend on body size or distance from the camera
    span = 8 * FPS   # show 8 seconds
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (title, row) in zip(axes, picks):
        seq = trim_empty_frames(select_joints(load_video(os.path.join(args.video_dir, f"{row.videoid}.csv"))))
        visible = pd.Series((~(np.isnan(seq) | (seq == 0))).all(axis=1).astype(float))
        # pick the 8-second stretch where the leg was visible in the most frames
        best = visible.rolling(span).sum().shift(-(span - 1))
        start = int(best.idxmax()) if best.notna().any() else 0
        part = fill_missing(seq)[start:start + span]
        angle = knee_angle(part[:, COL["LHIP"][0]:COL["LHIP"][1] + 1],
                           part[:, COL["LKNE"][0]:COL["LKNE"][1] + 1],
                           part[:, COL["LANK"][0]:COL["LANK"][1] + 1])
        ax.plot(np.arange(len(angle)) / FPS, angle)
        ax.set_title(f"{title} walker (GDI {row.GDI:.0f})")
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Left knee angle (degrees, 180 = straight)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "knee_normal_vs_abnormal.png"), dpi=150)
    plt.close()
    print(f"Plots saved in {args.results_dir}/")


if __name__ == "__main__":
    main()
