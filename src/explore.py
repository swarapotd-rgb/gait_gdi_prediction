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

from preprocess import FPS, load_labels, missing_fraction, select_joints, trim_empty_frames, OPENPOSE_IDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default="data/raw/video_csvs")
    ap.add_argument("--labels", default="data/raw/alldata_processed.csv")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    labels = load_labels(args.labels)
    lengths, missing = [], []
    for vid in labels.videoid:
        path = os.path.join(args.video_dir, f"{vid}.csv")
        if os.path.exists(path):
            seq = trim_empty_frames(select_joints(np.loadtxt(path, delimiter=",", ndmin=2)))
            lengths.append(len(seq))
            missing.append(missing_fraction(seq))
    lengths, missing = np.array(lengths), np.array(missing)

    summary = [
        f"Videos with a GDI label: {len(labels)}",
        f"Video files found: {len(lengths)}",
        f"Different patients: {labels.patient_id.nunique()}",
        f"Frames per video: min {lengths.min()}, max {lengths.max()}, mean {lengths.mean():.0f} "
        f"(= {lengths.mean() / FPS:.1f} s at {FPS} fps)",
        f"GDI: min {labels.GDI.min():.1f}, max {labels.GDI.max():.1f}, "
        f"mean {labels.GDI.mean():.1f}, std {labels.GDI.std():.1f}",
        f"Missing leg-joint values per video: mean {missing.mean() * 100:.1f}%, "
        f"videos over 30% missing: {(missing > 0.30).sum()}",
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

    # Knee height over time: highest-GDI vs lowest-GDI video
    available = labels[labels.videoid.apply(lambda v: os.path.exists(os.path.join(args.video_dir, f"{v}.csv")))]
    picks = [("Near-normal", available.loc[available.GDI.idxmax()]),
             ("Abnormal", available.loc[available.GDI.idxmin()])]
    k = OPENPOSE_IDS["LKNE"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=False)
    for ax, (title, row) in zip(axes, picks):
        raw = np.loadtxt(os.path.join(args.video_dir, f"{row.videoid}.csv"), delimiter=",", ndmin=2)
        knee_y = pd.Series(raw[:, 3 * k + 1]).replace(0, np.nan).interpolate(limit_direction="both")[:200]
        ax.plot(np.arange(len(knee_y)) / FPS, knee_y)
        ax.invert_yaxis()   # image y grows downwards
        ax.set_title(f"{title} walker (GDI {row.GDI:.0f})")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Left knee height (pixels)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "knee_normal_vs_abnormal.png"), dpi=150)
    plt.close()
    print(f"Plots saved in {args.results_dir}/")


if __name__ == "__main__":
    main()
