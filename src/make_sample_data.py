"""
Makes FAKE stand-in data in exactly the same file format as the real mobile-gaitlab dataset.

Use it only to test that the pipeline runs before the real data is downloaded.
Scores on this data mean nothing - never report them.

Run:  python src/make_sample_data.py --out data/sample
"""
import argparse
import os

import numpy as np
import pandas as pd

from preprocess import FPS, OPENPOSE_IDS

rng = np.random.default_rng(0)


def fake_walk(n_frames, gdi):
    """Side-view stick figure walking across the frame. Lower GDI = stiffer, less symmetric gait."""
    out = np.full((1500, 75), np.nan)               # real files are padded with NaN rows
    severity = np.clip((100 - gdi) / 50, 0, 1)      # 0 = normal, 1 = very abnormal
    t = np.arange(n_frames) / FPS
    freq = rng.uniform(0.8, 1.0) * (1 - 0.3 * severity)
    scale = rng.uniform(140, 220)                   # body size / camera distance in pixels
    hip_x = 50 + t * rng.uniform(60, 90)
    hip_y = 200 + 4 * np.sin(4 * np.pi * freq * t)
    for side, phase, weak in (("L", 0.0, 1.0), ("R", np.pi, 1 - 0.5 * severity)):
        swing = np.sin(2 * np.pi * freq * t + phase)
        bend = (1 - 0.6 * severity * weak) * 0.35 * np.clip(np.sin(2 * np.pi * freq * t + phase + 1), 0, None)
        crouch = 0.25 * severity
        knee_x = hip_x + scale * 0.5 * (0.3 * swing * weak + crouch)
        knee_y = hip_y + scale * 0.5 * np.cos(0.3 * swing)
        ankle_x = knee_x + scale * 0.5 * (0.3 * swing * weak - bend - crouch)
        ankle_y = knee_y + scale * 0.5 * np.cos(bend + crouch)
        for name, x, y in ((f"{side}HIP", hip_x, hip_y), (f"{side}KNE", knee_x, knee_y),
                           (f"{side}ANK", ankle_x, ankle_y)):
            k = OPENPOSE_IDS[name]
            out[:n_frames, 3 * k] = x + rng.normal(0, 1.5, n_frames)
            out[:n_frames, 3 * k + 1] = y + rng.normal(0, 1.5, n_frames)
            out[:n_frames, 3 * k + 2] = 0.9
    # simulate OpenPose losing joints in some frames
    lost = rng.random((n_frames, 75)) < 0.05
    out[:n_frames][lost] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--patients", type=int, default=150)
    args = ap.parse_args()
    vdir = os.path.join(args.out, "video_csvs")
    os.makedirs(vdir, exist_ok=True)

    rows, vid = [], 1000
    for p in range(args.patients):
        base_gdi = rng.normal(78, 12)
        for _ in range(rng.integers(1, 4)):        # 1-3 videos per patient
            vid += 1
            gdi = float(np.clip(base_gdi + rng.normal(0, 3), 40, 110))
            np.savetxt(os.path.join(vdir, f"{vid}.csv"),
                       fake_walk(int(rng.integers(150, 500)), gdi), delimiter=",", fmt="%.3f")
            for side in ("L", "R"):
                rows.append({"videoid": vid, "Patient_ID": f"P{p:04d}", "side": side,
                             "GDI": round(gdi + rng.normal(0, 2), 2)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "alldata_processed.csv"), index=False)
    print(f"Wrote {vid - 1000} fake videos for {args.patients} patients to {args.out}/")


if __name__ == "__main__":
    main()
