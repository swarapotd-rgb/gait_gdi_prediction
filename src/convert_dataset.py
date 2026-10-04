"""
Step 0: convert the downloaded dataset (video-gait-v1.zip) into the format our pipeline uses.

The zip contains raw OpenPose output: one small JSON file per video frame (millions of files),
plus label tables in annotations/. Unzipping millions of files on Windows is very slow, so this
script reads everything DIRECTLY from the zip - no unzipping needed.

It creates:
  data/raw/video_csvs/<videoid>.csv   one file per video: rows = frames (25 fps),
                                      75 columns = 25 OpenPose joints x (x, y, confidence)
  data/raw/alldata_processed.csv      labels: videoid, Patient_ID, examid, side, GDI

Rules copied from the original research code (mobile-gaitlab, process_annotations.ipynb and
process_frames.ipynb):
  - GDI comes from annotations/gdi.csv, linked to videos through annotations/video_list.csv
  - only videos with a GDI for BOTH legs (left and right) are kept
  - the walking patient is the person in the LEFT half of the 640-pixel-wide frame (x < 320)
  - at most 1500 frames per video

Run (takes roughly 10-30 minutes, mostly reading the zip):
  python src/convert_dataset.py --zip "C:\\Users\\swara\\Downloads\\video-gait-v1.zip"
  python src/convert_dataset.py --zip <path> --limit 50     # quick test on 50 videos first
"""
import argparse
import json
import os
import re
import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

MAX_FRAMES = 1500
HALF_WIDTH = 320          # the patient is in the left half of the frame
FRAME_RE = re.compile(r"openpose/([^/]+)-processed/[^/]*_(\d+)_keypoints\.json$")


def to_int_id(value):
    """Turn '06556301', '06556301.mp4', '06556301-processed' or 6556301.0 into 6556301."""
    s = str(value).strip()
    if re.fullmatch(r"\d+\.0", s):          # number read as float, e.g. 6556301.0
        s = s[:-2]
    s = re.split(r"[-.]", s)[0]             # drop '-processed' or a file extension
    digits = re.sub(r"\D", "", s)
    return int(digits) if digits else None


def find_member(zf_names, name):
    """Find e.g. 'annotations/gdi.csv' even if the zip has an extra top-level folder."""
    for n in zf_names:
        if n == name or n.endswith("/" + name):
            return n
    raise SystemExit(f"Could not find {name} inside the zip.")


def build_labels(zf, names):
    """One row per (video, side) with the GDI, keeping only videos with both sides."""
    gdi = pd.read_csv(zf.open(find_member(names, "annotations/gdi.csv")))
    videos = pd.read_csv(zf.open(find_member(names, "annotations/video_list.csv")), dtype=str)
    print(f"gdi.csv columns: {list(gdi.columns)}")
    print(f"video_list.csv columns: {list(videos.columns)}")

    exam_to_video = {to_int_id(e): to_int_id(v) for e, v in zip(videos["Exam_ID"], videos["Video_File"])}
    gdi["examid"] = gdi["examid"].apply(to_int_id)
    gdi["videoid"] = gdi["examid"].map(exam_to_video)
    gdi = gdi.dropna(subset=["videoid", "GDI"])
    gdi["videoid"] = gdi["videoid"].astype(int)
    gdi["n_sides"] = gdi.groupby("videoid")["side"].transform("nunique")
    gdi = gdi[gdi["n_sides"] == 2]
    return gdi[["videoid", "Patient_ID", "examid", "side", "GDI"]].drop_duplicates(["videoid", "side"])


def pick_person(people):
    """
    Returns (left_half_person, most_confident_person) keypoint lists for one frame.
    left_half_person follows the original research code; the other is a fallback.
    """
    left, best, best_conf = None, None, -1.0
    for person in people:
        kp = person.get("pose_keypoints_2d") or []
        if len(kp) != 75:
            continue
        xs = kp[0::3]
        if max(xs) < HALF_WIDTH:
            left = kp
        conf = sum(kp[2::3])
        if conf > best_conf:
            best, best_conf = kp, conf
    return left, best


def convert_video(zf, frame_members):
    """frame_members: list of (frame_number, member_name). Returns a (frames, 75) array."""
    frame_members = sorted(frame_members)[:MAX_FRAMES]
    n = frame_members[-1][0] + 1
    left_arr = np.full((n, 75), np.nan)
    best_arr = np.full((n, 75), np.nan)
    for frame, member in frame_members:
        data = json.loads(zf.read(member))
        left, best = pick_person(data.get("people", []))
        if left is not None:
            left_arr[frame] = left
        if best is not None:
            best_arr[frame] = best
    # Use the original left-half rule; fall back only if it finds the patient in few frames
    left_frames = np.any(~np.isnan(left_arr), axis=1).sum()
    best_frames = np.any(~np.isnan(best_arr), axis=1).sum()
    arr = left_arr if left_frames >= 0.5 * best_frames else best_arr
    seen = np.where(np.any(~np.isnan(arr), axis=1))[0]
    return arr[: seen[-1] + 1] if len(seen) else arr[:0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="path to video-gait-v1.zip")
    ap.add_argument("--out_dir", default="data/raw")
    ap.add_argument("--limit", type=int, help="only convert this many videos (for a quick test)")
    args = ap.parse_args()
    video_dir = os.path.join(args.out_dir, "video_csvs")
    os.makedirs(video_dir, exist_ok=True)

    t0 = time.time()
    print("Opening zip and reading its file list (can take 1-3 minutes)...")
    zf = zipfile.ZipFile(args.zip)
    names = zf.namelist()
    print(f"Files in zip: {len(names):,}  ({time.time() - t0:.0f} s)")

    labels = build_labels(zf, names)
    wanted = set(labels["videoid"])
    print(f"Videos with GDI for both legs: {len(wanted)}  |  patients: {labels.Patient_ID.nunique()}")

    frames_by_video = defaultdict(list)
    for name in names:
        m = FRAME_RE.search(name)
        if m:
            vid = to_int_id(m.group(1))
            if vid in wanted:
                frames_by_video[vid].append((int(m.group(2)), name))
    del names
    todo = sorted(frames_by_video)
    if args.limit:
        todo = todo[: args.limit]
    print(f"Labelled videos found in openpose/: {len(frames_by_video)}  ->  converting {len(todo)}")

    done = 0
    for i, vid in enumerate(todo, 1):
        out = os.path.join(video_dir, f"{vid}.csv")
        if not os.path.exists(out):        # lets you stop and restart without redoing work
            arr = convert_video(zf, frames_by_video[vid])
            np.savetxt(out, arr, delimiter=",", fmt="%.3f")
        done += 1
        if i % 50 == 0 or i == len(todo):
            elapsed = time.time() - t0
            print(f"  {i}/{len(todo)} videos  ({elapsed / 60:.1f} min elapsed)")

    labels = labels[labels["videoid"].isin(todo)]
    labels.to_csv(os.path.join(args.out_dir, "alldata_processed.csv"), index=False)
    print(f"\nDone: {done} video CSVs in {video_dir}/")
    print(f"Labels for {labels.videoid.nunique()} videos saved to {args.out_dir}/alldata_processed.csv")


if __name__ == "__main__":
    main()
