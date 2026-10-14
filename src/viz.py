"""
Charts for the Streamlit demo (app.py). All matplotlib, one consistent style:
left leg = blue, right leg = orange, everything else in greys.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from features import knee_angle
from preprocess import COL, FPS, JOINT_ORDER

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
SIDE = {"L": BLUE, "R": ORANGE}
SIDE_NAME = {"L": "Left", "R": "Right"}
JOINT_LABELS = ["L hip x", "L hip y", "L knee x", "L knee y", "L ankle x", "L ankle y",
                "R hip x", "R hip y", "R knee x", "R knee y", "R ankle x", "R ankle y"]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9cc3ef", BLUE, "#123f78"])
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f1ee", ORANGE])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _angle(seq, side):
    h, k, a = (seq[:, COL[f"{side}{j}"][0]:COL[f"{side}{j}"][1] + 1] for j in ("HIP", "KNE", "ANK"))
    return knee_angle(h, k, a)


# ---------------------------------------------------------------- pipeline stages
def _draw_pose(ax, frame12, alpha=1.0, lw=2.2):
    p = frame12.reshape(len(JOINT_ORDER), 2)
    J = {n: i for i, n in enumerate(JOINT_ORDER)}
    for side in ("L", "R"):
        idx = [J[f"{side}HIP"], J[f"{side}KNE"], J[f"{side}ANK"]]
        ax.plot(p[idx, 0], p[idx, 1], "-o", color=SIDE[side], lw=lw, ms=4, alpha=alpha)
    ax.plot(p[[J["LHIP"], J["RHIP"]], 0], p[[J["LHIP"], J["RHIP"]], 1], color=MUTED, lw=lw, alpha=alpha)


def normalisation(filled, norm, n=4):
    """The same moments before (pixels) and after normalisation (hip-centred, leg-length units)."""
    idx = np.linspace(0, len(filled) - 1, n + 2).astype(int)[1:-1]
    fig = plt.figure(figsize=(9, 6), layout="constrained")
    subs = fig.subfigures(2, 1, hspace=0.06)
    titles = ["Before: raw pixels - position and size change as the person moves around the frame",
              "After: hips always at (0, 0) (+), body measured in leg lengths"]
    for row, (sub, data, unit) in enumerate(zip(subs, (filled, norm), ("pixels", "leg lengths"))):
        sub.suptitle(titles[row], x=0.01, ha="left", fontsize=10, weight="bold", color=INK)
        axes = sub.subplots(1, n)
        pts = data[idx].reshape(n, -1, 2)
        pad = 0.08 * (np.nanmax(pts) - np.nanmin(pts))
        xlo, xhi = np.nanmin(pts[..., 0]) - pad, np.nanmax(pts[..., 0]) + pad
        ylo, yhi = np.nanmin(pts[..., 1]) - pad, np.nanmax(pts[..., 1]) + pad
        span = max(xhi - xlo, yhi - ylo)
        xc, yc = (xlo + xhi) / 2, (ylo + yhi) / 2
        for k, (ax, i) in enumerate(zip(axes, idx)):
            _draw_pose(ax, data[i])
            ax.set_xlim(xc - span / 2, xc + span / 2); ax.set_ylim(yc + span / 2, yc - span / 2)
            ax.set_aspect("equal")
            _grid(ax, "both")
            ax.set_title(f"t = {i / FPS:.1f} s", fontsize=9, weight="normal", color=INK2)
            if row == 1:
                ax.scatter([0], [0], marker="+", s=90, color=INK, zorder=5)
            if k == 0:
                ax.set_ylabel(unit)
            else:
                ax.set_yticklabels([])
    return fig


def windows_timeline(windows, n_frames):
    """Which 4-second windows were kept and which were skipped."""
    fig, ax = plt.subplots(figsize=(9, 1.9))
    for i, w in enumerate(windows):
        s, e = w["start"] / FPS, w["end"] / FPS
        color = BLUE if w["kept"] else "#d9d8d2"
        ax.barh(0, e - s - 0.06, left=s + 0.03, height=0.6, color=color,
                hatch=None if w["kept"] else "///", edgecolor="white" if w["kept"] else MUTED, lw=0)
        ax.text((s + e) / 2, 0, f"W{i + 1}\n{'kept' if w['kept'] else 'skipped'}\n{w['missing']:.0%} missing",
                ha="center", va="center", fontsize=8, color="white" if w["kept"] else INK2)
    ax.set_xlim(0, n_frames / FPS)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    ax.set_title("4-second windows (100 frames each); skipped if more than 25% of values were missing",
                 loc="left")
    fig.tight_layout()
    return fig


def knee_angle_over_time(seq, windows=None, title="Knee angle while walking"):
    """Knee angle (180 = straight) for both legs - the clearest sign of healthy vs abnormal gait."""
    t = np.arange(len(seq)) / FPS
    fig, ax = plt.subplots(figsize=(9, 2.9))
    for side in ("L", "R"):
        ax.plot(t, _angle(seq, side), color=SIDE[side], lw=1.6, label=f"{SIDE_NAME[side]} knee")
    if windows:
        for w in windows:
            ax.axvline(w["start"] / FPS, color=GRID, lw=1)
    ax.set_ylabel("degrees (180 = straight)"); ax.set_xlabel("time (s)")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    _grid(ax)
    fig.tight_layout()
    return fig


def model_input_heatmap(scaled):
    """The 100 x 12 grid of numbers the network receives for one window."""
    fig, ax = plt.subplots(figsize=(9, 3.3))
    lim = float(np.percentile(np.abs(scaled), 99)) or 1.0
    im = ax.imshow(scaled.T, aspect="auto", cmap=DIVERGING, vmin=-lim, vmax=lim,
                   extent=[0, len(scaled) / FPS, len(JOINT_LABELS) - 0.5, -0.5])
    ax.set_yticks(range(len(JOINT_LABELS))); ax.set_yticklabels(JOINT_LABELS)
    ax.set_xlabel("time within the window (s)")
    ax.set_title("What the model receives: 12 numbers x 100 frames (after standardisation)", loc="left")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("below average  ←  0  →  above average", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def saliency_figure(window, sal):
    """Where in the movement the model looked: gradient size per joint and per moment."""
    fig = plt.figure(figsize=(9, 5.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[4, 1.2], height_ratios=[1.1, 2, 0.05], hspace=0.45, wspace=0.08)
    t = np.arange(len(window)) / FPS
    ax0 = fig.add_subplot(gs[0, 0])
    for side in ("L", "R"):
        ax0.plot(t, _angle(window, side), color=SIDE[side], lw=1.6, label=f"{SIDE_NAME[side]} knee angle")
    ax0.set_xlim(0, t[-1]); ax0.set_ylabel("degrees")
    ax0.set_title("The movement in this window", loc="left")
    ax0.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); _grid(ax0)

    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    vmax = float(np.percentile(sal, 99)) or 1.0
    ax1.imshow(sal.T, aspect="auto", cmap=SEQ_BLUE, vmin=0, vmax=vmax,
               extent=[0, len(sal) / FPS, len(JOINT_LABELS) - 0.5, -0.5])
    ax1.set_yticks(range(len(JOINT_LABELS))); ax1.set_yticklabels(JOINT_LABELS)
    ax1.set_xlabel("time within the window (s)")
    ax1.set_title("Which joints and moments changed the prediction most (darker = more)", loc="left")

    ax2 = fig.add_subplot(gs[1, 1])
    share = sal.sum(axis=0) / sal.sum()
    order = np.arange(len(JOINT_LABELS))
    ax2.barh(order, share, color=[BLUE if l.startswith("L") else ORANGE for l in JOINT_LABELS], height=0.7)
    ax2.set_ylim(len(JOINT_LABELS) - 0.5, -0.5)
    ax2.set_yticks([]); ax2.set_xlabel("share of influence")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _grid(ax2, "x")
    return fig


def activations_figure(window, act, kind):
    """What the first layer 'sees': each row is one learned movement detector."""
    t = np.arange(len(window)) / FPS
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
    for side in ("L", "R"):
        axes[0].plot(t, _angle(window, side), color=SIDE[side], lw=1.6, label=f"{SIDE_NAME[side]} knee angle")
    axes[0].set_ylabel("degrees"); axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2); _grid(axes[0])
    axes[0].set_title("The movement", loc="left")
    order = np.argsort(-act.std(axis=1))[:24]               # the 24 most active detectors
    shown = act[order]
    lo, hi = np.percentile(shown, [1, 99])
    axes[1].imshow(shown, aspect="auto", cmap=SEQ_BLUE, vmin=max(lo, 0) if kind == "cnn" else lo, vmax=hi,
                   extent=[0, len(window) / FPS, len(shown) - 0.5, -0.5])
    axes[1].set_yticks([0, len(shown) - 1]); axes[1].set_yticklabels(["#1", f"#{len(shown)}"])
    axes[1].set_ylabel("detectors (most active first)")
    axes[1].set_xlabel("time within the window (s)")
    name = "movement detectors (1st convolution layer)" if kind == "cnn" else "LSTM memory units"
    axes[1].set_title(f"{len(shown)} {name}: dark = the pattern was found at that moment", loc="left")
    fig.tight_layout()
    return fig


def window_predictions(preds, true_gdi=None, labels=None):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    x = np.arange(1, len(preds) + 1)
    lo = max(0, min(preds.min(), true_gdi if true_gdi is not None else 999) - 15)
    ax.bar(x, preds - lo, bottom=lo, color=BLUE, width=0.6)
    for xi, p in zip(x, preds):
        ax.text(xi, p - 1.2, f"{p:.1f}", ha="center", va="top", fontsize=8, color="white", weight="bold")
    ax.axhline(preds.mean(), color=INK, lw=1.5, ls="--")
    ax.text(len(preds) + 0.5, preds.mean(), f"average\n{preds.mean():.1f}", va="center", color=INK, fontsize=9)
    if true_gdi is not None:
        ax.axhline(true_gdi, color=ORANGE, lw=2)
        ax.text(len(preds) + 0.5, true_gdi, f"true\n{true_gdi:.1f}", va="center", color=INK2, fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels or [f"W{i}" for i in x])
    ax.set_xlim(0.4, len(preds) + 1.5)
    ax.set_ylim(lo, max(preds.max(), true_gdi if true_gdi is not None else 0) + 6)
    ax.set_ylabel("predicted GDI")
    ax.set_title("Prediction for each 4-second window, then averaged", loc="left")
    _grid(ax)
    fig.tight_layout()
    return fig


def gdi_scale(gdi, true_gdi=None):
    """Where the predicted GDI sits on the clinical scale."""
    bands = [(30, 70, "#ece6f6", "large deviation"), (70, 80, "#e3ecf8", "moderate"),
             (80, 90, "#e3f2ec", "mild"), (90, 120, "#eef5e3", "close to typical")]
    fig, ax = plt.subplots(figsize=(9, 1.9))
    for lo, hi, color, label in bands:
        ax.barh(0, hi - lo, left=lo, color=color, height=0.7)
        ax.text(lo + 0.8, 0, label, ha="left", va="center", fontsize=8, color=INK2)
    ax.axvline(100, ymin=0.3, ymax=0.7, color=MUTED, lw=1, ls=":")
    ax.plot([gdi], [0.55], marker="v", ms=13, color=BLUE, markeredgecolor="white", clip_on=False)
    ax.text(gdi, 0.8, f"predicted {gdi:.1f}", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")
    if true_gdi is not None:
        ax.plot([true_gdi], [-0.55], marker="^", ms=12, color=ORANGE, markeredgecolor="white", clip_on=False)
        ax.text(true_gdi, -0.8, f"true {true_gdi:.1f}", ha="center", va="top", fontsize=9, color=INK2)
    ax.set_xlim(30, 120); ax.set_ylim(-1.3, 1.3)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("GDI  (100 = typical walking)")
    fig.tight_layout()
    return fig


def test_scatter(per_video, highlight=None):
    """All test videos: true vs predicted, with the selected one highlighted."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(per_video["true"], per_video["pred"], s=14, color=BLUE, alpha=0.45, lw=0)
    lo, hi = 35, 115
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.text(hi - 1, hi - 4, "perfect", ha="right", color=MUTED, fontsize=8)
    if highlight is not None:
        r = per_video.loc[highlight]
        ax.scatter([r.true], [r.pred], s=110, color=ORANGE, edgecolor="white", lw=2, zorder=5)
        ax.annotate("this patient", (r.true, r.pred), (10, -14), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("true GDI"); ax.set_ylabel("predicted GDI")
    ax.set_title(f"All {len(per_video)} test videos", loc="left")
    _grid(ax, "both")
    fig.tight_layout()
    return fig


def results_bars(table):
    """Test RMSE per model (lower is better)."""
    t = table.sort_values("Test RMSE (video)", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    best = t["Test RMSE (video)"].idxmin()
    colors = [BLUE if i == best else "#9cc3ef" if m != "Mean guess" else "#d9d8d2"
              for i, m in zip(t.index, t["Model"])]
    ax.barh(t["Model"], t["Test RMSE (video)"], color=colors, height=0.6)
    for y, v in enumerate(t["Test RMSE (video)"]):
        ax.text(v + 0.15, y, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("test error, RMSE in GDI points (lower is better)")
    ax.set_title("Average prediction error on 293 unseen patients", loc="left")
    _grid(ax, "x")
    fig.tight_layout()
    return fig


# ======================================================================================
# Charts for the test-video walkthrough (page 3): OpenPose output -> model input
# ======================================================================================
def body25_reference(raw75, t):
    """One real frame of OpenPose output with all 25 points numbered and named."""
    from openpose_viz import BODY25, EDGES, LEFT_IDS, RIGHT_IDS, USED, points
    p = points(raw75, t)
    fig = plt.figure(figsize=(9, 4.6))
    ax = fig.add_axes([0.02, 0.04, 0.42, 0.9])
    for a, b in EDGES:
        if np.isnan(p[[a, b], 0]).any():
            continue
        col = BLUE if (a in LEFT_IDS and b in LEFT_IDS) or {a, b} <= {12, 13, 14} else \
            ORANGE if (a in RIGHT_IDS and b in RIGHT_IDS) or {a, b} <= {9, 10, 11} else "#b9b6ae"
        ax.plot(p[[a, b], 0], p[[a, b], 1], color=col, lw=3 if col != "#b9b6ae" else 2,
                solid_capstyle="round", zorder=1)
    for i in range(25):
        if np.isnan(p[i, 0]):
            continue
        used = i in USED
        col = BLUE if i in LEFT_IDS else ORANGE if i in RIGHT_IDS else "#6f6c66"
        ax.scatter(p[i, 0], p[i, 1], s=150 if used else 60, color=col, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(str(i), (p[i, 0], p[i, 1]), xytext=(7, 0), textcoords="offset points", fontsize=8,
                    va="center", color=INK if used else MUTED, weight="bold" if used else "normal")
    ok = ~np.isnan(p[:, 0])
    x0, x1 = np.nanmin(p[ok, 0]), np.nanmax(p[ok, 0])
    y0, y1 = np.nanmin(p[ok, 1]), np.nanmax(p[ok, 1])
    pad = 0.12 * max(x1 - x0, y1 - y0)
    cx = (x0 + x1) / 2
    half = max(x1 - x0, (y1 - y0) * 0.75) / 2 + pad
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(y1 + pad, y0 - pad)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Frame {t}: OpenPose found {int(ok.sum())} of 25 points", loc="left")

    lg = fig.add_axes([0.47, 0.04, 0.52, 0.9]); lg.axis("off")
    lg.set_xlim(0, 2); lg.set_ylim(13.5, -1.2)
    lg.text(0, -0.8, "BODY_25 points  (bold = the 6 our model uses)", fontsize=9, color=INK2, weight="bold")
    for i, name in enumerate(BODY25):
        col_x, row = (0, i) if i < 13 else (1, i - 13)
        used = i in USED
        color = BLUE if i in LEFT_IDS else ORANGE if i in RIGHT_IDS else INK2
        lg.text(col_x, row + 0.4, f"{i:>2}  {name}", fontsize=9, color=color if used else MUTED,
                weight="bold" if used else "normal", family="monospace")
    return fig


def openpose_timeline(raw75, first, last):
    """Confidence of all 25 points over the whole clip, with the empty start/end that gets trimmed."""
    from openpose_viz import BODY25, USED
    conf = raw75[:, 2::3].astype(float).copy()
    xs = raw75[:, 0::3]
    conf[np.isnan(xs) | (xs == 0)] = np.nan
    T = len(raw75)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cmap = SEQ_BLUE.copy()
    cmap.set_bad("#ffffff")                       # not found = white
    im = ax.imshow(conf.T, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                   extent=[0, T / FPS, 24.5, -0.5])
    for s, e in ((0, first), (last, T)):
        if e > s:
            ax.axvspan(s / FPS, e / FPS, color="#d9d8d2", alpha=0.55, lw=0)
    if first > 0:
        ax.text(first / FPS / 2, 12, "patient not\nin view yet", ha="center", va="center", fontsize=8,
                color=INK2, rotation=90)
    ax.set_yticks(range(25))
    ax.set_yticklabels([f"{n}" for n in BODY25], fontsize=6.5)
    for lab, i in zip(ax.get_yticklabels(), range(25)):
        if i in USED:
            lab.set_color(BLUE if USED[i][0] == "L" else ORANGE); lab.set_fontweight("bold"); lab.set_fontsize(7.5)
    ax.set_xlabel("time in the clip (s)")
    ax.set_title("What OpenPose wrote for every frame: how sure it was about each body point "
                 "(white = not found)", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("confidence", fontsize=8); cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def leg_cleaning_strip(raw12_full, first, last):
    """The 6 leg joints over time: trimmed parts, frames with a missing joint, frames kept."""
    names = ["L hip", "L knee", "L ankle", "R hip", "R knee", "R ankle"]
    T = len(raw12_full)
    miss = (np.isnan(raw12_full) | (raw12_full == 0)).reshape(T, 6, 2).any(axis=2)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for j in range(6):
        col = BLUE if j < 3 else ORANGE
        seen = ~miss[:, j]
        t = np.arange(T) / FPS
        ax.scatter(t[seen], np.full(seen.sum(), j), marker="|", s=90, color=col, lw=1.2)
        inside = ~seen & (np.arange(T) >= first) & (np.arange(T) < last)
        ax.scatter(t[inside], np.full(inside.sum(), j), marker="|", s=140, color="#d62828", lw=2.2)
    for s, e in ((0, first), (last, T)):
        if e > s:
            ax.axvspan(s / FPS, e / FPS, color="#d9d8d2", alpha=0.6, lw=0)
            ax.text((s + e) / 2 / FPS, 2.5, "trimmed", ha="center", va="center", fontsize=8, color=INK2,
                    rotation=90 if (e - s) < 4 * FPS else 0)
    ax.set_yticks(range(6)); ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, T / FPS)
    ax.set_xlabel("time in the clip (s)")
    n_gap = int(miss[first:last].sum())
    ax.set_title(f"Leg joints only: coloured = found, red = missing inside the walk ({n_gap} joint-frames), "
                 "grey = trimmed", loc="left")
    fig.tight_layout()
    return fig


def find_gap(missing, filled, span=18):
    """
    Pick a clear example gap to show: 1-3 missing frames in a stretch of smooth movement
    (no sudden jumps), preferring y values. Returns (column, first missing frame) or (None, None).
    """
    T, best = len(missing), None
    for c in range(missing.shape[1]):
        for g in np.where(missing[span:T - span, c])[0] + span:
            if missing[g - 1, c]:                      # only the first frame of each gap
                continue
            run = int(np.argmin(missing[g:, c]))       # how many frames are missing in a row
            if not 1 <= run <= 3 or g + run >= T - span or missing[g - span:g + span, c].mean() > 0.2:
                continue
            seg = filled[g - span:g + span, c]
            size = seg.max() - seg.min()
            if size > 20:
                score = np.abs(np.diff(seg)).max() / size - (0.1 if c % 2 else 0)
                if best is None or score < best[0]:
                    best = (score, c, int(g))
    return best[1:] if best else (None, None)


def gap_zoom(raw, filled, c, g, first=0, span=18):
    """Zoom in on gap (column c, frame g): the points found around it and the straight-line fill."""
    missing = np.isnan(raw)
    s, e = max(0, g - span), min(len(raw), g + span)
    t = (np.arange(s, e) + first) / FPS
    col = BLUE if c < 6 else ORANGE
    fig, ax = plt.subplots(figsize=(9, 2.9))
    m = missing[s:e, c]
    ax.plot(t, filled[s:e, c], color=col, lw=1, alpha=0.35, zorder=1)
    ax.scatter(t[~m], raw[s:e, c][~m], color=col, s=26, zorder=3, label="found by OpenPose")
    ax.scatter(t[m], filled[s:e, c][m], facecolor="white", edgecolor="#d62828", s=60, lw=2, zorder=4,
               label="missing - filled by a straight line")
    for k in np.where(m)[0]:
        ax.axvspan(t[k] - 0.5 / FPS, t[k] + 0.5 / FPS, color="#fde2e2", lw=0, zorder=0)
    ax.set_xlabel("time in the clip (s)"); ax.set_ylabel(f"{JOINT_LABELS[c]} (pixels)")
    ax.set_title(f"Zoom on a real gap: {JOINT_LABELS[c]}", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    _grid(ax)
    fig.tight_layout()
    return fig
