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
from preprocess import COL, FPS, JOINT_ORDER, WINDOW

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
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


def _col(name, axis):
    return COL[name][0] if axis == "x" else COL[name][1]


def _angle(seq, side):
    h, k, a = (seq[:, COL[f"{side}{j}"][0]:COL[f"{side}{j}"][1] + 1] for j in ("HIP", "KNE", "ANK"))
    return knee_angle(h, k, a)


# ---------------------------------------------------------------- live video stages
def raw_keypoints(raw, missing):
    """Knee and ankle height (pixels) over time, with frames where a joint was lost shaded."""
    t = np.arange(len(raw)) / FPS
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
    for ax, joint, title in zip(axes, ("KNE", "ANK"), ("Knee height", "Ankle height")):
        for side in ("L", "R"):
            ax.plot(t, raw[:, _col(f"{side}{joint}", "y")], color=SIDE[side], lw=1.6,
                    label=f"{SIDE_NAME[side]} leg")
        lost = missing[:, [_col(f"L{joint}", "y"), _col(f"R{joint}", "y")]].any(axis=1)
        for i in np.where(lost)[0]:
            ax.axvspan(i / FPS, (i + 1) / FPS, color="#f3d7cb", lw=0)
        ax.invert_yaxis()
        ax.set_ylabel("pixels (↑ = higher)")
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[-1].set_xlabel("time (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.text(0.99, 0.01, "shaded = joint not detected in that frame", ha="right", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    return fig


def gap_filling(raw, filled, joint="LKNE", seconds=6):
    """One joint before and after filling the gaps."""
    n = min(len(raw), int(seconds * FPS))
    t = np.arange(n) / FPS
    c = _col(joint, "y")
    gaps = np.isnan(raw[:n, c])
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(t, filled[:n, c], color=MUTED, lw=1.2, label="after filling (line)")
    ax.scatter(t[~gaps], raw[:n, c][~gaps], s=12, color=BLUE, zorder=3, label="detected by MediaPipe")
    ax.scatter(t[gaps], filled[:n, c][gaps], s=26, color=ORANGE, zorder=4, edgecolor="white",
               linewidth=0.8, label=f"filled in ({gaps.sum()} points)")
    ax.invert_yaxis()
    ax.set_title(f"Gap filling: {SIDE_NAME[joint[0]].lower()} knee height, first {seconds} s", loc="left")
    ax.set_xlabel("time (s)"); ax.set_ylabel("pixels")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)
    _grid(ax)
    fig.tight_layout()
    return fig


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


def window_predictions(preds, true_gdi=None):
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
    ax.set_xticks(x); ax.set_xticklabels([f"W{i}" for i in x])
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


def cnn_filters(model, n=8):
    """The CNN's first-layer filters: each is a small 12-joint x 7-frame movement pattern it learned."""
    w = model.conv[0][0].weight.detach().numpy()          # (32 filters, 12 inputs, 7 frames)
    order = np.argsort(-np.abs(w).sum(axis=(1, 2)))[:n]
    lim = float(np.abs(w[order]).max())
    fig, axes = plt.subplots(1, n, figsize=(9, 3.1), sharey=True)
    for k, (ax, f) in enumerate(zip(axes, order)):
        ax.imshow(w[f], aspect="auto", cmap=DIVERGING, vmin=-lim, vmax=lim,
                  extent=[-3.5 / FPS * 1000, 3.5 / FPS * 1000, len(JOINT_LABELS) - 0.5, -0.5])
        ax.set_title(f"#{k + 1}", fontsize=9)
        ax.set_xticks([])
        if k == 0:
            ax.set_yticks(range(len(JOINT_LABELS))); ax.set_yticklabels(JOINT_LABELS, fontsize=7)
    fig.suptitle("8 strongest learned filters: each spans 7 frames (0.28 s) across all 12 joint coordinates",
                 x=0.01, ha="left", fontsize=10, color=INK, weight="bold")
    fig.text(0.01, 0.01, "orange = the filter responds when this coordinate is above average, "
             "blue = below average", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig
