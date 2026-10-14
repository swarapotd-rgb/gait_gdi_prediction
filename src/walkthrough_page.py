"""
Page 2 of the Streamlit app: one test video, followed step by step from OpenPose's output
to the predicted GDI, with the true gait-lab GDI to compare.

The clinic videos themselves were never released (patient privacy). The dataset holds what
OpenPose produced for every frame, so the walkthrough starts there and redraws it.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st

import openpose_viz as ov
import viz
from models import activations, predict, saliency, scaled_input
from preprocess import (FPS, JOINT_ORDER, MAX_MISSING, WINDOW, centre, leg_length, load_video,
                        select_joints, video_stages)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw", "video_csvs")
LABELS = os.path.join(ROOT, "data", "raw", "alldata_processed.csv")

# Hand-picked test videos: clean recordings, covering the GDI range (checked with the 1D CNN)
PRESETS = [
    (40899601, "Near-typical walk", "GDI ≈ 93"),
    (16339801, "Moderate deviation", "GDI ≈ 75"),
    (14225902, "Large deviation", "GDI ≈ 56"),
    (40822401, "Messy recording", "many hidden joints"),
]

STEPS = ["Video → OpenPose", "25 body points", "Keep the legs", "Trim & find gaps", "Fill gaps",
         "Normalise", "4-second windows", "Inside the model", "Prediction"]


# --------------------------------------------------------------------------------- data
def describe(gdi):
    """GDI in words (100 = typical walking)."""
    if gdi >= 90:
        return "close to typical walking"
    if gdi >= 80:
        return "mild deviation from typical walking"
    if gdi >= 70:
        return "moderate deviation from typical walking"
    return "large deviation from typical walking"


@st.cache_data(show_spinner=False)
def load_clip(vid):
    """OpenPose output of one video and every cleaning step."""
    raw75 = load_video(os.path.join(RAW_DIR, f"{vid}.csv"))
    found = (~np.isnan(raw75[:, 0::3]) & (raw75[:, 0::3] != 0)).sum(axis=1)   # points found per frame
    return {"raw75": raw75, "legs": select_joints(raw75), "stages": video_stages(raw75), "found": found}


@st.cache_data(show_spinner=False)
def label_info(vid):
    """Patient number and the gait-lab GDI of each leg."""
    if not os.path.exists(LABELS):
        return None
    df = pd.read_csv(LABELS)
    rows = df[df["videoid"] == vid]
    if rows.empty:
        return None
    sides = {r.side: float(r.GDI) for r in rows.itertuples()}
    return {"patient": int(rows["Patient_ID"].iloc[0]), "left": sides.get("L"), "right": sides.get("R")}


@st.cache_data(show_spinner=False)
def gif_camera(vid, mode):
    c = load_clip(vid)
    start = max(0, c["stages"]["first"] - 12)            # begin just before the patient appears
    return ov.camera_gif(c["raw75"], start, None, step=2, mode=mode, scale=0.7, trail=8 if mode == "full" else 0)


@st.cache_data(show_spinner=False)
def gif_before_after(vid, window_i):
    clip = load_clip(vid)
    stages = clip["stages"]
    return ov.before_after_gif(clip["raw75"], stages["norm"], stages["first"], stages["kept"][window_i]["start"])


@st.cache_data(show_spinner=False)
def gif_window(vid, window_i):
    stages = load_clip(vid)["stages"]
    return ov.window_gif(stages["inputs"][window_i], window_name(stages, window_i))


def window_name(stages, i):
    """Kept window i keeps its number on the full timeline (W1, W4, ... when some are skipped)."""
    return f"W{stages['windows'].index(stages['kept'][i]) + 1}"


def best_frame(clip):
    """A frame in the middle part of the walk where OpenPose found the most points."""
    f, l = clip["stages"]["first"], clip["stages"]["last"]
    mid = slice(f + (l - f) // 4, l - (l - f) // 4)
    return int(np.argmax(clip["found"][mid]) + mid.start)


def gap_example(stages, c, g):
    """The value seen before gap (column c, frame g), the filled values, and the value seen after it."""
    end = g + int(np.argmin(stages["missing"][g:, c]))
    filled = [(k, stages["filled"][k, c]) for k in range(g, end)]
    return (g - 1, stages["raw"][g - 1, c]), filled, (end, stages["raw"][end, c])


# --------------------------------------------------------------------------------- bits of UI
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def step_header(n, title, what, why):
    html(f"""<div class="wt-step">
      <div class="wt-num">{n}</div>
      <div><div class="wt-title">{title}</div>
      <div class="wt-what">{what}</div>
      <div class="wt-why"><b>Why:</b> {why}</div></div></div>""")


def stat_cards(items):
    cells = "".join(f'<div class="wt-stat"><div class="wt-stat-v">{v}</div><div class="wt-stat-l">{l}</div></div>'
                    for v, l in items)
    html(f'<div class="wt-stats">{cells}</div>')


def flow(items, active=None):
    parts = []
    for i, (icon, title, sub) in enumerate(items):
        cls = "wt-flow-box active" if i == active else "wt-flow-box"
        parts.append(f'<div class="{cls}"><div class="wt-flow-icon">{icon}</div>'
                     f'<div class="wt-flow-t">{title}</div><div class="wt-flow-s">{sub}</div></div>')
    html('<div class="wt-flow">' + '<div class="wt-arrow">➜</div>'.join(parts) + "</div>")


def model_tabs(model, kind, window, show):
    """What the model receives, what its first layer detects, and what mattered for the prediction."""
    t1, t2, t3 = st.tabs(["What the model receives", "What the first layer detects",
                          "What mattered for the prediction"])
    with t1:
        st.markdown("Each 4-second window becomes a grid of **12 numbers x 100 frames**. "
                    "The model first standardises each row (subtracts the training average, divides by the "
                    "training spread), so small signals like hip movement count as much as big ones like ankle swing.")
        show(viz.model_input_heatmap(scaled_input(model, window)))
    with t2:
        if kind == "cnn":
            st.markdown("Each row is one **learned movement detector**: a filter that slides along time and "
                        "lights up (dark blue) when it sees its pattern, such as a knee bending or a foot "
                        "swinging forward. Notice they fire in a rhythm that follows the steps above.")
        else:
            st.markdown("Each row is one **LSTM memory unit**. Its value changes frame by frame as it "
                        "reads the walk in order, keeping track of the rhythm so far.")
        show(viz.activations_figure(window, activations(model, window), kind))
    with t3:
        st.markdown("This **saliency map** shows how much each joint coordinate at each moment changed the "
                    "predicted GDI (the size of the gradient). Darker = the model relied on it more. The bar "
                    "chart adds it up per coordinate.")
        show(viz.saliency_figure(window, saliency(model, window)))


def _go(delta):
    i = STEPS.index(st.session_state.get("wt_step") or STEPS[0])
    st.session_state["wt_step"] = STEPS[max(0, min(len(STEPS) - 1, i + delta))]


def _pick(vid):
    st.session_state["wt_vid"] = vid


# --------------------------------------------------------------------------------- page
def render(model, model_kind, y_mean, y_std, per_video, show):
    """per_video: true and predicted GDI of every test video (for the scatter plot in step 9)."""
    html("""<div class="wt-hero">
      <div class="wt-kicker">LIVE DEMO · ONE TEST PATIENT</div>
      <div class="wt-h1">From a clinic video to a GDI score</div>
      <div class="wt-sub">Follow one real walking video from the test set (a patient the model never saw)
      through every step: OpenPose turns the video into body points, we clean and reshape those points,
      and the model predicts a GDI that we can check against the gait lab's true score.</div></div>""")

    # ---- choose the video
    available = [v for v, *_ in PRESETS if os.path.exists(os.path.join(RAW_DIR, f"{v}.csv"))]
    if not available:
        st.error("The demo videos are not in `data/raw/video_csvs/`. Run `python src/convert_dataset.py` first.")
        return
    if st.session_state.get("wt_vid") not in available:
        st.session_state["wt_vid"] = available[0]

    cols = st.columns(len(PRESETS))
    for col, (vid, name, sub) in zip(cols, PRESETS):
        with col:
            chosen = st.session_state["wt_vid"] == vid
            st.button(f"{name} · {sub}", key=f"preset_{vid}", width="stretch",
                      type="primary" if chosen else "secondary", on_click=_pick, args=(vid,),
                      disabled=vid not in available)
    vid = st.session_state["wt_vid"]
    with st.spinner("Loading OpenPose output for this video..."):
        clip = load_clip(vid)
    lab = label_info(vid)
    raw75, stages = clip["raw75"], clip["stages"]
    first, last = stages["first"], stages["last"]
    preds = predict(model, stages["inputs"], y_mean, y_std)
    pred_gdi = float(preds.mean())
    true_gdi = float(per_video.loc[vid, "true"])

    # ---- step navigation
    if st.session_state.get("wt_step") not in STEPS:
        st.session_state["wt_step"] = STEPS[0]
    st.segmented_control("Step", STEPS, key="wt_step", format_func=lambda s: f"{STEPS.index(s) + 1}  {s}",
                         label_visibility="collapsed")
    step = STEPS.index(st.session_state["wt_step"])
    st.progress((step + 1) / len(STEPS))
    st.write("")

    # ================================================================== 1. video -> OpenPose
    if step == 0:
        step_header(1, "The clinic video goes through OpenPose",
                    "The patient walked down a hallway at Gillette Children's hospital while a normal camera "
                    "filmed them (640 × 480 pixels, 25 frames per second). OpenPose, a neural network, looked "
                    "at <b>every frame</b> and found the body parts.",
                    "a model cannot learn from raw pixels of only ~4,000 videos, but it can learn from "
                    "where the joints are and how they move.")
        flow([("🎥", "Video frame", "640 × 480 pixels"),
              ("🧠", "OpenPose", "neural network"),
              ("🔥", "Confidence maps", "where each body part is"),
              ("🦴", "25 body points", "joined into a skeleton"),
              ("🔢", "75 numbers", "x, y, confidence per point")], active=1)
        a, b = st.columns([1.35, 1])
        with a:
            with st.spinner("Drawing the walk frame by frame..."):
                st.image(gif_camera(vid, "full"), width="stretch",
                         caption=f"Video {vid}: OpenPose's output for the whole clip, replayed in real time "
                                 "in the original 640 × 480 camera frame.")
        with b:
            stat_cards([(f"{len(raw75)}", "frames in the clip"), (f"{len(raw75) / FPS:.1f} s", "clip length"),
                        (f"{len(raw75) * 75:,}", "numbers OpenPose wrote"),
                        (f"{(clip['found'] > 0).mean():.0%}", "frames with a person")])
            st.info("🔒 **Why no real video?** The clinic videos show children's faces, so the researchers "
                    "released only OpenPose's output. What you see is exactly what OpenPose extracted from "
                    "the real video, frame by frame.")
            st.caption("Blue = left leg · orange = right leg · grey = upper body. Dots trailing the feet show "
                       "where the ankles were in the last few frames.")
        st.markdown("#### How OpenPose finds the points")
        st.image(ov.how_openpose_works(raw75, best_frame(clip)), width="stretch")
        c1, c2, c3 = st.columns(3)
        c1.markdown("**① Confidence maps.** For each body part, the network outputs a map that is bright where "
                    "it thinks that part is (e.g. one map for the left knee).")
        c2.markdown("**② Part connections.** A second set of maps says which direction each limb points, so "
                    "the right knee is joined to the right hip (and not to someone else's).")
        c3.markdown("**③ Skeleton.** The brightest spot of each map becomes a point: **x, y** and a "
                    "**confidence** between 0 and 1 (how sure it is).")
        st.caption("These three panels are an illustration rebuilt from the real output of one frame.")

    # ================================================================== 2. 25 points
    elif step == 1:
        step_header(2, "One frame = 25 body points = 75 numbers",
                    "For every frame OpenPose saves one small file with 25 points × (x, y, confidence). "
                    "Drag the slider to move through the video and see the exact numbers.",
                    "this table, repeated for every frame, is the raw data our whole project starts from.")
        t = st.slider("Frame", 0, len(raw75) - 1, value=best_frame(clip), key=f"frame_{vid}",
                      help="25 frames = 1 second")
        a, b = st.columns([1.15, 1])
        with a:
            st.image(ov.draw_frame(raw75, t, scale=1.0, half_line=True)[:, :, ::-1], width="stretch")
            st.caption("The dashed line splits the frame in half. The patient is the person in the left half; "
                       "anyone else in the room is ignored.")
        with b:
            df = pd.DataFrame(ov.frame_table(raw75, t))
            st.dataframe(df, hide_index=True, height=520, width="stretch",
                         column_config={"confidence": st.column_config.ProgressColumn(
                             "confidence", min_value=0.0, max_value=1.0, format="%.2f")})
        with st.expander("Map of all 25 OpenPose points"):
            show(viz.body25_reference(raw75, best_frame(clip)))

    # ================================================================== 3. legs
    elif step == 2:
        step_header(3, "Keep only the 6 leg joints: 75 numbers → 12",
                    "From the 25 points we keep the <b>left and right hip, knee and ankle</b>, and from each "
                    "only <b>x and y</b>. Face, arms and the confidence values are dropped.",
                    "GDI measures how the legs move. The arms and face add noise but no information about gait.")
        a, b = st.columns([1.35, 1])
        with a:
            with st.spinner("Drawing..."):
                st.image(gif_camera(vid, "legs"), width="stretch",
                         caption="Bright = the 6 joints we keep. Faded = everything we drop.")
        with b:
            html('<div class="wt-chips">' + "".join(
                f'<span class="wt-chip {"l" if j[0] == "L" else "r"}">{j}_{c}</span>'
                for j in JOINT_ORDER for c in ("x", "y")) + "</div>")
            stat_cards([("75", "numbers per frame before"), ("12", "numbers per frame after")])
            st.markdown("**First frames of the walk (pixels):**")
            names = [f"{j}_{c}" for j in JOINT_ORDER for c in ("x", "y")]
            st.dataframe(pd.DataFrame(clip["legs"][first:first + 8].round(1), columns=names,
                                      index=[f"frame {first + i}" for i in range(8)]), width="stretch")

    # ================================================================== 4. trim & gaps
    elif step == 3:
        miss_frac = float(stages["missing"].mean())
        step_header(4, "Trim the empty parts and find the gaps",
                    "Before the patient walks in (and after they leave) OpenPose finds nobody: those frames "
                    "are cut. Inside the walk, a joint is sometimes hidden for a frame, for example one leg "
                    "behind the other.",
                    "empty frames carry no information, and a video with too many hidden joints "
                    f"(more than {MAX_MISSING:.0%}) would mostly be guesses, so it is dropped.")
        show(viz.openpose_timeline(raw75, first, last))
        show(viz.leg_cleaning_strip(clip["legs"], first, last))
        stat_cards([(f"{first / FPS:.1f} s", "cut at the start"), (f"{(len(raw75) - last) / FPS:.1f} s", "cut at the end"),
                    (f"{(last - first) / FPS:.1f} s", "of walking kept"),
                    (f"{miss_frac:.1%}", "leg values missing"),
                    ("✅ kept" if miss_frac <= MAX_MISSING else "❌ dropped", f"video (limit {MAX_MISSING:.0%})")])

    # ================================================================== 5. fill gaps
    elif step == 4:
        step_header(5, "Fill the gaps with straight lines",
                    "Each missing value is filled by drawing a straight line between the frame before and the "
                    "frame after the gap (<b>linear interpolation</b>).",
                    "the models need a number in every cell; a short gap in a smooth movement is well "
                    "approximated by a straight line.")
        c, g = viz.find_gap(stages["missing"], stages["filled"])
        if c is None:
            st.success("This video has no short gaps inside the walk to show.")
        else:
            show(viz.gap_zoom(stages["raw"], stages["filled"], c, g, first))
            (sb, vb), filled, (sa, va) = gap_example(stages, c, g)
            shown = filled if len(filled) <= 4 else filled[:2] + [None] + filled[-1:]
            fills = "".join('<div class="wt-calc-row">…</div>' if fv is None else
                            f'<div class="wt-calc-row">frame {first + fv[0]}: <b>{fv[1]:.1f}</b> px (filled)</div>'
                            for fv in shown)
            html(f"""<div class="wt-calc"><div class="wt-calc-h">A real example from this video: {viz.JOINT_LABELS[c]}</div>
              <div class="wt-calc-row">frame {first + sb}: <b>{vb:.1f}</b> px (seen)</div>{fills}
              <div class="wt-calc-row">frame {first + sa}: <b>{va:.1f}</b> px (seen)</div>
              <div class="wt-calc-note">The filled values lie on the straight line from {vb:.1f} to {va:.1f}.</div></div>""")
        stat_cards([(f"{int(stages['missing'].sum()):,}", "values filled"),
                    (f"{stages['missing'].size:,}", "values in the walk"),
                    (f"{stages['missing'].mean():.1%}", "share that was filled")])

    # ================================================================== 6. normalise
    elif step == 5:
        filled, norm = stages["filled"], stages["norm"]
        centred = centre(filled)
        leg = leg_length(centred)
        step_header(6, "Normalise: remove body size and camera position",
                    "① <b>Centre</b>: in every frame, subtract the point midway between the hips, so the hips "
                    "are always at (0, 0). ② <b>Scale</b>: divide everything by the patient's average leg "
                    "length (hip to ankle).",
                    "a small child far from the camera and a tall adult close to it should give the same "
                    "numbers if they walk the same way. Only <b>how</b> they move should matter.")
        a, b = st.columns([1.5, 1])
        with a:
            with st.spinner("Drawing..."):
                st.image(gif_before_after(vid, 0), width="stretch",
                         caption="The same 4 seconds. Left: camera pixels. Right: after normalising.")
        with b:
            ank, hip = filled[0, 4:6], (filled[0, 0:2] + filled[0, 6:8]) / 2      # left ankle, hip midpoint
            html(f"""<div class="wt-calc"><div class="wt-calc-h">Worked example: frame {first}, left ankle</div>
              <div class="wt-calc-row">position in pixels: ({ank[0]:.1f}, {ank[1]:.1f})</div>
              <div class="wt-calc-row">hip midpoint: ({hip[0]:.1f}, {hip[1]:.1f})</div>
              <div class="wt-calc-row">① centred: ({centred[0, 4]:.1f}, {centred[0, 5]:.1f})</div>
              <div class="wt-calc-row">leg length of this patient: <b>{leg:.1f} px</b></div>
              <div class="wt-calc-row">② scaled: <b>({norm[0, 4]:.3f}, {norm[0, 5]:.3f})</b> leg lengths</div>
              <div class="wt-calc-note">The ankle sits about one leg length below the hips, which is exactly
              what we expect.</div></div>""")
        with st.expander("More frames, before and after"):
            show(viz.normalisation(filled, norm))

    # ================================================================== 7. windows
    elif step == 6:
        step_header(7, "Cut the walk into 4-second windows",
                    f"The walk is cut into pieces of {WINDOW} frames (4 seconds, about 3–4 strides). Each piece "
                    "becomes one input for the model: a grid of 100 frames × 12 numbers.",
                    "the model needs inputs of the same size, and several windows per video give more "
                    "examples and a more stable final answer. Windows with more than 25% hidden values "
                    "are skipped.")
        show(viz.windows_timeline(stages["windows"], len(stages["norm"])))
        kept = stages["kept"]
        st.markdown(f"**The {len(kept)} window(s) the model will see**, as the normalised movement:")
        cols = st.columns(max(len(kept), 5))
        for i, w in enumerate(kept):
            with cols[i]:
                st.image(gif_window(vid, i), width="stretch",
                         caption=f"{(first + w['start']) / FPS:.0f}–{(first + w['end']) / FPS:.0f} s in the clip")
        show(viz.knee_angle_over_time(stages["filled"], stages["windows"]))

    # ================================================================== 8. model
    elif step == 7:
        step_header(8, "The model reads each window",
                    "Each window (100 frames × 12 numbers) goes into the trained "
                    f"{'1D CNN' if model_kind == 'cnn' else 'LSTM'}. It standardises the inputs, looks for "
                    "movement patterns over time, and outputs one number: the GDI for that window.",
                    "the model learned these patterns from 12,546 training windows of other patients.")
        names = [f"Window {window_name(stages, i)}" for i in range(len(stages["kept"]))]
        pick = st.selectbox("Window to look inside", names, key=f"wt_win_{vid}")
        wi = names.index(pick)
        st.metric(f"Prediction for {pick.lower()}", f"{preds[wi]:.1f}")
        model_tabs(model, model_kind, stages["inputs"][wi], show)

    # ================================================================== 9. prediction
    else:
        err = pred_gdi - true_gdi
        step_header(9, "The prediction, checked against the gait lab",
                    "The model's predictions for all windows are averaged into one GDI for the video. "
                    "This patient was in the <b>test set</b>, so the model never saw them during training.",
                    "averaging smooths out any single odd stretch of walking; comparing with the true "
                    "score shows how well the whole pipeline works on a new person.")
        html(f"""<div class="wt-result">
          <div class="wt-res-card"><div class="wt-res-l">True GDI (gait lab)</div>
            <div class="wt-res-v">{true_gdi:.1f}</div><div class="wt-res-s">{describe(true_gdi)}</div></div>
          <div class="wt-res-card main"><div class="wt-res-l">Predicted GDI</div>
            <div class="wt-res-v">{pred_gdi:.1f}</div><div class="wt-res-s">{describe(pred_gdi)}</div></div>
          <div class="wt-res-card"><div class="wt-res-l">Difference</div>
            <div class="wt-res-v">{err:+.1f}</div><div class="wt-res-s">GDI points (model average 7.7)</div></div>
        </div>""")
        show(viz.gdi_scale(pred_gdi, true_gdi))
        a, b = st.columns([1.6, 1])
        with a:
            show(viz.window_predictions(preds, true_gdi, [window_name(stages, i) for i in range(len(preds))]))
        with b:
            show(viz.test_scatter(per_video, vid))
        if lab:
            st.caption(f"Patient {lab['patient']} · gait-lab GDI left leg {lab['left']:.1f}, right leg "
                       f"{lab['right']:.1f} → average {true_gdi:.1f}. Each dot on the right is one of the "
                       "562 test videos; this one is highlighted.")

    # ---- back / next
    st.write("")
    l, _, r = st.columns([1, 4, 1])
    l.button("← Back", on_click=_go, args=(-1,), disabled=step == 0, width="stretch")
    r.button("Next →", on_click=_go, args=(1,), disabled=step == len(STEPS) - 1, width="stretch", type="primary")
