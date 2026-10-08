"""
Streamlit demo: predicting Gait Deviation Index (GDI) from walking videos.

Run from the project folder:
    streamlit run app.py

Pages:
  1. Project overview       - the problem, the data and the pipeline
  2. Live video demo        - a new walking video, shown stage by stage
  3. Test-patient demo      - real patients the model never saw, with the true GDI
  4. How the model learns   - training, architecture, learned filters
  5. Results                - all models compared
"""
import os
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import video_pipeline as vp          # noqa: E402
import viz                           # noqa: E402
from demo import describe            # noqa: E402
from models import load_model, predict   # noqa: E402
from preprocess import FPS, WINDOW   # noqa: E402

MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data", "processed")
RESULTS_DIR = os.path.join(ROOT, "results")
DEMO_VIDEO_DIR = os.path.join(ROOT, "demo_videos")
MODEL_FILES = {"1D CNN (best)": "cnn.pt", "LSTM": "lstm.pt"}

st.set_page_config(page_title="Gait GDI demo", page_icon="🚶", layout="wide")


# ------------------------------------------------------------------------------- helpers
def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def result_image(name, caption=None):
    path = os.path.join(RESULTS_DIR, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"`results/{name}` not found - run the training scripts first.")


@st.cache_resource
def get_model(file_name):
    path = os.path.join(MODELS_DIR, file_name)
    if not os.path.exists(path):
        return None
    return load_model(path)


@st.cache_data
def load_test_set():
    paths = [os.path.join(DATA_DIR, f) for f in ("X_test.npy", "y_test.npy", "meta_test.csv")]
    if not all(os.path.exists(p) for p in paths):
        return None
    X, y = np.load(paths[0]), np.load(paths[1])
    meta = pd.read_csv(paths[2])
    return X, y, meta


@st.cache_data
def test_predictions(file_name):
    model, mu, sd = get_model(file_name)
    X, y, meta = load_test_set()
    df = meta.copy()
    df["pred"], df["true"] = predict(model, X, mu, sd), y
    return df


@st.cache_data
def results_table():
    path = os.path.join(RESULTS_DIR, "all_models.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def pipeline_diagram():
    return """
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#f4f8fd", color="#9cc3ef",
            fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
      edge [color="#8a8984"];
      v [label="Walking\\nvideo"]; p [label="Pose detection\\n(OpenPose / MediaPipe)"];
      j [label="6 leg joints\\nx, y per frame"]; f [label="Fill gaps"];
      n [label="Normalise\\n(hip-centred,\\nleg-length units)"]; w [label="4-second\\nwindows"];
      m [label="1D CNN", fillcolor="#2a78d6", fontcolor="white", color="#2a78d6"];
      g [label="GDI per window\\n-> average"];
      v -> p -> j -> f -> n -> w -> m -> g;
    }"""


def model_diagram(kind):
    if kind == "cnn":
        body = """
          i [label="Input\\n100 frames x 12"]; s [label="Standardise\\neach input"];
          c1 [label="Conv 1D\\n32 filters, 7 frames\\n+ BatchNorm + ReLU"]; p1 [label="Max-pool /2\\n(50 frames)"];
          c2 [label="Conv 1D\\n64 filters, 7 frames"]; p2 [label="Max-pool /2\\n(25 frames)"];
          c3 [label="Conv 1D\\n64 filters, 7 frames"]; a [label="Average over time"];
          o [label="Dropout + Linear\\n-> GDI", fillcolor="#2a78d6", fontcolor="white", color="#2a78d6"];
          i -> s -> c1 -> p1 -> c2 -> p2 -> c3 -> a -> o;"""
    else:
        body = """
          i [label="Input\\n100 frames x 12"]; s [label="Standardise\\neach input"];
          l [label="LSTM, 2 layers\\n64 memory units\\nreads frame by frame"];
          a [label="Average of all frames\\n+ final memory"];
          o [label="Dense layers\\n-> GDI", fillcolor="#2a78d6", fontcolor="white", color="#2a78d6"];
          i -> s -> l -> a -> o;"""
    return f"""digraph {{ rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#f4f8fd", color="#9cc3ef",
            fontname="Helvetica", fontsize=10, margin="0.12,0.06"]; edge [color="#8a8984"];
      {body} }}"""


def model_view_tabs(model, kind, window, key):
    """Shared 'inside the model' visuals for one window."""
    t1, t2, t3 = st.tabs(["What the model receives", "What the first layer detects",
                          "What mattered for the prediction"])
    with t1:
        st.markdown("Each 4-second window becomes a grid of **12 numbers x 100 frames**. "
                    "The model first standardises each row (subtracts the training average, divides by the "
                    "training spread), so small signals like hip movement count as much as big ones like ankle swing.")
        show(viz.model_input_heatmap(vp.scaled_input(model, window)))
    with t2:
        if kind == "cnn":
            st.markdown("Each row is one **learned movement detector**: a filter that slides along time and "
                        "lights up (dark blue) when it sees its pattern, such as a knee bending or a foot "
                        "swinging forward. Notice they fire in a rhythm that follows the steps above.")
        else:
            st.markdown("Each row is one **LSTM memory unit**. Its value changes frame by frame as it "
                        "reads the walk in order, keeping track of the rhythm so far.")
        show(viz.activations_figure(window, vp.activations(model, window), kind))
    with t3:
        st.markdown("This **saliency map** shows how much each joint coordinate at each moment changed the "
                    "predicted GDI (the size of the gradient). Darker = the model relied on it more. The bar "
                    "chart adds it up per coordinate.")
        show(viz.saliency_figure(window, vp.saliency(model, window)))


# ------------------------------------------------------------------------------- sidebar
st.sidebar.title("🚶 Gait GDI demo")
st.sidebar.caption("Predicting the Gait Deviation Index from walking videos")
page = st.sidebar.radio("Go to", ["1 · Project overview", "2 · Live video demo", "3 · Test-patient demo",
                                  "4 · How the model learns", "5 · Results"])
model_label = st.sidebar.selectbox("Model", list(MODEL_FILES), index=0)
model_file = MODEL_FILES[model_label]
model_kind = "cnn" if model_file == "cnn.pt" else "lstm"
loaded = get_model(model_file)
if loaded is None:
    st.error(f"`models/{model_file}` not found. Train the models first (`python src/train_lstm.py`).")
    st.stop()
MODEL, Y_MEAN, Y_STD = loaded
st.sidebar.markdown("---")
st.sidebar.caption("Blue = left leg · Orange = right leg")
st.sidebar.caption("UE24CS352A Machine Learning mini-project")


# ------------------------------------------------------------------------------- 1. overview
if page.startswith("1"):
    st.title("Predicting gait abnormality from walking videos")
    st.markdown(
        "Doctors score how abnormal a person's walking is with the **Gait Deviation Index (GDI)**: "
        "about **100 = typical walking**, lower = more abnormal. Measuring it needs a motion-capture lab, "
        "which is slow and expensive. This project predicts GDI from an **ordinary video**, using only the "
        "positions of the hips, knees and ankles over time.")
    table = results_table()
    c = st.columns(4)
    c[0].metric("Walking videos", "4,115")
    c[1].metric("Patients", "2,021")
    if table is not None:
        best = table.loc[table["Test RMSE (video)"].idxmin()]
        mean = table.loc[table["Model"] == "Mean guess", "Test RMSE (video)"].iloc[0]
        c[2].metric("Best model error (GDI points)", f"{best['Test RMSE (video)']:.2f}")
        c[2].caption(f"{(1 - best['Test RMSE (video)'] / mean):.0%} less than guessing the average")
        c[3].metric("Best model", best["Model"])
        c[3].caption(f"R² = {best['Test R2 (video)']:.2f} on unseen patients")
    st.subheader("The pipeline")
    st.graphviz_chart(pipeline_diagram(), width="stretch")
    st.subheader("What abnormal walking looks like in the data")
    a, b = st.columns(2)
    with a:
        result_image("knee_normal_vs_abnormal.png",
                     "A near-normal walker bends the knee in a clear rhythm; the abnormal walker's knee stays almost straight.")
    with b:
        result_image("gdi_histogram.png", "Most patients score well below the typical value of 100.")


# ------------------------------------------------------------------------------- 2. live video
elif page.startswith("2"):
    st.title("Live video demo")
    st.markdown("Give the app a walking video and follow it through **every step** the model uses, "
                "from raw pixels to a predicted GDI.")

    demo_videos = vp.list_demo_videos(DEMO_VIDEO_DIR)
    src = st.radio("Video source", ["Upload a video", "Pick from demo_videos/ folder"], horizontal=True,
                   index=1 if demo_videos else 0)
    video_path, video_name = None, None
    if src.startswith("Upload"):
        up = st.file_uploader("Walking video (mp4, mov, avi)", type=["mp4", "mov", "avi", "m4v"])
        if up is not None:
            key = f"upload::{up.name}::{up.size}"
            if st.session_state.get("upload_key") != key:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.name)[1])
                tmp.write(up.getbuffer()); tmp.close()
                st.session_state["upload_key"], st.session_state["upload_path"] = key, tmp.name
            video_path, video_name = st.session_state["upload_path"], up.name
    else:
        if demo_videos:
            choice = st.selectbox("Video", demo_videos)
            video_path, video_name = os.path.join(DEMO_VIDEO_DIR, choice), choice
        else:
            st.info("Create a folder called `demo_videos` in the project and put walking videos in it.")

    with st.expander("Tips for a video that works"):
        st.markdown("- Whole body visible, head to feet\n- Camera still (not panning)\n- One person in frame\n"
                    "- At least 8-10 seconds of normal-speed walking (not slow motion)\n"
                    "- Walking towards/away from the camera, or across it")

    if video_path and st.button("▶ Analyse video", type="primary"):
        bar = st.progress(0.0, text="Finding the body joints in every frame (MediaPipe)...")
        try:
            video = vp.extract_pose(video_path, progress=lambda f: bar.progress(f, text=f"Pose detection {f:.0%}"))
            stages = vp.preprocess_stages(video["keypoints"])
            preds = predict(MODEL, stages["inputs"], Y_MEAN, Y_STD)
            st.session_state["live"] = {"name": video_name, "path": video_path, "video": video,
                                        "stages": stages, "preds": preds, "model": model_file}
        except Exception as e:      # show a friendly message instead of a crash
            st.session_state.pop("live", None)
            st.error(f"Could not analyse this video: {e}")
        bar.empty()

    live = st.session_state.get("live")
    if live and live["model"] != model_file:                 # model changed in the sidebar
        live["preds"] = predict(MODEL, live["stages"]["inputs"], Y_MEAN, Y_STD)
        live["model"] = model_file

    if live:
        video, stages, preds = live["video"], live["stages"], live["preds"]
        gdi = float(preds.mean())
        st.success(f"**{live['name']}** - predicted GDI **{gdi:.1f}** ({describe(gdi)})")
        tabs = st.tabs(["1 · Video", "2 · Pose detection", "3 · Raw keypoints", "4 · Fill gaps",
                        "5 · Normalise", "6 · Windows", "7 · Inside the model", "8 · Prediction"])

        with tabs[0]:
            st.markdown("**The input is just an ordinary video.** It is resampled to **25 frames per second**, "
                        "the same rate as the clinic videos the model was trained on.")
            a, b = st.columns([2, 1])
            with a:
                st.video(vp.load_video_file(live["path"]))
            with b:
                st.metric("Original frame rate", f"{video['src_fps']:.0f} fps")
                st.metric("Frames used (25 fps)", f"{len(video['keypoints'])}")
                st.metric("Length analysed", f"{len(video['keypoints']) / FPS:.1f} s")

        with tabs[1]:
            st.markdown("**MediaPipe** finds 33 body points in every frame. The model only uses **6 of them**: "
                        "both hips, knees and ankles (blue = left leg, orange = right leg). "
                        "In the training data the same points came from a similar tool, **OpenPose**.")
            detected = ~np.isnan(video["keypoints"]).any(axis=1)
            a, b = st.columns([1.3, 1])
            with a:
                st.image(vp.skeleton_video_gif(video, stages), caption="Detected skeleton (4 seconds, looping)")
            with b:
                st.metric("Frames with all 6 leg joints found", f"{detected.mean():.0%}")
                st.markdown("Each frame now becomes **12 numbers**: the x and y position of 6 joints. "
                            "The video itself is no longer needed.")

        with tabs[2]:
            st.markdown("These are the raw joint positions in **pixels**. Steps show up as a regular up-and-down "
                        "rhythm. Shaded frames are where a joint was hidden or not found.")
            show(viz.raw_keypoints(stages["raw"], stages["missing"]))

        with tabs[3]:
            st.markdown("Missing points are **filled in** by drawing a straight line between the frames "
                        "before and after (linear interpolation). Models cannot handle empty values.")
            joint = "LKNE" if np.isnan(stages["raw"][:, 3]).sum() >= np.isnan(stages["raw"][:, 9]).sum() else "RKNE"
            show(viz.gap_filling(stages["raw"], stages["filled"], joint))

        with tabs[4]:
            st.markdown("**Normalisation** removes body size and distance from the camera:\n"
                        "1. **Centre** every frame on the middle of the hips, so the hips are always at (0, 0).\n"
                        "2. **Scale** by the person's leg length, so a tall adult and a small child look the same size.\n\n"
                        "What is left is only **how** the person moves.")
            show(viz.normalisation(stages["filled"], stages["norm"]))
            a, b = st.columns([1, 2])
            with a:
                st.image(vp.stick_figure_gif(stages["inputs"][0], title="normalised walk"),
                         caption="The normalised movement (first 4-second window)")
            with b:
                show(viz.knee_angle_over_time(stages["filled"], stages["windows"]))

        with tabs[5]:
            st.markdown(f"The walk is cut into **4-second windows of {WINDOW} frames** (about 3-4 full strides each). "
                        "Windows where the legs were hidden more than 25% of the time are skipped, "
                        "because most of their values would be guesses.")
            show(viz.windows_timeline(stages["windows"], len(stages["norm"])))
            if stages["fallback"]:
                st.warning("Every window had many hidden joints, so all of them were used anyway. "
                           "Treat this prediction with extra caution.")

        with tabs[6]:
            names = [f"Window {i + 1}" for i in range(len(stages["inputs"]))]
            pick = st.selectbox("Window to inspect", names, key="live_win")
            model_view_tabs(MODEL, model_kind, stages["inputs"][names.index(pick)], "live")

        with tabs[7]:
            st.markdown("The model predicts a GDI for **each window**; the final answer is their **average**, "
                        "which smooths out any single odd stretch of walking.")
            show(viz.window_predictions(preds))
            show(viz.gdi_scale(gdi))
            st.metric("Predicted GDI", f"{gdi:.1f}")
            st.caption(describe(gdi))
            st.caption("Pipeline demonstration only - not a medical assessment. The model was trained on "
                       "patients at one clinic using OpenPose keypoints; this video uses MediaPipe keypoints.")


# ------------------------------------------------------------------------------- 3. test patients
elif page.startswith("3"):
    st.title("Test-patient demo")
    st.markdown("These are **real clinic patients the model never saw during training** (the test set, "
                "split by patient). Here we know the doctors' true GDI, so we can check the prediction.")
    test = load_test_set()
    if test is None:
        st.error("Test data not found in `data/processed/`. Run `python src/preprocess.py` first.")
        st.stop()
    X, y, meta = test
    df = test_predictions(model_file)
    per_video = df.groupby("videoid")[["true", "pred"]].mean()
    per_video["error"] = per_video["pred"] - per_video["true"]

    ids = [int(v) for v in per_video.index]
    if "patient_pick" not in st.session_state:
        st.session_state["patient_pick"] = ids[0]
    a, b = st.columns([3, 1])
    with b:
        st.write("")
        if st.button("🎲 Random patient"):
            st.session_state["patient_pick"] = int(np.random.choice(ids))
    with a:
        vid = st.selectbox("Test video", ids, key="patient_pick",
                           format_func=lambda v: f"Video {v} · true GDI {per_video.loc[v, 'true']:.1f}")

    rows = np.where(meta["videoid"].to_numpy() == vid)[0]
    windows, preds = X[rows], df["pred"].to_numpy()[rows]
    true_gdi, pred_gdi = float(per_video.loc[vid, "true"]), float(per_video.loc[vid, "pred"])

    c = st.columns(3)
    c[0].metric("True GDI (gait lab)", f"{true_gdi:.1f}")
    c[0].caption(describe(true_gdi))
    c[1].metric("Predicted GDI", f"{pred_gdi:.1f}")
    c[1].caption(describe(pred_gdi))
    c[2].metric("Error (predicted - true)", f"{pred_gdi - true_gdi:+.1f} points")
    show(viz.gdi_scale(pred_gdi, true_gdi))

    t1, t2, t3 = st.tabs(["Movement", "Inside the model", "Prediction"])
    with t1:
        a, b = st.columns([1, 2])
        with a:
            st.image(vp.stick_figure_gif(windows[0], title=f"video {vid}"),
                     caption="Normalised walk (first 4-second window)")
        with b:
            show(viz.knee_angle_over_time(np.concatenate(list(windows)),
                                          [{"start": i * WINDOW} for i in range(len(windows))],
                                          "Knee angle across all windows of this video"))
    with t2:
        names = [f"Window {i + 1}" for i in range(len(windows))]
        pick = st.selectbox("Window to inspect", names, key="test_win")
        model_view_tabs(MODEL, model_kind, windows[names.index(pick)], "test")
    with t3:
        a, b = st.columns([1.6, 1])
        with a:
            show(viz.window_predictions(preds, true_gdi))
        with b:
            show(viz.test_scatter(per_video, vid))


# ------------------------------------------------------------------------------- 4. learning
elif page.startswith("4"):
    st.title("How the model learns")
    st.markdown(
        "Training repeats one loop over the **12,546 training windows**:\n"
        "1. The model predicts a GDI for a small batch of 32 windows.\n"
        "2. The error is measured (mean squared error against the true GDI).\n"
        "3. Every weight is nudged slightly in the direction that reduces the error (the **Adam** optimiser).\n\n"
        "One pass through all windows is an **epoch**. After each epoch the model is checked on the "
        "**validation patients**; training stops when that error has not improved for 15 epochs "
        "(**early stopping**), and the best version is kept.")
    st.subheader("The architecture")
    st.graphviz_chart(model_diagram(model_kind), width="stretch")

    st.subheader("Learning curves")
    st.markdown("Training error keeps falling, but validation error levels off: after that point the model "
                "would only be memorising the training patients (**overfitting**), so training stops.")
    a, b = st.columns(2)
    with a:
        result_image("learning_curve_cnn.png", "1D CNN")
    with b:
        result_image("learning_curve_lstm.png", "LSTM")

    if model_kind == "cnn":
        st.subheader("What the CNN learned")
        st.markdown("The first layer has 32 small **filters**. Each looks at 7 frames (0.28 s) of all 12 joint "
                    "coordinates and learned, from data alone, a short movement pattern worth detecting. "
                    "Nobody programmed these patterns in.")
        show(viz.cnn_filters(MODEL))
    else:
        st.info("Switch the model in the sidebar to **1D CNN** to see its learned filters.")

    st.subheader("Compared with hand-made features")
    st.markdown("The baseline models used 38 features we designed by hand. Random Forest found ankle "
                "movement and knee bending most useful - the same things doctors look at.")
    result_image("feature_importance.png")


# ------------------------------------------------------------------------------- 5. results
else:
    st.title("Results")
    table = results_table()
    if table is None:
        st.error("`results/all_models.csv` not found.")
        st.stop()
    st.markdown("All scores are on the **test set: 293 patients the models never saw**. "
                "RMSE = average error in GDI points (lower is better). "
                "R² = share of the differences between patients that the model explains (1 is perfect).")
    show(viz.results_bars(table))
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        "**Key findings**\n"
        "- Every model beats guessing the average, so the keypoints really carry information about gait.\n"
        "- The two **sequence models** (1D CNN, LSTM) beat all the hand-made-feature models: "
        "**movement over time matters most**, as the original paper found.\n"
        "- The **1D CNN** is best. Gait is a short repeating pattern, which suits its 7-frame filters.\n\n"
        "**Limitation:** predictions are pulled towards the average GDI, so the most severe patients are "
        "predicted as healthier than they are (see the plots below).")
    a, b = st.columns(2)
    with a:
        result_image("true_vs_pred_cnn.png", "1D CNN: true vs predicted")
    with b:
        result_image("true_vs_pred_baseline.png", "XGBoost: true vs predicted")
