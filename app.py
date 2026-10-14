"""
Streamlit demo: predicting Gait Deviation Index (GDI) from walking videos.

Run from the project folder:
    streamlit run app.py

Pages:
  1. Project overview       - the problem, the data and the pipeline
  2. Test-video walkthrough - one test patient, from OpenPose's output to the predicted GDI
  3. Results                - all models compared
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import viz                           # noqa: E402
import walkthrough_page              # noqa: E402
from models import load_model, predict   # noqa: E402

MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data", "processed")
RESULTS_DIR = os.path.join(ROOT, "results")
MODEL_FILES = {"1D CNN (best)": "cnn.pt", "LSTM": "lstm.pt"}

st.set_page_config(page_title="Gait GDI demo", page_icon="🚶", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=DM+Sans:wght@400;500;700&display=swap');
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #14192B; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [role="radiogroup"] p, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #E8E4D8 !important; }
.block-container { padding-top: 2rem; max-width: 1250px; }

.wt-hero { background: linear-gradient(120deg, #14192B 0%, #1F2A4A 100%); color: #F4F0E6;
  border-radius: 20px; padding: 26px 30px; margin-bottom: 18px; }
.wt-kicker { font-family: 'Space Grotesk', sans-serif; font-size: 13px; letter-spacing: 3px; color: #7FB2EE; }
.wt-h1 { font-family: 'Space Grotesk', sans-serif; font-size: 34px; font-weight: 700; margin: 4px 0 8px; }
.wt-sub { font-family: 'DM Sans', sans-serif; font-size: 16px; color: #C4CAD6; max-width: 900px; line-height: 1.5; }

.wt-step { display: flex; gap: 18px; align-items: flex-start; background: #FFFFFF; border: 1px solid #E6E1D3;
  border-left: 6px solid #2A78D6; border-radius: 16px; padding: 18px 22px; margin: 4px 0 16px; }
.wt-num { flex: none; width: 48px; height: 48px; border-radius: 50%; background: #14192B; color: #F4F0E6;
  font-family: 'Space Grotesk', sans-serif; font-size: 24px; font-weight: 700; display: flex;
  align-items: center; justify-content: center; }
.wt-title { font-family: 'Space Grotesk', sans-serif; font-size: 24px; font-weight: 700; color: #14192B; }
.wt-what { font-family: 'DM Sans', sans-serif; font-size: 16px; color: #2E3345; margin-top: 4px; line-height: 1.5; }
.wt-why { font-family: 'DM Sans', sans-serif; font-size: 14.5px; color: #4A4F5C; margin-top: 8px;
  background: #F4F0E6; border-radius: 8px; padding: 8px 12px; }

.wt-stats { display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0 14px; }
.wt-stat { flex: 1 1 120px; background: #FFFFFF; border: 1px solid #E6E1D3; border-radius: 14px; padding: 12px 14px; }
.wt-stat-v { font-family: 'Space Grotesk', sans-serif; font-size: 26px; font-weight: 700; color: #14192B; }
.wt-stat-l { font-family: 'DM Sans', sans-serif; font-size: 13px; color: #6B6F7B; }

.wt-flow { display: flex; align-items: stretch; gap: 6px; margin: 4px 0 18px; flex-wrap: wrap; }
.wt-flow-box { flex: 1 1 130px; background: #FFFFFF; border: 1px solid #E6E1D3; border-radius: 14px;
  padding: 12px; text-align: center; }
.wt-flow-box.active { background: #14192B; border-color: #14192B; }
.wt-flow-box.active .wt-flow-t { color: #F4F0E6; } .wt-flow-box.active .wt-flow-s { color: #9FB4D6; }
.wt-flow-icon { font-size: 28px; }
.wt-flow-t { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 15px; color: #14192B; }
.wt-flow-s { font-family: 'DM Sans', sans-serif; font-size: 12.5px; color: #6B6F7B; }
.wt-arrow { align-self: center; color: #8A8984; font-size: 20px; }

.wt-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 4px; }
.wt-chip { font-family: 'JetBrains Mono', monospace; font-size: 13px; padding: 4px 9px; border-radius: 999px; color: #fff; }
.wt-chip.l { background: #2A78D6; } .wt-chip.r { background: #EB6834; }

.wt-calc { background: #FFFFFF; border: 1px solid #E6E1D3; border-radius: 14px; padding: 14px 18px; margin: 8px 0 14px;
  font-family: 'DM Sans', sans-serif; }
.wt-calc-h { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 16px; color: #14192B; margin-bottom: 6px; }
.wt-calc-row { font-size: 15px; color: #2E3345; padding: 3px 0; border-bottom: 1px dashed #EEE9DC; }
.wt-calc-note { font-size: 13.5px; color: #6B6F7B; margin-top: 8px; }

.wt-result { display: flex; gap: 14px; margin: 6px 0 12px; flex-wrap: wrap; }
.wt-res-card { flex: 1 1 200px; background: #FFFFFF; border: 1px solid #E6E1D3; border-radius: 18px; padding: 18px 22px; }
.wt-res-card.main { background: #2A78D6; border-color: #2A78D6; }
.wt-res-card.main * { color: #FFFFFF !important; }
.wt-res-l { font-family: 'DM Sans', sans-serif; font-size: 14px; color: #6B6F7B; }
.wt-res-v { font-family: 'Space Grotesk', sans-serif; font-size: 48px; font-weight: 700; color: #14192B; line-height: 1.1; }
.wt-res-s { font-family: 'DM Sans', sans-serif; font-size: 13.5px; color: #4A4F5C; }
</style>
""", unsafe_allow_html=True)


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
      v [label="Walking\\nvideo"]; p [label="Pose detection\\n(OpenPose)"];
      j [label="6 leg joints\\nx, y per frame"]; f [label="Fill gaps"];
      n [label="Normalise\\n(hip-centred,\\nleg-length units)"]; w [label="4-second\\nwindows"];
      m [label="1D CNN", fillcolor="#2a78d6", fontcolor="white", color="#2a78d6"];
      g [label="GDI per window\\n-> average"];
      v -> p -> j -> f -> n -> w -> m -> g;
    }"""


# ------------------------------------------------------------------------------- sidebar
st.sidebar.title("🚶 Gait GDI demo")
st.sidebar.caption("Predicting the Gait Deviation Index from walking videos")
page = st.sidebar.radio("Go to", ["1 · Project overview", "2 · Test-video walkthrough", "3 · Results"])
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


# ------------------------------------------------------------------------------- 2. test video walkthrough
elif page.startswith("2"):
    test = load_test_set()
    if test is None:
        st.error("Test data not found in `data/processed/`. Run `python src/preprocess.py` first.")
        st.stop()
    df = test_predictions(model_file)
    per_video = df.groupby("videoid")[["true", "pred"]].mean()
    walkthrough_page.render(MODEL, model_kind, Y_MEAN, Y_STD, per_video, show)


# ------------------------------------------------------------------------------- 3. results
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
