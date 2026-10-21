"""
Streamlit app: predicting the Gait Deviation Index (GDI) from walking videos.

Run from the project folder:
    streamlit run app.py

Pages:
  1. Project overview - the problem, the data and the pipeline
  2. Results          - all models compared on the test set
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")

st.set_page_config(page_title="Gait GDI demo", page_icon="🚶", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=DM+Sans:wght@400;500;700&display=swap');
h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }
.stMarkdown p, .stMarkdown li { font-family: 'DM Sans', sans-serif; }
[data-testid="stSidebar"] { background: #14192B; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [role="radiogroup"] p, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #E8E4D8 !important; }
.block-container { padding-top: 2rem; max-width: 1250px; }
</style>
""", unsafe_allow_html=True)


def result_image(name, caption=None):
    """Show a plot saved by the training scripts in results/."""
    path = os.path.join(RESULTS_DIR, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"`results/{name}` not found - run the training scripts first.")


@st.cache_data
def results_table():
    path = os.path.join(RESULTS_DIR, "all_models.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def results_bars(table):
    """Test error per model, best model in dark blue, the mean guess in grey (lower is better)."""
    t = table.sort_values("Test RMSE (video)")
    colors = ["#2a78d6" if i == 0 else "#d9d8d2" if m == "Mean guess" else "#9cc3ef"
              for i, m in enumerate(t["Model"])]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(t["Model"], t["Test RMSE (video)"], color=colors, height=0.6)
    for y, v in enumerate(t["Test RMSE (video)"]):
        ax.text(v + 0.15, y, f"{v:.2f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("test error, RMSE in GDI points (lower is better)")
    ax.set_title("Average prediction error on 293 unseen patients", loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


PIPELINE = """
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
page = st.sidebar.radio("Go to", ["1 · Project overview", "2 · Results"])
st.sidebar.caption("UE24CS352A Machine Learning mini-project")
table = results_table()

# ------------------------------------------------------------------------------- 1. overview
if page.startswith("1"):
    st.title("Predicting gait abnormality from walking videos")
    st.markdown(
        "Doctors score how abnormal a person's walking is with the **Gait Deviation Index (GDI)**: "
        "about **100 = typical walking**, lower = more abnormal. Measuring it needs a motion-capture lab, "
        "which is slow and expensive. This project predicts GDI from an **ordinary video**, using only the "
        "positions of the hips, knees and ankles over time.")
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
    st.graphviz_chart(PIPELINE, width="stretch")
    st.subheader("What abnormal walking looks like in the data")
    a, b = st.columns(2)
    with a:
        result_image("knee_normal_vs_abnormal.png",
                     "A near-normal walker bends the knee in a clear rhythm; the abnormal walker's knee stays almost straight.")
    with b:
        result_image("gdi_histogram.png", "Most patients score well below the typical value of 100.")

# ------------------------------------------------------------------------------- 2. results
else:
    st.title("Results")
    if table is None:
        st.error("`results/all_models.csv` not found.")
        st.stop()
    st.markdown("All scores are on the **test set: 293 patients the models never saw**. "
                "RMSE = average error in GDI points (lower is better). "
                "R² = share of the differences between patients that the model explains (1 is perfect).")
    fig = results_bars(table)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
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
