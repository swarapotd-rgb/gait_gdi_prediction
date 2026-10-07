"""
Error analysis for the trained 1D CNN GDI model.

This script:
1. Loads the held-out test set.
2. Loads the trained 1D CNN.
3. Generates test predictions.
4. Calculates MAE, RMSE and R2.
5. Performs video-level error analysis.
6. Saves an error-distribution plot.
7. Saves the worst prediction cases.
8. Saves a summary CSV.

Run from the project root:

    python src/error_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models import load_model, predict


DATA_DIR = "data/processed"
MODEL_PATH = "models/cnn.pt"
RESULTS_DIR = "results"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("1D CNN GDI ERROR ANALYSIS")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Load the held-out test data
    # ---------------------------------------------------------
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    meta_path = os.path.join(DATA_DIR, "meta_test.csv")
    meta = pd.read_csv(meta_path)

    print(f"\nTest windows: {len(X_test)}")
    print(f"Input shape: {X_test.shape}")

    # ---------------------------------------------------------
    # 2. Load the trained 1D CNN
    # ---------------------------------------------------------
    device = "cpu"

    model, y_mean, y_std = load_model(
        MODEL_PATH,
        device=device
    )

    print(f"Loaded model: {MODEL_PATH}")

    # ---------------------------------------------------------
    # 3. Generate predictions
    # ---------------------------------------------------------
    predictions = predict(
        model,
        X_test,
        y_mean,
        y_std,
        device=device
    )

    # ---------------------------------------------------------
    # 4. Window-level error metrics
    # ---------------------------------------------------------
    mae_window = mean_absolute_error(y_test, predictions)
    rmse_window = np.sqrt(
        mean_squared_error(y_test, predictions)
    )
    r2_window = r2_score(y_test, predictions)

    print("\nWINDOW-LEVEL RESULTS")
    print("-" * 40)
    print(f"MAE  : {mae_window:.2f} GDI points")
    print(f"RMSE : {rmse_window:.2f} GDI points")
    print(f"R²   : {r2_window:.3f}")

    # ---------------------------------------------------------
    # 5. Add predictions and errors to metadata
    # ---------------------------------------------------------
    results = meta.copy()

    results["true_gdi"] = y_test
    results["predicted_gdi"] = predictions
    results["error"] = predictions - y_test
    results["absolute_error"] = np.abs(predictions - y_test)

    # ---------------------------------------------------------
    # 6. Video-level analysis
    # ---------------------------------------------------------
    video_col = "videoid"

    if video_col not in results.columns:
        raise ValueError(
            f"Expected '{video_col}' column in meta_test.csv. "
            f"Found columns: {list(results.columns)}"
        )

    video_results = (
        results
        .groupby(video_col)
        .agg(
            true_gdi=("true_gdi", "mean"),
            predicted_gdi=("predicted_gdi", "mean"),
            windows=("true_gdi", "size"),
        )
        .reset_index()
    )

    video_results["error"] = (
        video_results["predicted_gdi"]
        - video_results["true_gdi"]
    )

    video_results["absolute_error"] = np.abs(
        video_results["error"]
    )

    # ---------------------------------------------------------
    # 7. Video-level metrics
    # ---------------------------------------------------------
    mae_video = mean_absolute_error(
        video_results["true_gdi"],
        video_results["predicted_gdi"]
    )

    rmse_video = np.sqrt(
        mean_squared_error(
            video_results["true_gdi"],
            video_results["predicted_gdi"]
        )
    )

    r2_video = r2_score(
        video_results["true_gdi"],
        video_results["predicted_gdi"]
    )

    print("\nVIDEO-LEVEL RESULTS")
    print("-" * 40)
    print(f"Videos analysed: {len(video_results)}")
    print(f"MAE  : {mae_video:.2f} GDI points")
    print(f"RMSE : {rmse_video:.2f} GDI points")
    print(f"R²   : {r2_video:.3f}")

    # ---------------------------------------------------------
    # 8. Save worst prediction cases
    # ---------------------------------------------------------
    worst = (
        video_results
        .sort_values("absolute_error", ascending=False)
        .head(20)
    )

    worst_path = os.path.join(
        RESULTS_DIR,
        "cnn_worst_predictions.csv"
    )

    worst.to_csv(worst_path, index=False)

    print(f"\nSaved worst predictions: {worst_path}")

    # ---------------------------------------------------------
    # 9. Error distribution plot
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))

    plt.hist(
        video_results["error"],
        bins=25,
        edgecolor="black"
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    plt.xlabel("Prediction Error (Predicted GDI - True GDI)")
    plt.ylabel("Number of Videos")
    plt.title("1D CNN GDI Prediction Error Distribution")

    plt.tight_layout()

    error_plot = os.path.join(
        RESULTS_DIR,
        "cnn_error_distribution.png"
    )

    plt.savefig(error_plot, dpi=150)
    plt.close()

    print(f"Saved error distribution: {error_plot}")

    # ---------------------------------------------------------
    # 10. Save summary metrics
    # ---------------------------------------------------------
    summary = pd.DataFrame(
        [
            {
                "Model": "1D CNN",
                "Window MAE": round(mae_window, 3),
                "Window RMSE": round(rmse_window, 3),
                "Window R2": round(r2_window, 3),
                "Video MAE": round(mae_video, 3),
                "Video RMSE": round(rmse_video, 3),
                "Video R2": round(r2_video, 3),
                "Test Videos": len(video_results),
            }
        ]
    )

    summary_path = os.path.join(
        RESULTS_DIR,
        "cnn_error_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    print(f"Saved summary: {summary_path}")

    # ---------------------------------------------------------
    # 11. Show the five worst cases
    # ---------------------------------------------------------
    print("\nFIVE WORST VIDEO-LEVEL PREDICTIONS")
    print("-" * 60)

    print(
        worst[
            [
                video_col,
                "true_gdi",
                "predicted_gdi",
                "absolute_error",
                "windows",
            ]
        ].head(5).to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
