"""
Step 3: train the baseline models (mean guess, Linear Regression, Random Forest, XGBoost).

- Settings are chosen on the VALIDATION set.
- Final scores are computed ONCE on the TEST set.
- Scores are reported per window and per video (average of a video's window predictions).

Run:  python src/train_baselines.py
Outputs: results/baselines.csv, results/feature_importance.png, results/true_vs_pred_baseline.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import make_features

SEED = 42


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def load(data_dir, name):
    X = np.load(os.path.join(data_dir, f"X_{name}.npy"))
    y = np.load(os.path.join(data_dir, f"y_{name}.npy"))
    meta = pd.read_csv(os.path.join(data_dir, f"meta_{name}.csv"))
    return X, y, meta


def video_level(meta, y, pred):
    """Average window predictions per video, so each video counts once."""
    df = pd.DataFrame({"videoid": meta.videoid, "y": y, "pred": pred})
    df = df.groupby("videoid").mean()
    return df.y.to_numpy(), df.pred.to_numpy()


def candidates():
    """A few settings per model; the best is picked on the validation set."""
    yield "Linear Regression", {"alpha": 1.0}, lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    yield "Linear Regression", {"alpha": 10.0}, lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    for depth in (6, 12, None):
        yield "Random Forest", {"max_depth": depth}, lambda d=depth: RandomForestRegressor(
            n_estimators=300, max_depth=d, min_samples_leaf=2, n_jobs=-1, random_state=SEED)
    for depth, lr in ((3, 0.05), (5, 0.05), (4, 0.1)):
        yield "XGBoost", {"max_depth": depth, "lr": lr}, lambda d=depth, l=lr: XGBRegressor(
            n_estimators=400, max_depth=d, learning_rate=l, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    X_tr, y_tr, m_tr = load(args.data_dir, "train")
    X_va, y_va, m_va = load(args.data_dir, "val")
    X_te, y_te, m_te = load(args.data_dir, "test")

    print("Making features...")
    F_tr, F_va, F_te = make_features(X_tr), make_features(X_va), make_features(X_te)
    for name, F, y in (("train", F_tr, y_tr), ("val", F_va, y_va), ("test", F_te, y_te)):
        F.assign(GDI=y).to_csv(os.path.join(args.data_dir, f"features_{name}.csv"), index=False)
    print(f"{F_tr.shape[1]} features per window")

    # 1. Mean guess
    mean_gdi = y_tr.mean()
    best = {"Mean guess": (None, {}, np.full(len(y_va), mean_gdi), np.full(len(y_te), mean_gdi))}

    # 2-4. Pick each model's best setting on validation
    val_scores = {}
    for name, params, build in candidates():
        model = build().fit(F_tr, y_tr)
        score = rmse(y_va, model.predict(F_va))
        print(f"  {name:18s} {str(params):32s} val RMSE {score:.2f}")
        if name not in val_scores or score < val_scores[name]:
            val_scores[name] = score
            best[name] = (model, params, model.predict(F_va), model.predict(F_te))

    rows = []
    for name, (model, params, p_va, p_te) in best.items():
        yv, pv = video_level(m_te, y_te, p_te)
        rows.append({
            "Model": name,
            "Settings": str(params) if params else "-",
            "Val RMSE": round(rmse(y_va, p_va), 2),
            "Test RMSE (window)": round(rmse(y_te, p_te), 2),
            "Test R2 (window)": round(r2_score(y_te, p_te), 3),
            "Test RMSE (video)": round(rmse(yv, pv), 2),
            "Test R2 (video)": round(r2_score(yv, pv), 3),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.results_dir, "baselines.csv"), index=False)
    print("\n" + table.to_string(index=False))

    # Feature importance from the Random Forest
    rf = best["Random Forest"][0]
    imp = pd.Series(rf.feature_importances_, index=F_tr.columns).sort_values().tail(15)
    plt.figure(figsize=(7, 5))
    imp.plot.barh(color="#4C72B0")
    plt.xlabel("Importance")
    plt.title("Top 15 features (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "feature_importance.png"), dpi=150)
    plt.close()

    # True vs predicted for the best baseline (by validation RMSE)
    best_name = min(val_scores, key=val_scores.get)
    yv, pv = video_level(m_te, y_te, best[best_name][3])
    lo, hi = min(yv.min(), pv.min()) - 2, max(yv.max(), pv.max()) + 2
    plt.figure(figsize=(5, 5))
    plt.scatter(yv, pv, alpha=0.6)
    plt.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction")
    plt.xlim(lo, hi); plt.ylim(lo, hi)
    plt.xlabel("True GDI"); plt.ylabel("Predicted GDI")
    plt.title(f"{best_name}: test set (one dot per video)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "true_vs_pred_baseline.png"), dpi=150)
    plt.close()
    print(f"\nBest baseline on validation: {best_name}. Plots saved in {args.results_dir}/")


if __name__ == "__main__":
    main()
