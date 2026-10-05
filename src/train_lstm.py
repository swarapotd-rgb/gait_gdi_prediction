"""
Step 4: train the deep learning models (LSTM and 1D CNN) on the keypoint sequences.

- Uses the SAME train/val/test files as the baselines, so scores are comparable.
- Early stopping: stops when the validation error has not improved for `patience`
  epochs and keeps the best epoch's weights (prevents overfitting).
- Final scores computed once on the test set, per window and per video.

Run:  python src/train_lstm.py              (trains both models)
      python src/train_lstm.py --arch lstm  (only one)
Outputs: models/lstm.pt, models/cnn.pt, results/deep_models.csv, results/all_models.csv,
         results/learning_curve_<arch>.png, results/true_vs_pred_<arch>.png
"""
import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, r2_score

from models import MODELS, predict
from train_baselines import load, video_level

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def train_one(arch, data, args, device):
    (X_tr, y_tr, _), (X_va, y_va, _), _ = data
    set_seed()

    # Scale GDI to mean 0, std 1 - neural networks train more smoothly this way
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())
    Xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor((y_tr - y_mean) / y_std, dtype=torch.float32)

    model = MODELS[arch](n_features=X_tr.shape[2])
    model.scaler.fit(X_tr)                 # input scaling learned from TRAINING data only
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    history, best_val, best_state, wait = [], float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xt))
        losses = []
        for i in range(0, len(Xt), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb, yb = Xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            # gradient clipping: stops rare huge updates that can derail LSTM training
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            losses.append(loss.item())

        model.eval()
        train_rmse = float(np.sqrt(np.mean(losses))) * y_std
        val_rmse = rmse(y_va, predict(model, X_va, y_mean, y_std, device))
        history.append((epoch, train_rmse, val_rmse))

        if val_rmse < best_val:
            best_val, wait = val_rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"  [{arch}] epoch {epoch:3d}  train RMSE {train_rmse:6.2f}  val RMSE {val_rmse:6.2f}")
        if wait >= args.patience:
            print(f"  [{arch}] early stop at epoch {epoch}, best val RMSE {best_val:.2f}")
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, y_mean, y_std, pd.DataFrame(history, columns=["epoch", "train_rmse", "val_rmse"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--arch", choices=["lstm", "cnn", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    data = tuple(load(args.data_dir, s) for s in ("train", "val", "test"))
    X_te, y_te, m_te = data[2]
    print(f"Train windows: {len(data[0][0])}, input shape per window: {data[0][0].shape[1:]}")

    names = {"lstm": "LSTM", "cnn": "1D CNN"}
    archs = ["lstm", "cnn"] if args.arch == "both" else [args.arch]
    rows = []
    for arch in archs:
        model, y_mean, y_std, hist = train_one(arch, data, args, device)

        torch.save({"arch": arch, "n_features": X_te.shape[2], "state_dict": model.state_dict(),
                    "y_mean": y_mean, "y_std": y_std},
                   os.path.join(args.models_dir, f"{arch}.pt"))

        p_va = predict(model, data[1][0], y_mean, y_std, device)
        p_te = predict(model, X_te, y_mean, y_std, device)
        yv, pv = video_level(m_te, y_te, p_te)
        rows.append({
            "Model": names[arch], "Settings": f"lr={args.lr}, batch={args.batch_size}",
            "Val RMSE": round(rmse(data[1][1], p_va), 2),
            "Test RMSE (window)": round(rmse(y_te, p_te), 2),
            "Test R2 (window)": round(r2_score(y_te, p_te), 3),
            "Test RMSE (video)": round(rmse(yv, pv), 2),
            "Test R2 (video)": round(r2_score(yv, pv), 3),
        })

        # Learning curve: shows whether the model is overfitting
        plt.figure(figsize=(6, 4))
        plt.plot(hist.epoch, hist.train_rmse, label="train")
        plt.plot(hist.epoch, hist.val_rmse, label="validation")
        plt.xlabel("Epoch"); plt.ylabel("RMSE (GDI points)")
        plt.title(f"{names[arch]} learning curve")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.results_dir, f"learning_curve_{arch}.png"), dpi=150)
        plt.close()

        lo, hi = min(yv.min(), pv.min()) - 2, max(yv.max(), pv.max()) + 2
        plt.figure(figsize=(5, 5))
        plt.scatter(yv, pv, alpha=0.6)
        plt.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction")
        plt.xlim(lo, hi); plt.ylim(lo, hi)
        plt.xlabel("True GDI"); plt.ylabel("Predicted GDI")
        plt.title(f"{names[arch]}: test set (one dot per video)")
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.results_dir, f"true_vs_pred_{arch}.png"), dpi=150)
        plt.close()

    deep = pd.DataFrame(rows)
    deep.to_csv(os.path.join(args.results_dir, "deep_models.csv"), index=False)

    # One combined table with the baselines (if they have been run)
    base_path = os.path.join(args.results_dir, "baselines.csv")
    table = pd.concat([pd.read_csv(base_path), deep]) if os.path.exists(base_path) else deep
    table.to_csv(os.path.join(args.results_dir, "all_models.csv"), index=False)
    print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
