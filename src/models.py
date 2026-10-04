"""
The two deep learning models. Both read a keypoint sequence of shape (frames, 12)
and output one number: the predicted GDI.

- LSTM:   reads the sequence frame by frame and remembers earlier frames,
          so it can learn the rhythm of walking over time.
- 1D CNN: slides small filters along the time axis to spot short movement
          patterns (like a knee bending), then combines them.
"""
import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    def __init__(self, n_features=12, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                 # x: (batch, frames, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(1)   # use the last time step


class CNN1DRegressor(nn.Module):
    def __init__(self, n_features=12, dropout=0.3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel_size=7, padding=3),
                                 nn.BatchNorm1d(c_out), nn.ReLU())

        self.conv = nn.Sequential(block(n_features, 32), nn.MaxPool1d(2),
                                  block(32, 64), nn.MaxPool1d(2),
                                  block(64, 64))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):                 # x: (batch, frames, features)
        x = self.conv(x.transpose(1, 2))  # Conv1d wants (batch, features, frames)
        x = x.mean(dim=2)                 # average over time
        return self.head(x).squeeze(1)


MODELS = {"lstm": LSTMRegressor, "cnn": CNN1DRegressor}


def load_model(path, device="cpu"):
    """Load a model saved by train_lstm.py. Returns (model, y_mean, y_std)."""
    ckpt = torch.load(path, map_location=device)
    model = MODELS[ckpt["arch"]](n_features=ckpt["n_features"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["y_mean"], ckpt["y_std"]


def predict(model, X, y_mean, y_std, device="cpu", batch=256):
    """Predict GDI for an array of windows (n, frames, 12)."""
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
            preds.append(model(xb).cpu().numpy())
    import numpy as np
    return np.concatenate(preds) * y_std + y_mean
