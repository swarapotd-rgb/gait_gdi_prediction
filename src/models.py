"""
The two deep learning models. Both read a keypoint sequence of shape (frames, 12)
and output one number: the predicted GDI.

- LSTM:   reads the sequence frame by frame and remembers earlier frames,
          so it can learn the rhythm of walking over time.
- 1D CNN: slides small filters along the time axis to spot short movement
          patterns (like a knee bending), then combines them.

Both models first standardise each of the 12 inputs (subtract its training mean, divide by
its training standard deviation). The inputs have very different ranges - hip height barely
moves (std ~0.02) while the ankle moves a lot (std ~0.25) - and without this step the small
signals get drowned out. The means and stds are stored inside the model, so the demo
automatically applies the same scaling.
"""
import numpy as np
import torch
import torch.nn as nn


class InputScaler(nn.Module):
    """Standardise each input feature with statistics computed on the training set."""

    def __init__(self, n_features):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))

    def fit(self, X):
        """X: numpy array (windows, frames, features) from the TRAINING set only."""
        flat = X.reshape(-1, X.shape[-1])
        self.mean.copy_(torch.as_tensor(flat.mean(0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(flat.std(0) + 1e-6, dtype=torch.float32))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-6, 6)   # clamp limits rare extreme values


class LSTMRegressor(nn.Module):
    def __init__(self, n_features=12, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.scaler = InputScaler(n_features)
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                 # x: (batch, frames, features)
        out, _ = self.lstm(self.scaler(x))
        # Summarise the whole sequence: average over all frames + the final frame's memory
        summary = torch.cat([out.mean(dim=1), out[:, -1]], dim=1)
        return self.head(summary).squeeze(1)


class CNN1DRegressor(nn.Module):
    def __init__(self, n_features=12, dropout=0.3):
        super().__init__()
        self.scaler = InputScaler(n_features)

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, kernel_size=7, padding=3),
                                 nn.BatchNorm1d(c_out), nn.ReLU())

        self.conv = nn.Sequential(block(n_features, 32), nn.MaxPool1d(2),
                                  block(32, 64), nn.MaxPool1d(2),
                                  block(64, 64))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):                 # x: (batch, frames, features)
        x = self.conv(self.scaler(x).transpose(1, 2))  # Conv1d wants (batch, features, frames)
        x = x.mean(dim=2)                               # average over time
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
    return np.concatenate(preds) * y_std + y_mean


# ---- looking inside a trained model (used by the app) -----------------------------------
def scaled_input(model, window):
    """The window after the model's own input standardisation (what the network actually sees)."""
    with torch.no_grad():
        return model.scaler(torch.as_tensor(window[None], dtype=torch.float32))[0].numpy()


def saliency(model, window):
    """How much each joint coordinate at each moment changed the prediction (size of the gradient)."""
    x = torch.as_tensor(window[None], dtype=torch.float32).requires_grad_(True)
    model(x).sum().backward()
    return x.grad[0].abs().numpy()                     # (frames, 12)


def activations(model, window):
    """First layer output over time: 32 CNN filters or 64 LSTM memory units -> (channels, frames)."""
    x = model.scaler(torch.as_tensor(window[None], dtype=torch.float32))
    with torch.no_grad():
        if isinstance(model, CNN1DRegressor):
            return model.conv[0](x.transpose(1, 2))[0].numpy()
        return model.lstm(x)[0][0].T.numpy()
