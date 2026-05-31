#!/usr/bin/env python3
"""
ml_fitting.py — Neural network TCSPC fitting (Stream 1).
DecayNet: predicts [A, tau, B] directly from decay histogram.
Trains on synthetic data (10k samples) in ~2 min on M5 Max.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time

N_BINS = 512

class DecayNet(nn.Module):
    def __init__(self, n_bins=N_BINS, n_params=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_bins, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_params),
        )

    def forward(self, x):
        return self.net(x)


def generate_synthetic_data(n_samples=10000, n_bins=N_BINS, t_max_ns=20.0, seed=42):
    """Generate synthetic TCSPC decays with Poisson noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max_ns, n_bins)
    X, y = [], []
    for _ in range(n_samples):
        A = rng.uniform(100, 5000)
        tau = rng.uniform(0.2, 10.0)  # ns — covers EA-TD range (τ≈2ns)
        B = rng.uniform(1, 50)
        clean = A * np.exp(-t / tau) + B
        noisy = rng.poisson(np.maximum(clean, 0.01)).astype(np.float32)
        # Normalize to [0,1]
        norm = noisy.max() if noisy.max() > 0 else 1.0
        X.append(noisy / norm)
        y.append([np.log(A/norm + 1e-6), np.log(tau), np.log(B + 1)])  # log-space
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train(n_epochs=50, n_samples=10000, device=None):
    if device is None:
        device = torch.device("cpu")  # MLX would need different backend
    print(f"Generating {n_samples} synthetic decays...")
    X, y = generate_synthetic_data(n_samples)
    split = int(0.9 * n_samples)
    Xtr, ytr = torch.tensor(X[:split]).to(device), torch.tensor(y[:split]).to(device)
    Xte, yte = torch.tensor(X[split:]).to(device), torch.tensor(y[split:]).to(device)

    model = DecayNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=256, shuffle=True)

    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        loss_sum = 0
        for xb, yb in loader:
            pred = model(xb)
            loss = nn.MSELoss()(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item()
        scheduler.step()
        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs}: loss={loss_sum/len(loader):.4f} ({time.time()-t0:.1f}s)")

    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        pred_te = model(Xte)
        # tau is log(tau) in pred — convert back
        tau_pred = torch.exp(pred_te[:, 1]).numpy()
        tau_true = torch.exp(yte[:, 1]).numpy()
        mae_pct = float(np.mean(np.abs(tau_pred - tau_true) / tau_true) * 100)
        print(f"\nTest MAE on tau: {mae_pct:.1f}%")
        assert mae_pct < 10, f"MAE {mae_pct:.1f}% too high (target <10%)"
        print("PASS: ML fitting MAE acceptable")
    return model, mae_pct


if __name__ == "__main__":
    model, mae = train(n_epochs=50, n_samples=10000)
    print(f"\nDecayNet trained. tau MAE = {mae:.1f}%")
    # Save
    torch.save(model.state_dict(), "streams/stream1-dl-tcspc/decaynet.pt")
    print("Saved: streams/stream1-dl-tcspc/decaynet.pt")
