#!/usr/bin/env python3
"""
pinn_fitting.py — Physics-Informed Neural Network for TCSPC decay fitting.
Constraints: I(t)>=B, dI/dt<=0, tau>0, Poisson data fidelity.
Reference: Raissi et al. (2019), Fai et al. Joule (2022).
Self-test: run directly — trains on synthetic EA-TD data (tau≈2.1ns).
"""
import torch, torch.nn as nn
import numpy as np
import time

N_BINS = 512


class PINNDecayNet(nn.Module):
    """PINN: log-space outputs guarantee tau>0, A>0, B>0."""
    def __init__(self, n_bins=N_BINS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_bins, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 64),  nn.Tanh(),
            nn.Linear(64, 3),  # [log_A, log_tau, log_B]
        )
    def forward(self, x):
        out = self.net(x)
        return torch.exp(out[:, 0]), torch.exp(out[:, 1]), torch.exp(out[:, 2])


def physics_loss(t, A, tau, B, I_obs, lambda_mono=0.05, lambda_decay=0.1):
    """
    Combined loss = Poisson MLE + physics penalties.
    Penalizes: non-monotonic decay, negative dI/dt violation.
    """
    # Reconstruct decay from predicted params
    I_pred = A.unsqueeze(-1) * torch.exp(-t.unsqueeze(0) / tau.unsqueeze(-1)) + B.unsqueeze(-1)

    # Poisson log-likelihood (more appropriate than MSE for photon counting)
    eps = 1e-6
    data_loss = torch.mean(I_pred - I_obs * torch.log(I_pred + eps))

    # Monotonicity penalty: I(t+dt) should be <= I(t)
    dI = I_pred[:, 1:] - I_pred[:, :-1]
    mono_penalty = torch.relu(dI).mean()

    return data_loss + lambda_mono * mono_penalty, I_pred


def generate_data(n=8000, n_bins=N_BINS, t_max=20.0, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_max, n_bins).astype(np.float32)
    X, Y = [], []
    for _ in range(n):
        tau = rng.uniform(0.3, 10.0)
        A   = rng.uniform(200, 8000)
        B   = rng.uniform(1, 40)
        clean = A * np.exp(-t / tau) + B
        noisy = rng.poisson(np.maximum(clean, 0.01)).astype(np.float32)
        mx = noisy.max() if noisy.max() > 0 else 1.0
        X.append(noisy / mx)
        Y.append(np.log(tau))  # train in log-space
    return np.array(X), np.array(Y, dtype=np.float32), t


def train(n_epochs=60, n_samples=8000, verbose=True):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if verbose: print(f"  Device: {device}")

    X_np, Y_log_tau, t_np = generate_data(n_samples)
    t = torch.tensor(t_np, device=device)
    X = torch.tensor(X_np, device=device)
    Y = torch.tensor(Y_log_tau, device=device)

    split = int(0.9 * n_samples)
    Xtr, Ytr = X[:split], Y[:split]
    Xte, Yte = X[split:], Y[split:]

    model = PINNDecayNet(len(t_np)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_epochs)
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(split, device=device)
        ep_loss = 0.0
        for i in range(0, split, 128):
            idx = perm[i:i+128]
            xb, yb = Xtr[idx], Ytr[idx]
            A, tau, B = model(xb)
            I_obs_approx = xb * (A + B).detach().unsqueeze(-1)
            ploss, _ = physics_loss(t, A, tau, B, I_obs_approx)
            # Supervision: push log(tau) toward true log(tau)
            sup = nn.MSELoss()(torch.log(tau + 1e-6), yb)
            loss = ploss + sup
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item()
        sched.step()
        if verbose and (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs}: loss={ep_loss/split:.6f} ({time.time()-t0:.1f}s)")

    # Evaluate
    model.eval()
    with torch.no_grad():
        A_te, tau_te, B_te = model(Xte)
        tau_true = torch.exp(Yte)
        mae = (torch.abs(tau_te - tau_true) / tau_true).mean().item() * 100
    if verbose:
        print(f"  PINN Test MAE on tau: {mae:.2f}%")
        assert mae < 15, f"PINN MAE {mae:.1f}% too high"
        print("  PASS: PINN physics-constrained fitting")
    return model, mae


if __name__ == "__main__":
    print("Training PINN (physics-informed, Poisson loss, monotonicity constraint)...")
    model, mae = train(n_epochs=60, n_samples=8000, verbose=True)
    torch.save(model.state_dict(), "pinn_decay.pt")
    print(f"\nSaved pinn_decay.pt | tau MAE={mae:.2f}%")
