#!/usr/bin/env python3
"""Unit tests for Stream 1 TCSPC fitting library."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import numpy as np
from decay_fitting import SingleExp, BiExp, StretchedExp
from phasor import calculate_phasor, lifetime_from_phasor

def test_single_exp_accuracy():
    np.random.seed(1)
    t = np.linspace(0, 20, 1000)
    tau_true = 2.1
    I = 3000 * np.exp(-t/tau_true) + 10
    I += np.random.poisson(I) - I
    fitter = SingleExp()
    fitter.fit(t, I)
    err = abs(fitter.tau - tau_true) / tau_true * 100
    assert err < 5, f"SingleExp error {err:.1f}%"
    print(f"  PASS test_single_exp_accuracy (err={err:.1f}%)")

def test_chi_squared():
    np.random.seed(2)
    t = np.linspace(0, 20, 1000)
    I = 2000 * np.exp(-t/3.0) + 5
    I += np.random.poisson(np.maximum(I,1)) - I
    fitter = SingleExp()
    fitter.fit(t, I)
    assert 0.5 < fitter.chi_squared() < 2.0, f"chi2={fitter.chi2_:.3f}"
    print(f"  PASS test_chi_squared (chi2={fitter.chi2_:.3f})")

def test_phasor_universal_circle():
    tau = 2.1e-9; freq = 80e6; dt = 0.01e-9
    t_arr = np.arange(1000) * dt
    decay = 5000 * np.exp(-t_arr/tau) + 5
    g, s = calculate_phasor(decay, dt, freq)
    residual = abs(g - 0.5)**2 + s**2 - 0.5*abs(g)
    assert abs(residual) < 0.02, f"Not on universal circle: {residual:.6f}"
    print(f"  PASS test_phasor_universal_circle (residual={residual:.6f})")

def test_phasor_lifetime_recovery():
    tau = 2.1e-9; freq = 80e6; dt = 0.01e-9
    t_arr = np.arange(1000) * dt
    decay = 5000 * np.exp(-t_arr/tau) + 5
    g, s = calculate_phasor(decay, dt, freq)
    tau_rec = lifetime_from_phasor(g, s, freq)
    err = abs(tau_rec - tau) / tau * 100
    assert err < 5, f"Phasor lifetime error {err:.1f}%"
    print(f"  PASS test_phasor_lifetime_recovery (err={err:.1f}%)")

def test_biexp():
    np.random.seed(3)
    t = np.linspace(0, 30, 1200)
    I = 2000*np.exp(-t/1.5) + 1000*np.exp(-t/6.0) + 8
    I += np.random.poisson(np.maximum(I,1)) - I
    fitter = BiExp()
    fitter.fit(t, I)
    assert 0.5 < fitter.chi_squared() < 3.0
    assert fitter.tau1 < fitter.tau2
    print(f"  PASS test_biexp (tau1={fitter.tau1:.2f}, tau2={fitter.tau2:.2f} ns)")

if __name__ == "__main__":
    print("Running Stream 1 unit tests...")
    test_single_exp_accuracy()
    test_chi_squared()
    test_phasor_universal_circle()
    test_phasor_lifetime_recovery()
    test_biexp()
    print("\n5/5 tests PASSED")
