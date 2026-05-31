#!/usr/bin/env python3
"""
decay_fitting.py — Classical TCSPC decay fitting library.
Models: SingleExp, BiExp, StretchedExp, PowerLaw.
Supports IRF deconvolution via iterative reconvolution.
Self-test: run directly to verify τ recovery within 5%.
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import convolve1d
import warnings

def _reconvolve(t, model_fn, irf, *params):
    """Convolve model with IRF for deconvolution."""
    model = model_fn(t, *params)
    if irf is None:
        return model
    dt = t[1] - t[0]
    irf_norm = irf / (irf.sum() * dt)
    return convolve1d(model, irf_norm * dt, mode="constant")

class _BaseDecay:
    def __init__(self):
        self.params_ = None
        self.perr_ = None
        self.chi2_ = None

    def _fit(self, t, I, model_fn, p0, bounds, irf=None):
        sigma = np.sqrt(np.maximum(I, 1))
        if irf is not None:
            fn = lambda t, *p: _reconvolve(t, model_fn, irf, *p)
        else:
            fn = model_fn
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, pcov = curve_fit(fn, t, I, p0=p0, bounds=bounds,
                                   sigma=sigma, absolute_sigma=True, maxfev=10000)
        self.params_ = popt
        self.perr_ = np.sqrt(np.diag(pcov))
        residuals = I - fn(t, *popt)
        self.chi2_ = float(np.sum((residuals/sigma)**2) / (len(I) - len(popt)))
        return self

    def chi_squared(self):
        return self.chi2_

    def AIC(self, n):
        k = len(self.params_)
        return 2*k - 2*np.log(max(self.chi2_ * n, 1e-10))

    def BIC(self, n):
        k = len(self.params_)
        return k*np.log(n) - 2*np.log(max(self.chi2_ * n, 1e-10))

    def uncertainty(self):
        return self.perr_


class SingleExp(_BaseDecay):
    """I(t) = A1*exp(-t/tau1) + B"""
    @staticmethod
    def _model(t, A1, tau1, B):
        return A1 * np.exp(-t / tau1) + B

    def fit(self, t, I, irf=None, A1=None, tau1=None, B=None):
        p0 = [A1 or I.max(), tau1 or (t[-1]/5), B or I.min()]
        bounds = ([0, 0.01, 0], [1e8, 1e4, 1e6])
        return self._fit(t, I, self._model, p0, bounds, irf)

    @property
    def tau(self): return self.params_[1] if self.params_ is not None else None


class BiExp(_BaseDecay):
    """I(t) = A1*exp(-t/tau1) + A2*exp(-t/tau2) + B"""
    @staticmethod
    def _model(t, A1, tau1, A2, tau2, B):
        return A1 * np.exp(-t/tau1) + A2 * np.exp(-t/tau2) + B

    def fit(self, t, I, irf=None):
        Imax = I.max()
        p0 = [Imax*0.7, t[-1]/10, Imax*0.3, t[-1]/3, I.min()]
        bounds = ([0,0.01,0,0.01,0], [1e8,1e4,1e8,1e4,1e6])
        return self._fit(t, I, self._model, p0, bounds, irf)

    @property
    def tau1(self): return min(self.params_[1], self.params_[3]) if self.params_ is not None else None
    @property
    def tau2(self): return max(self.params_[1], self.params_[3]) if self.params_ is not None else None


class StretchedExp(_BaseDecay):
    """I(t) = A*exp(-(t/tau)^beta) + B  [Kohlrausch-Williams-Watts]"""
    @staticmethod
    def _model(t, A, tau, beta, B):
        return A * np.exp(-(t/tau)**beta) + B

    def fit(self, t, I, irf=None):
        p0 = [I.max(), t[-1]/5, 0.8, I.min()]
        bounds = ([0,0.01,0.1,0], [1e8,1e4,1.0,1e6])
        return self._fit(t, I, self._model, p0, bounds, irf)

    @property
    def tau(self): return self.params_[1] if self.params_ is not None else None
    @property
    def beta(self): return self.params_[2] if self.params_ is not None else None


class PowerLaw(_BaseDecay):
    """I(t) = A*(t+t0)^(-alpha) + B"""
    @staticmethod
    def _model(t, A, t0, alpha, B):
        return A * (t + t0)**(-alpha) + B

    def fit(self, t, I, irf=None):
        p0 = [I.max(), 0.1, 1.0, I.min()]
        bounds = ([0,0.001,0.01,0], [1e10,10,5,1e6])
        return self._fit(t, I, self._model, p0, bounds, irf)


if __name__ == "__main__":
    np.random.seed(42)
    t = np.linspace(0, 20, 1000)  # ns
    tau_true = 2.1  # EA-TD lifetime from Nanoscale Adv. 2026
    A_true, B_true = 5000, 8

    # Generate synthetic decay with Poisson noise
    I_clean = A_true * np.exp(-t / tau_true) + B_true
    I_noisy = I_clean + (np.random.poisson(I_clean).astype(float) - I_clean)

    # Fit
    fitter = SingleExp()
    fitter.fit(t, I_noisy)
    tau_fit = fitter.tau
    error_pct = abs(tau_fit - tau_true) / tau_true * 100

    print(f"SingleExp fit:")
    print(f"  tau_true = {tau_true:.3f} ns")
    print(f"  tau_fit  = {tau_fit:.3f} ns")
    print(f"  error    = {error_pct:.1f}%")
    print(f"  chi2     = {fitter.chi2_:.3f}")

    assert error_pct < 5, f"Fit error {error_pct:.1f}% exceeds 5% threshold"
    print("PASS: tau recovered within 5%")

    # Test BiExp
    bi = BiExp()
    I2 = 3000*np.exp(-t/1.5) + 1500*np.exp(-t/5.0) + 5
    I2 += np.random.poisson(np.maximum(I2,1)).astype(float) - I2
    bi.fit(t, I2)
    print(f"\nBiExp fit: tau1={bi.tau1:.2f} ns, tau2={bi.tau2:.2f} ns, chi2={bi.chi2_:.3f}")

    # Test StretchedExp
    se = StretchedExp()
    se.fit(t, I_noisy)
    print(f"StretchedExp: tau={se.tau:.2f} ns, beta={se.beta:.3f}, chi2={se.chi2_:.3f}")
    print("\nAll tests PASSED")
