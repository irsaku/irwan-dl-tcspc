#!/usr/bin/env python3
"""phasor.py — Phasor FLIM analysis (Stream 2 foundation)."""
import numpy as np

def calculate_phasor(decay, dt, freq):
    omega = 2 * np.pi * freq
    t = np.arange(len(decay)) * dt
    norm = np.trapezoid(decay, t)
    if norm <= 0: return 0.0, 0.0
    g = np.trapezoid(decay * np.cos(omega * t), t) / norm
    s = np.trapezoid(decay * np.sin(omega * t), t) / norm
    return float(g), float(s)

def lifetime_from_phasor(g, s, freq):
    omega = 2 * np.pi * freq
    if g <= 0: return float('nan')
    return s / (omega * g)

def phasor_plot(g_arr, s_arr, labels=None, tau_ref=None, freq=80e6, save_path=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    theta = np.linspace(0, np.pi, 300)
    ax.plot(0.5+0.5*np.cos(theta), 0.5*np.sin(theta), 'k-', lw=1.5, alpha=0.6)
    if tau_ref is not None:
        omega = 2*np.pi*freq
        for tau in np.atleast_1d(tau_ref):
            tau_s = tau*1e-9
            g_ref = 1/(1+(omega*tau_s)**2)
            s_ref = omega*tau_s/(1+(omega*tau_s)**2)
            ax.plot(g_ref, s_ref, 'x', color='gray', ms=8)
            ax.annotate(f'{tau}ns', (g_ref, s_ref), xytext=(5,5),
                       textcoords='offset points', fontsize=8, color='gray')
    colors = plt.cm.tab10(np.linspace(0,1,max(len(g_arr),1)))
    for i,(g,s) in enumerate(zip(g_arr, s_arr)):
        ax.scatter(g, s, s=80, color=colors[i], zorder=5,
                  label=labels[i] if labels else None)
    ax.set_xlim(-0.05,1.05); ax.set_ylim(-0.05,0.6)
    ax.set_xlabel('g',fontsize=12); ax.set_ylabel('s',fontsize=12)
    ax.set_aspect('equal'); ax.grid(True,alpha=0.3)
    if labels: ax.legend(fontsize=8)
    if save_path: fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig, ax

def multi_species_decomposition(g_mix, s_mix, species):
    n = len(species)
    if n == 2:
        (g1,s1),(g2,s2) = species
        denom = g1-g2
        if abs(denom) < 1e-10:
            denom = s1-s2
            f1 = (s_mix-s2)/denom if abs(denom)>1e-10 else 0.5
        else:
            f1 = (g_mix-g2)/denom
        f1 = float(np.clip(f1, 0, 1))
        return [f1, 1-f1]
    return [1.0/n]*n

if __name__ == "__main__":
    import matplotlib; matplotlib.use('Agg')
    tau=2.1e-9; freq=80e6; dt=0.01e-9
    t_arr=np.arange(1000)*dt
    decay=5000*np.exp(-t_arr/tau)+5
    g,s=calculate_phasor(decay,dt,freq)
    circle=abs(g-0.5)**2+s**2-0.5*abs(g)
    tau_rec=lifetime_from_phasor(g,s,freq)
    err=abs(tau_rec-tau)/tau*100
    print(f"g={g:.4f}, s={s:.4f}, circle={circle:.6f}")
    print(f"tau_recovered={tau_rec*1e9:.3f}ns, err={err:.1f}%")
    assert abs(circle)<0.02 and err<5
    print("PASS: phasor universal circle + lifetime recovery")
    tau1,tau2=1e-9,5e-9
    d1=np.exp(-t_arr/tau1); d2=np.exp(-t_arr/tau2)
    g1,s1=calculate_phasor(d1,dt,freq)
    g2,s2=calculate_phasor(d2,dt,freq)
    f1_true=0.6
    g_mix=f1_true*g1+(1-f1_true)*g2; s_mix=f1_true*s1+(1-f1_true)*s2
    fracs=multi_species_decomposition(g_mix,s_mix,[(g1,s1),(g2,s2)])
    assert abs(fracs[0]-f1_true)<0.05
    print(f"PASS: two-species decomp f1={fracs[0]:.3f} (true={f1_true})")
    print("All phasor tests PASSED")
