"""
Gas-turbine (Brayton) cycle analysis
====================================
Air-standard Brayton cycle with constant specific heats and component
isentropic efficiencies. Sweeps pressure ratio and turbine inlet temperature
to show how specific work and thermal efficiency respond, and compares the
ideal cycle with the real (irreversible) cycle.

Assumptions
-----------
- Working fluid: air as a calorically perfect gas (cp, gamma constant)
- No pressure losses in the combustor or ducts
- Mass flow of fuel neglected (heat is added to the air stream)
- Compressor and turbine have fixed isentropic efficiencies

Run:  python brayton.py
"""

import numpy as np
import matplotlib.pyplot as plt

# --- Gas properties (air) ---------------------------------------------------
CP = 1005.0          # J/(kg K)
GAMMA = 1.4
EXP = (GAMMA - 1) / GAMMA


def brayton(pr, t1, t3, eta_c=1.0, eta_t=1.0):
    """Return cycle results for one operating point.

    Parameters
    ----------
    pr    : overall pressure ratio p2/p1
    t1    : compressor inlet temperature [K]
    t3    : turbine inlet temperature [K]
    eta_c : compressor isentropic efficiency
    eta_t : turbine isentropic efficiency
    """
    # Compressor: 1 -> 2
    t2s = t1 * pr ** EXP
    t2 = t1 + (t2s - t1) / eta_c
    w_c = CP * (t2 - t1)

    # Heat addition: 2 -> 3
    q_in = CP * (t3 - t2)

    # Turbine: 3 -> 4
    t4s = t3 / pr ** EXP
    t4 = t3 - eta_t * (t3 - t4s)
    w_t = CP * (t3 - t4)

    w_net = w_t - w_c
    eta_th = w_net / q_in if q_in > 0 else np.nan
    return {"t2": t2, "t4": t4, "w_c": w_c, "w_t": w_t,
            "w_net": w_net, "q_in": q_in, "eta_th": eta_th}


def ideal_efficiency(pr):
    """Closed-form ideal Brayton efficiency, used as a check on the code."""
    return 1 - pr ** (-EXP)


def optimum_pr_for_max_work(t1, t3, eta_c=1.0, eta_t=1.0):
    """Pressure ratio giving maximum net specific work.

    Derived by setting d(w_net)/d(pr) = 0 for constant cp:
    pr_opt = (eta_c * eta_t * t3 / t1) ** (gamma / (2 (gamma - 1)))
    """
    return (eta_c * eta_t * t3 / t1) ** (1 / (2 * EXP))


def run_checks():
    """Sanity checks against known relations."""
    # 1. Ideal-cycle efficiency from the code must match the closed form
    for pr in (5, 10, 20):
        res = brayton(pr, 288.15, 1400.0)
        assert abs(res["eta_th"] - ideal_efficiency(pr)) < 1e-9, "ideal efficiency mismatch"

    # 2. Numerical maximum of w_net must sit at the analytical optimum pr
    prs = np.linspace(2, 60, 20000)
    w = [brayton(p, 288.15, 1400.0, 0.85, 0.90)["w_net"] for p in prs]
    pr_num = prs[int(np.argmax(w))]
    pr_ana = optimum_pr_for_max_work(288.15, 1400.0, 0.85, 0.90)
    assert abs(pr_num - pr_ana) < 0.05, f"optimum pr mismatch {pr_num:.3f} vs {pr_ana:.3f}"
    print(f"Checks passed. Optimum pr for max work (eta_c=0.85, eta_t=0.90): "
          f"numerical {pr_num:.2f}, analytical {pr_ana:.2f}")


def main():
    run_checks()

    t1 = 288.15
    prs = np.linspace(2, 40, 300)

    # --- Figure 1: ideal vs real cycle at T3 = 1400 K ----------------------
    t3 = 1400.0
    ideal = [brayton(p, t1, t3) for p in prs]
    real = [brayton(p, t1, t3, eta_c=0.85, eta_t=0.90) for p in prs]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(prs, [r["w_net"] / 1e3 for r in ideal], label="Ideal")
    ax[0].plot(prs, [r["w_net"] / 1e3 for r in real], label="Real (η_c=0.85, η_t=0.90)")
    ax[0].set(xlabel="Pressure ratio", ylabel="Net specific work [kJ/kg]",
              title=f"Specific work (T3 = {t3:.0f} K)")
    ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].plot(prs, [r["eta_th"] * 100 for r in ideal], label="Ideal")
    ax[1].plot(prs, [r["eta_th"] * 100 for r in real], label="Real (η_c=0.85, η_t=0.90)")
    ax[1].set(xlabel="Pressure ratio", ylabel="Thermal efficiency [%]",
              title=f"Thermal efficiency (T3 = {t3:.0f} K)")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig1_ideal_vs_real.png", dpi=200)

    # --- Figure 2: effect of turbine inlet temperature (real cycle) --------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for t3 in (1200, 1400, 1600, 1800):
        res = [brayton(p, t1, t3, 0.85, 0.90) for p in prs]
        ax[0].plot(prs, [r["w_net"] / 1e3 for r in res], label=f"T3 = {t3} K")
        ax[1].plot(prs, [r["eta_th"] * 100 for r in res], label=f"T3 = {t3} K")
    ax[0].set(xlabel="Pressure ratio", ylabel="Net specific work [kJ/kg]",
              title="Effect of turbine inlet temperature on work")
    ax[1].set(xlabel="Pressure ratio", ylabel="Thermal efficiency [%]",
              title="Effect of turbine inlet temperature on efficiency")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig2_turbine_inlet_temperature.png", dpi=200)

    # --- Console summary ----------------------------------------------------
    print("\nOperating-point summary (T1 = 288.15 K, T3 = 1400 K, eta_c = 0.85, eta_t = 0.90)")
    print(f"{'PR':>5} {'W_net [kJ/kg]':>15} {'eta_th [%]':>12} {'T4 [K]':>9}")
    for p in (5, 10, 15, 20, 30):
        r = brayton(p, t1, 1400.0, 0.85, 0.90)
        print(f"{p:>5} {r['w_net']/1e3:>15.1f} {r['eta_th']*100:>12.1f} {r['t4']:>9.0f}")

    pr_opt = optimum_pr_for_max_work(t1, 1400.0, 0.85, 0.90)
    r = brayton(pr_opt, t1, 1400.0, 0.85, 0.90)
    print(f"\nMax net work at pr = {pr_opt:.1f}: {r['w_net']/1e3:.1f} kJ/kg, "
          f"efficiency {r['eta_th']*100:.1f} %")
    print("Figures saved: fig1_ideal_vs_real.png, fig2_turbine_inlet_temperature.png")


if __name__ == "__main__":
    main()
