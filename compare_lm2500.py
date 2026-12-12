"""
Comparing the Brayton model with a real engine: GE LM2500
==========================================================
Question: how close does a simple gas-turbine cycle model get to a real,
published engine, and which missing physics matters most?

Published LM2500 figures (ISO conditions, 288.15 K, sea level)
--------------------------------------------------------------
- Overall pressure ratio:   18 : 1
- Shaft output:             25.06 MW
- Thermal efficiency:       37 %
- Exhaust gas flow:         70.5 kg/s
- Exhaust gas temperature:  566 C (839.15 K)
Sources: GE Aerospace LM2500 product page (output, exhaust flow, exhaust
temperature, efficiency); GE Power Systems aeroderivative design document and
an IOP Conf. Ser.: Mater. Sci. Eng. 1107 (2021) 012025 paper (pressure ratio).

The turbine inlet temperature (T3) is NOT published in these sources, so it is
treated as the unknown. For each version of the model we ask: what T3 would be
needed to reproduce (a) the efficiency, (b) the exhaust temperature and
(c) the power? If the model were right, all three would agree. The spread
between them shows how wrong the model is.

Model versions (each adds one piece of physics to the previous one)
-------------------------------------------------------------------
A  Baseline: air with cp = 1005 J/kg K and gamma = 1.4 everywhere
B  + hot-section gas properties: cp = 1148 J/kg K, gamma = 1.333 in the turbine
C  + 4 % pressure loss in the combustor
D  + fuel mass flow of 2 % added to the gas through the turbine

Assumed (not published) values: compressor efficiency 0.85, turbine
efficiency 0.90, hot-gas properties, 4 % pressure loss, 2 % fuel flow.
They are typical textbook values; a sensitivity test is printed at the end.

Not modelled: turbine cooling air, mechanical losses, inlet/exhaust losses,
the two-shaft arrangement. These are likely reasons for what remains.

Run:  python compare_lm2500.py   (needs numpy, scipy, matplotlib)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# --- Published LM2500 data -------------------------------------------------
PR = 18.0
T1 = 288.15
EFF_PUB = 0.37
T4_PUB = 839.15          # K (566 C)
POWER_MW = 25.06
EXHAUST_FLOW = 70.5      # kg/s (air plus fuel)


def cycle(pr, t1, t3, eta_c=0.85, eta_t=0.90, cp_c=1005.0, g_c=1.4,
          cp_t=1005.0, g_t=1.4, dp=0.0, f=0.0):
    """Cycle results per kg of compressor air.

    cp_c, g_c : specific heat and gamma of air (compressor)
    cp_t, g_t : specific heat and gamma of hot gas (turbine)
    dp        : fractional pressure loss in the combustor
    f         : fuel mass flow as a fraction of air flow
    Energy is measured from T1, so combustor heat is
    (1+f) cp_t (T3 - T1) - cp_c (T2 - T1).
    """
    ec, et = (g_c - 1) / g_c, (g_t - 1) / g_t
    t2 = t1 + (t1 * pr ** ec - t1) / eta_c
    w_c = cp_c * (t2 - t1)
    q_in = (1 + f) * cp_t * (t3 - t1) - cp_c * (t2 - t1)
    pr_t = pr * (1 - dp)
    t4 = t3 - eta_t * (t3 - t3 / pr_t ** et)
    w_t = (1 + f) * cp_t * (t3 - t4)
    w = w_t - w_c
    return {"t2": t2, "t4": t4, "w": w, "q": q_in, "eta": w / q_in}


VARIANTS = {
    "A  Baseline": {},
    "B  + hot-gas properties": dict(cp_t=1148.0, g_t=1.333),
    "C  + combustor pressure loss": dict(cp_t=1148.0, g_t=1.333, dp=0.04),
    "D  + fuel mass flow": dict(cp_t=1148.0, g_t=1.333, dp=0.04, f=0.02),
}


def implied_t3(kw, eta_c=0.85, eta_t=0.90):
    """T3 that reproduces each published number for one model version."""
    kw = dict(kw, eta_c=eta_c, eta_t=eta_t)
    m_air = EXHAUST_FLOW / (1 + kw.get("f", 0.0))
    solve = lambda g: brentq(g, 800.0, 2500.0)
    t_eff = solve(lambda t3: cycle(PR, T1, t3, **kw)["eta"] - EFF_PUB)
    t_t4 = solve(lambda t3: cycle(PR, T1, t3, **kw)["t4"] - T4_PUB)
    t_pw = solve(lambda t3: cycle(PR, T1, t3, **kw)["w"] * m_air / 1e6 - POWER_MW)
    return t_eff, t_t4, t_pw


def run_checks():
    """Version A must reproduce the original brayton.py exactly."""
    from brayton import brayton
    for pr, t3 in ((10, 1400.0), (18, 1500.0), (25, 1600.0)):
        a = cycle(pr, T1, t3)
        b = brayton(pr, T1, t3, 0.85, 0.90)
        assert abs(a["w"] - b["w_net"]) < 1e-6, "work mismatch with brayton.py"
        assert abs(a["eta"] - b["eta_th"]) < 1e-12, "efficiency mismatch"
        assert abs(a["t4"] - b["t4"]) < 1e-9, "exhaust temperature mismatch"
    print("Check passed: version A reproduces brayton.py.\n")


def main():
    run_checks()
    print("Published LM2500: pressure ratio 18, efficiency 37 %, exhaust 839 K, "
          "25.06 MW at 70.5 kg/s\n")
    print(f"{'Model version':32s}{'T3 for eff':>11}{'T3 for T4':>11}{'T3 for power':>13}{'Spread':>9}")
    rows = []
    for name, kw in VARIANTS.items():
        t = implied_t3(kw)
        rows.append(t)
        print(f"{name:32s}{t[0]:>10.0f}K{t[1]:>10.0f}K{t[2]:>12.0f}K{max(t) - min(t):>8.0f}K")

    # --- Figure -------------------------------------------------------------
    labels = [n.split("  ")[0] + "\n" + n.split("  ")[1] for n in VARIANTS]
    x = np.arange(len(labels)); w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, (lab, col) in enumerate((("matches efficiency (37 %)", "#4C72B0"),
                                    ("matches exhaust temperature (839 K)", "#C44E52"),
                                    ("matches power (25.06 MW)", "#55A868"))):
        ax.bar(x + (i - 1) * w, [r[i] for r in rows], w, label=lab, color=col)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(1100, 1750)
    ax.set_ylabel("Turbine inlet temperature needed [K]")
    ax.set_title("LM2500: T3 the model needs to match each published number")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig("fig3_lm2500_comparison.png", dpi=200)

    # --- Sensitivity of version C to the assumed efficiencies --------------
    print("\nSensitivity: spread (K) for version C with other assumed efficiencies")
    print(f"{'':>14}" + "".join(f"eta_t={e:.2f}".rjust(12) for e in (0.88, 0.90, 0.92)))
    for ec in (0.82, 0.85, 0.88):
        line = f"eta_c={ec:.2f}".rjust(14)
        for et in (0.88, 0.90, 0.92):
            t = implied_t3(VARIANTS["C  + combustor pressure loss"], ec, et)
            line += f"{max(t) - min(t):>11.0f}K"
        print(line)
    print("\nFigure saved: fig3_lm2500_comparison.png")


if __name__ == "__main__":
    main()
