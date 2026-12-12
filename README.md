# Gas-Turbine (Brayton) Cycle Analysis

Python model of an air-standard Brayton cycle with component isentropic efficiencies.
Compares the ideal and real cycle and studies how pressure ratio and turbine inlet
temperature (TIT) affect net specific work and thermal efficiency.

## Results (T1 = 288.15 K, TIT = 1400 K, eta_c = 0.85, eta_t = 0.90)
- Net specific work peaks near pressure ratio 10 (about 293 kJ/kg, 36.6 % efficiency)
- Real-cycle efficiency flattens near pressure ratio 25 instead of rising continuously like the ideal cycle
- Raising TIT increases both specific work and the pressure ratio at which work peaks

## Verification
`run_checks()` confirms that
1. the ideal-cycle efficiency from the code equals 1 - pr^(-(gamma-1)/gamma), and
2. the numerical maximum-work pressure ratio matches the analytical optimum
   pr = (eta_c * eta_t * T3/T1)^(gamma / (2(gamma-1))).

## Assumptions
Calorically perfect air (cp = 1005 J/kg K, gamma = 1.4), no pressure losses,
fuel mass flow neglected.

## Run
    pip install numpy matplotlib
    python brayton.py

## Possible extensions
Combustor and duct pressure losses, variable specific heats, turbojet/turbofan
thrust model, regeneration and intercooling.

## Comparison with a real engine: GE LM2500

`compare_lm2500.py` tests the model against published data for the GE LM2500
(pressure ratio 18, 25.06 MW, 37 % efficiency, exhaust 566 C, exhaust flow 70.5 kg/s,
ISO conditions). The turbine inlet temperature is not published in the sources used,
so it is treated as the unknown: for each model version the script finds the T3 needed
to match (a) the efficiency, (b) the exhaust temperature and (c) the power. If the model
were right, the three would agree.

| Model version | T3 for efficiency | T3 for exhaust T | T3 for power | Spread |
|---|---|---|---|---|
| A: baseline (air properties everywhere) | 1233 K | 1698 K | 1559 K | 466 K |
| B: + hot-gas properties | 1437 K | 1562 K | 1492 K | 125 K |
| C: + 4 % combustor pressure loss | 1510 K | 1549 K | 1507 K | 42 K |
| D: + 2 % fuel mass flow | 1457 K | 1549 K | 1490 K | 92 K |

Findings
- The baseline model cannot match all three numbers at once (466 K spread).
- Using different gas properties in the hot section gives the largest improvement.
- Adding a combustor pressure loss tightens the agreement further.
- Adding fuel mass flow in this simple form slightly worsens it, so not every extra piece of physics helps.
- The close agreement in version C depends on the assumed component efficiencies
  (0.85 and 0.90). With other plausible values the spread ranges from about 70 K to 310 K,
  so the result should not be read as a validated prediction of the engine's T3.

Not modelled: turbine cooling air, mechanical and inlet/exhaust losses, the two-shaft
arrangement. Assumed values (efficiencies, hot-gas properties, pressure loss, fuel flow)
are typical textbook figures, not published LM2500 data.

Sources: GE Aerospace LM2500 product page; GE Power Systems aeroderivative gas turbine
design document; IOP Conf. Ser.: Mater. Sci. Eng. 1107 (2021) 012025.
