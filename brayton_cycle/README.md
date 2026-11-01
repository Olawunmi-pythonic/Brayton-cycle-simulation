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
