# Safety vs Comfort Trade-off Implementation Plan: Baseline MPC vs Two-Scenario SCMPC

## Scope
Implement Task 3 from the proposal: compare baseline MPC and two-scenario SCMPC under identical simulation settings, tune cost weights, and report how worst-case safety constraints affect comfort, conservativeness, and tracking/control performance.

## Source Mapping
Primary reference: `References/MainRef.pdf` (ECC 2024) and extracted text in `References/reference_paper.txt`.
Key ideas mapped for this simplified longitudinal project:
- SCMPC handles uncertainty by enforcing constraints over multiple scenarios.
- Safety constraints remain hard; worst-case handling increases conservativeness.
- Trade-off between safety/comfort/performance is shaped by cost weights.

## Task 3 Requirements to Implement
1. Use identical closed-loop following scenario and limits for both controllers:
- Baseline MPC: Scenario A safety constraints only.
- Two-Scenario SCMPC: Scenario A + worst-case Scenario B constraints.

2. Tune and sweep weights (proposal notation `Q`, `R` in simplified scalarized form):
- Tracking weight (`q_v`, terminal tracking)
- Comfort weight (`q_a`)
- Control effort weight (`q_j`)

3. Quantitative outputs for each controller and weight profile:
- Safety metrics: minimum gap, minimum safety margin, number of safety violations.
- Comfort metrics: RMS acceleration, RMS jerk, jerk variation.
- Performance metrics: velocity-tracking RMSE, mean control effort (`mean(j^2)`).
- Conservativeness metrics: mean time headway and average speed ratio to reference.

4. Evidence artifacts:
- CSV metrics table (all profiles × both controllers)
- Per-profile trajectory CSV files for distance, velocity, acceleration, jerk
- Summary text report and comparison plots

## Deliverables
- `Codes/src/scmpc_longitudinal/following_experiments.py`
  - shared closed-loop simulator and metric computation
- `Codes/simulate_safety_comfort_tradeoff_analysis.py`
  - weight sweep and baseline-vs-SCMPC comparison pipeline
- `Codes/results/safety_comfort_tradeoff_metrics.csv`
- `Codes/results/safety_comfort_tradeoff_summary.txt`
- `Codes/results/safety_comfort_tradeoff_*.png`
- `Codes/results/safety_comfort_tradeoff_trajectory_*.csv`
- `Codes/tests/test_safety_comfort_tradeoff_metrics.py`

## Assumptions
- Longitudinal-only control as defined in proposal scope.
- Perfect lead-state estimation for this stage.
- Lead true behavior includes a hard-brake phase to activate worst-case effects.
- Safety distance policy for evaluation: `gap_required = tau * v_ego + d0`.

## Validation Plan
Run:
- `~/.virtualenvs/CasADi/bin/python -m pytest -q Codes/tests`
- `~/.virtualenvs/CasADi/bin/python Codes/simulate_safety_comfort_tradeoff_analysis.py`

Expected outcomes:
- SCMPC achieves fewer or equal safety violations than baseline MPC.
- SCMPC is more conservative on average (higher headway / lower speed ratio).
- Comfort and effort metrics vary with weight profile, showing the safety-comfort trade-off.
