# Proposal-Aligned Code and Result Naming

This folder uses explicit names based on the proposal tasks and each simulation purpose.

## Longitudinal Modeling (Longitudinal Vehicle Modeling)
- `src/scmpc_longitudinal/longitudinal_vehicle_model.py`
  - Discrete-time longitudinal jerk model (`p, v, a` states and jerk input).
- `simulate_longitudinal_jerk_open_loop.py`
  - Open-loop Longitudinal Modeling simulation for model validation.
- `tests/test_longitudinal_vehicle_model.py`
  - Unit tests for Longitudinal Modeling dynamics and constraints.
- `Longitudinal_Vehicle_Model_Implementation_Plan.md`
  - Longitudinal Modeling implementation plan.

## Two-Scenario SCMPC (Simplified Two-Scenario SCMPC)
- `src/scmpc_longitudinal/two_scenario_scmpc.py`
  - Baseline MPC and two-scenario SCMPC:
  - Scenario A: lead keeps current speed.
  - Scenario B: lead brakes with maximum deceleration.
- `simulate_two_scenario_scmpc_following.py`
  - Receding-horizon following simulation with two-scenario SCMPC.
- `tests/test_two_scenario_scmpc.py`
  - Unit and closed-loop tests for Two-Scenario SCMPC.

## Safety vs Comfort Trade-off Analysis
- `src/scmpc_longitudinal/following_experiments.py`
  - Shared simulation and metric computation for baseline MPC vs SCMPC comparisons.
- `simulate_safety_comfort_tradeoff_analysis.py`
  - Reproducible weight-sweep analysis and quantitative safety/comfort/conservativeness comparison.
- `tests/test_safety_comfort_tradeoff_metrics.py`
  - Unit test for analysis metric calculations.
- `Safety_Comfort_Tradeoff_Implementation_Plan.md`
  - Implementation plan for Task 3 analysis.

## Adaptive Risk-Aware Scenario Weighting
- `src/scmpc_longitudinal/two_scenario_scmpc.py`
  - Adaptive-risk-weighted two-scenario SCMPC with time-varying worst-case cost emphasis and hard safety constraints.
- `simulate_adaptive_risk_aware_weighting_analysis.py`
  - Fixed-weight SCMPC vs adaptive-weight SCMPC comparison for safety/comfort/effort metrics.
- `tests/test_adaptive_risk_weighted_scmpc.py`
  - Unit tests for risk-to-weight behavior and bounded closed-loop control action.
- `Adaptive_Risk_Aware_Weighting_Implementation_Plan.md`
  - Implementation plan for Task 4 analysis.

## Shared Package Entry
- `src/scmpc_longitudinal/__init__.py`
  - Exports proposal-relevant classes/functions.

## Simulation Results Folder
Simulations save results under `results/` with task-specific names:
- Longitudinal Modeling:
  - `results/longitudinal_jerk_open_loop_summary.txt`
  - `results/longitudinal_jerk_open_loop_trajectory.csv`
- Two-Scenario SCMPC:
  - `results/two_scenario_scmpc_following_summary.txt`
  - `results/two_scenario_scmpc_following_ego_trajectory.csv`
  - `results/two_scenario_scmpc_following_lead_trajectory.csv`
  - `results/two_scenario_scmpc_following_jerk_sequence.csv`
- Safety vs Comfort Trade-off:
  - `results/safety_comfort_tradeoff_metrics.csv`
  - `results/safety_comfort_tradeoff_comparison.csv`
  - `results/safety_comfort_tradeoff_summary.txt`
  - `results/safety_comfort_tradeoff_balanced_timeseries.png`
  - `results/safety_comfort_tradeoff_metric_bars.png`
  - `results/safety_comfort_tradeoff_trajectory_<profile>_<controller>.csv`
- Adaptive Risk-Aware Weighting:
  - `results/adaptive_risk_weighting_metrics.csv`
  - `results/adaptive_risk_weighting_comparison.csv`
  - `results/adaptive_risk_weighting_summary.txt`
  - `results/adaptive_risk_weighting_timeseries.png`
  - `results/adaptive_risk_weighting_metric_bars.png`
  - `results/adaptive_risk_weighting_trajectory_<controller>.csv`
