# Adaptive Risk-Aware Scenario Weighting Implementation Plan

## Objective
Implement proposal Task 4: adaptive risk-aware weighting for two-scenario longitudinal SCMPC, where scenario weights are time-varying and react to risk, while hard safety constraints remain active at all times.

## Source Alignment
- Primary reference: `References/MainRef.pdf` (ECC 2024).
- Supporting extracted source: `References/reference_paper.txt`.
- Reference-aligned principles used here:
  - keep safety constraints hard under normal and worst-case scenario predictions,
  - preserve worst-case feasibility logic (first action coupling and worst-case safety distance),
  - use scenario emphasis through cost shaping, not by relaxing safety constraints.

## Scope and Constraints
- Longitudinal-only controller (position, velocity, acceleration; jerk input).
- Exactly two lead scenarios:
  - Scenario A: lead keeps estimated speed.
  - Scenario B: lead brakes at maximum deceleration.
- Receding horizon solve/apply-first-input loop.
- Hard bounds on velocity, acceleration, and jerk.
- Hard safety constraints for both scenarios at every step.

## Implementation Design
1. Add adaptive-risk configuration:
- Weight bounds: minimum and maximum worst-case cost emphasis.
- Risk thresholds:
  - time-headway thresholds (critical/safe),
  - safety-margin thresholds (critical/safe).
- Optional smoothing factor to avoid abrupt weight jumps.

2. Add adaptive controller:
- Build a two-scenario NLP that keeps all existing hard constraints.
- Add a scalar parameter `w_b` (worst-case scenario weight) in the objective.
- Blend nominal and worst-case stage/terminal costs with `w_b`.

3. Define risk-to-weight mapping:
- Compute current headway and safety margin from current ego/lead state.
- Convert each to a normalized risk score in [0, 1].
- Use max(score_headway, score_margin) as instantaneous risk.
- Map risk to bounded worst-case weight and apply smoothing.

4. Add Task 4 analysis pipeline:
- Compare fixed-weight SCMPC vs adaptive-weight SCMPC.
- Keep same simulation setup for both controllers.
- Save:
  - trajectories (including adaptive weight history),
  - metrics table,
  - comparison table,
  - summary report,
  - plots (time series + metric bars + adaptive weight trend).

## Metrics for Proposal Requirements
- Safety:
  - minimum safety margin,
  - number of safety violations,
  - infeasible fallback steps.
- Comfort:
  - RMS jerk,
  - jerk variation,
  - RMS acceleration.
- Efficiency / control performance:
  - velocity RMSE to reference,
  - mean control effort `E[j^2]`,
  - mean speed ratio to reference,
  - mean time headway.

## Success Criteria
- Adaptive controller runs without breaking existing Task 2/3 scripts.
- Hard safety constraints remain active in optimization for both scenarios.
- Task 4 comparison outputs are reproducible from code in `Codes/`.
- Quantitative fixed-vs-adaptive metrics are generated and stored under `Codes/results/`.
