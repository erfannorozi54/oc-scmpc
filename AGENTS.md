# Project Agent Guide

## Main Objective
Implement a simplified **longitudinal SCMPC** project from the proposal, based on the ECC 2024 reference paper, for safe highway following under uncertainty.

## Proposal Tasks (Explicit)
1. **Task 1: Longitudinal Vehicle Modeling**
- Implement a discrete-time longitudinal jerk model for the ego vehicle.
- State must include: longitudinal position, velocity, acceleration.
- Control action must be longitudinal jerk.
- Model should support smooth and comfortable motion.

2. **Task 2: Simplified Scenario-Based MPC**
- Implement SCMPC with exactly two lead-vehicle scenarios from the proposal:
- Scenario A: lead vehicle keeps its current estimated speed.
- Scenario B (worst case): lead vehicle brakes with maximum deceleration.
- Enforce safety constraints for both scenarios in optimization.
- Preserve worst-case safety logic so the controller always keeps a collision-avoidance option.

3. **Task 3: Safety vs Comfort Trade-off Analysis**
- Compare baseline MPC and SCMPC under the same simulation settings.
- Tune and study cost weights (`Q`, `R`).
- Report how worst-case safety constraints affect:
- smoothness (acceleration/jerk variation),
- conservativeness,
- overall tracking/control performance.

4. **Task 4 (Innovative): Adaptive Risk-Aware Scenario Weighting**
- Extend SCMPC by making scenario weights time-varying instead of fixed.
- Increase the worst-case scenario weight when time headway or safety margin decreases; reduce it when traffic is clearly safe.
- Keep hard safety constraints active at all times; adaptation only changes optimization emphasis, not safety validity.
- Evaluate whether adaptive weighting improves comfort and efficiency while preserving safety compared with fixed-weight SCMPC.

## Non-Negotiable Rules
- Use receding-horizon MPC (solve each step, apply first input).
- Respect bounds on velocity, acceleration, and jerk.
- Maintain safe longitudinal distance to lead vehicle in all enforced scenarios.
- Safety has priority over performance; no accepted result may allow collision in modeled cases.
- Keep scope consistent with the proposal (longitudinal focus, simplified scenarios).

## Required Outputs
- Clear assumptions and parameters (sampling time, horizon, limits, safety-distance settings).
- Reproducible simulation setup for both MPC and SCMPC.
- Evidence plots/tables: distance, velocity, acceleration, jerk, and control cost.
- Direct, quantitative comparison of safety and comfort metrics.
- Additional comparison for Task 4: fixed-weight SCMPC vs adaptive-weight SCMPC (safety events, comfort metrics, and average control effort).

## Academic Requirements
- Strictly avoid plagiarism.
- Do not submit/publish coursework outcomes without full instructor coordination.
- Keep statements traceable to simulation results and cited references.

## Submission Structure and Constraints
- The written project package must contain exactly these folders:
- `Proposal/`: include the project proposal PDF.
- `References/`: include research references; the primary reference must be uploaded with filename `MainRef` (keep original extension as needed).
- `Report/`: include only the final report PDF (no Word/LaTeX source submission required).
- `Codes/`: include all simulation/code files required to run results.
- Code in `Codes/` must be executable by evaluators without errors.
- Include all runtime dependencies/files needed by the code alongside the project (do not rely on missing local files).
- Do not use absolute paths tied to a personal machine.
- Do not rely on private/unavailable libraries unless they are included and runnable.
- Reported results must be reproducible and verifiable from the provided code.

## Recommended Tech Stack (Summary)
- Language/runtime: `Python 3.12`.
- Core optimization framework: `CasADi` (primary).
- Solver strategy: use `CasADi` QP/NLP interfaces; prefer QP flow for this simplified longitudinal SCMPC.
- Numerical/simulation tools: `NumPy`, `SciPy`.
- Evaluation/reporting: `Pandas`, `Matplotlib`.
- Validation: `pytest` for reproducible metric checks.

## Environment Rule for Running Code
- Always run project code using the Python virtual environment at `~/.virtualenvs/CasADi`.
- Preferred invocation examples:
- `~/.virtualenvs/CasADi/bin/python your_script.py`
- `~/.virtualenvs/CasADi/bin/python -m pytest`
