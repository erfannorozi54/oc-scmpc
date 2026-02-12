# Longitudinal Modeling Implementation Plan: Longitudinal Vehicle Modeling

## Scope
Implement the discrete-time longitudinal jerk model for the ego vehicle, as required by the proposal and AGENTS guide.

## Source Mapping
Primary reference: `References/MainRef.pdf` (ECC 2024).
Relevant equations from extracted text (`References/reference_paper.txt`):
- Eq. (13): jerk-based discrete-time kinematics.
- Eq. (14): compact state-space form.
- Eq. (16a)-(16c): longitudinal velocity/acceleration/jerk bounds.

## Longitudinal Modeling Requirements to Implement
1. State vector includes:
- Longitudinal position `p` [m]
- Longitudinal velocity `v` [m/s]
- Longitudinal acceleration `a` [m/s^2]

2. Control action:
- Longitudinal jerk `j` [m/s^3]

3. Discrete-time model (sampling period `dt`):
- `p_{k+1} = p_k + dt*v_k + 0.5*dt^2*a_k + (1/6)*dt^3*j_k`
- `v_{k+1} = v_k + dt*a_k + 0.5*dt^2*j_k`
- `a_{k+1} = a_k + dt*j_k`

4. Comfort support:
- Explicit jerk bounds and acceleration bounds.
- Utility for simulating trajectories and checking bound violations.

## Deliverables
- `Codes/src/scmpc_longitudinal/longitudinal_vehicle_model.py`
  - parameter dataclass
  - dynamics matrices `A`, `B`
  - one-step propagation
  - input/state clamping/check helpers
- `Codes/src/scmpc_longitudinal/__init__.py`
- `Codes/simulate_longitudinal_jerk_open_loop.py`
  - reproducible open-loop example simulation
- `Codes/tests/test_longitudinal_vehicle_model.py`
  - correctness tests for dynamics and bound handling

## Assumptions (Longitudinal Modeling)
- Longitudinal-only model (no lateral states in this task).
- Fixed sampling time `dt` (default 0.2 s for demo; configurable).
- Bounds are configurable and checked each step:
  - `v_min <= v <= v_max`
  - `a_min <= a <= a_max`
  - `j_min <= j <= j_max`

## Validation Plan
Run:
- `~/.virtualenvs/CasADi/bin/python -m pytest Codes/tests -q`
- `~/.virtualenvs/CasADi/bin/python Codes/simulate_longitudinal_jerk_open_loop.py`

Expected:
- All tests pass.
- Demo simulation produces physically consistent `p, v, a` trajectories with no bound violations when commands are feasible.

## Next Interfaces for Two-Scenario SCMPC
Longitudinal Modeling API will expose:
- `step(x, j)` for model rollout
- `rollout(x0, jerks)` for horizon prediction
- constraint values for future MPC/SCMPC formulation

This directly supports a receding-horizon optimizer in Two-Scenario SCMPC.
