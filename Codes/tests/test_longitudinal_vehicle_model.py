from __future__ import annotations

import numpy as np

from src.scmpc_longitudinal import LongitudinalJerkModel, LongitudinalLimits


def test_matrices_match_reference_discretization() -> None:
    dt = 0.2
    model = LongitudinalJerkModel(dt=dt)

    expected_A = np.array(
        [
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ]
    )
    expected_B = np.array([[dt**3 / 6.0], [0.5 * dt**2], [dt]])

    assert np.allclose(model.A, expected_A)
    assert np.allclose(model.B, expected_B)


def test_step_matches_closed_form() -> None:
    model = LongitudinalJerkModel(dt=0.1)
    x = np.array([12.0, 20.0, -1.0])
    j = -2.0

    x_next = model.step(x, j, clip_input=False)

    dt = 0.1
    expected = np.array(
        [
            x[0] + dt * x[1] + 0.5 * dt**2 * x[2] + (dt**3 / 6.0) * j,
            x[1] + dt * x[2] + 0.5 * dt**2 * j,
            x[2] + dt * j,
        ]
    )
    assert np.allclose(x_next, expected)


def test_jerk_is_clipped_when_enabled() -> None:
    limits = LongitudinalLimits(j_min=-1.0, j_max=1.0)
    model = LongitudinalJerkModel(dt=0.2, limits=limits)

    x = np.array([0.0, 10.0, 0.0])
    unclipped = model.step(x, jerk=3.0, clip_input=False)
    clipped = model.step(x, jerk=3.0, clip_input=True)

    expected_clipped = model.A @ x + model.B[:, 0] * 1.0

    assert not np.allclose(unclipped, clipped)
    assert np.allclose(clipped, expected_clipped)


def test_rollout_and_violation_counting() -> None:
    limits = LongitudinalLimits(v_min=0.0, v_max=30.0, a_min=-2.0, a_max=2.0, j_min=-1.0, j_max=1.0)
    model = LongitudinalJerkModel(dt=0.2, limits=limits)

    x0 = np.array([0.0, 25.0, 0.0])
    jerks = np.array([0.5, 0.5, 0.5, 5.0])

    traj = model.rollout(x0, jerks, clip_input=True)
    violations = model.violations(traj, jerks)

    assert traj.shape == (jerks.size + 1, 3)
    # Last jerk command is out of bounds in raw sequence.
    assert violations["j"] == 1
    # Dynamics were rolled out with clipped jerk; state checks remain defined.
    assert isinstance(violations["v"], int)
    assert isinstance(violations["a"], int)
