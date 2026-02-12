from __future__ import annotations

import numpy as np

from src.scmpc_longitudinal import LongitudinalJerkModel, LongitudinalLimits
from src.scmpc_longitudinal.two_scenario_scmpc import (
    MPCWeights,
    SafetyConfig,
    TwoScenarioSCMPC,
    predict_lead_scenarios,
)


def test_predict_lead_scenarios_monotone_and_worst_case_lower() -> None:
    pA, pB = predict_lead_scenarios(p0=50.0, v0=20.0, dt=0.2, horizon=12, lead_worst_decel=-6.0)
    assert pA.shape == (13,)
    assert pB.shape == (13,)
    assert np.all(np.diff(pA) >= -1e-9)
    assert np.all(np.diff(pB) >= -1e-9)
    assert np.all(pB <= pA + 1e-9)


def test_two_scenario_scmpc_returns_bounded_first_input() -> None:
    model = LongitudinalJerkModel(
        dt=0.2,
        limits=LongitudinalLimits(v_min=0.0, v_max=33.0, a_min=-5.0, a_max=2.5, j_min=-6.0, j_max=3.0),
    )

    ctrl = TwoScenarioSCMPC(
        model=model,
        horizon=10,
        weights=MPCWeights(),
        safety=SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0),
    )

    x0 = np.array([0.0, 22.0, 0.0])
    pA, pB = predict_lead_scenarios(p0=55.0, v0=20.0, dt=model.dt, horizon=10, lead_worst_decel=-6.0)
    sol = ctrl.solve(x0=x0, v_ref=25.0, p_lead_a=pA, p_lead_b=pB)

    u0 = float(sol["jerk"])
    assert model.limits.j_min - 1e-9 <= u0 <= model.limits.j_max + 1e-9


def test_closed_loop_short_run_no_collision() -> None:
    dt = 0.2
    horizon = 12
    model = LongitudinalJerkModel(
        dt=dt,
        limits=LongitudinalLimits(v_min=0.0, v_max=33.0, a_min=-5.5, a_max=2.5, j_min=-6.0, j_max=3.0),
    )
    ctrl = TwoScenarioSCMPC(
        model=model,
        horizon=horizon,
        weights=MPCWeights(q_v=1.0, q_a=0.35, q_j=0.2, q_terminal_v=2.5),
        safety=SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0),
    )

    x = np.array([0.0, 21.0, 0.0])
    p_lead = 52.0
    v_lead = 21.0

    min_gap = 1e9
    for k in range(20):
        pA, pB = predict_lead_scenarios(p0=p_lead, v0=v_lead, dt=dt, horizon=horizon, lead_worst_decel=-6.0)
        sol = ctrl.solve(x0=x, v_ref=25.0, p_lead_a=pA, p_lead_b=pB)
        x = model.step(x, float(sol["jerk"]), clip_input=True)
        x = model.clip_state(x)

        a_lead = -4.5 if k >= 6 else 0.0
        v_next = max(0.0, v_lead + dt * a_lead)
        if v_next > 0.0:
            p_lead = p_lead + dt * v_lead + 0.5 * dt**2 * a_lead
        else:
            t_stop = 0.0 if v_lead <= 0 else min(dt, -v_lead / a_lead)
            p_lead = p_lead + v_lead * t_stop + 0.5 * a_lead * t_stop**2
        v_lead = v_next

        min_gap = min(min_gap, p_lead - x[0])

    assert min_gap > 0.0
