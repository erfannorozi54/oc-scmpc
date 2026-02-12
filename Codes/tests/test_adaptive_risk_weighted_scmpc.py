from __future__ import annotations

import numpy as np

from src.scmpc_longitudinal import LongitudinalJerkModel, LongitudinalLimits
from src.scmpc_longitudinal.two_scenario_scmpc import (
    AdaptiveRiskConfig,
    AdaptiveRiskWeightedSCMPC,
    MPCWeights,
    SafetyConfig,
    predict_lead_scenarios,
)


def test_adaptive_weight_rises_when_risk_is_high() -> None:
    model = LongitudinalJerkModel(
        dt=0.2,
        limits=LongitudinalLimits(v_min=0.0, v_max=33.0, a_min=-5.5, a_max=2.5, j_min=-6.0, j_max=3.0),
    )
    risk = AdaptiveRiskConfig(
        min_worst_case_weight=0.2,
        max_worst_case_weight=0.95,
        critical_headway_s=1.0,
        safe_headway_s=2.2,
        critical_margin_m=1.0,
        safe_margin_m=9.0,
        smoothing=1.0,
    )
    ctrl = AdaptiveRiskWeightedSCMPC(
        model=model,
        horizon=12,
        weights=MPCWeights(),
        safety=SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0),
        risk=risk,
    )

    x_safe = np.array([0.0, 20.0, 0.0])
    x_risky = np.array([40.0, 25.0, 0.0])
    lead_safe = 70.0
    lead_risky = 55.0

    w_safe = ctrl.compute_worst_case_weight(x0=x_safe, lead_position_now=lead_safe, previous_weight=0.2)
    w_risky = ctrl.compute_worst_case_weight(x0=x_risky, lead_position_now=lead_risky, previous_weight=0.2)

    assert risk.min_worst_case_weight <= w_safe <= risk.max_worst_case_weight
    assert risk.min_worst_case_weight <= w_risky <= risk.max_worst_case_weight
    assert w_risky > w_safe


def test_adaptive_controller_returns_bounded_weight_and_input() -> None:
    model = LongitudinalJerkModel(
        dt=0.2,
        limits=LongitudinalLimits(v_min=0.0, v_max=33.0, a_min=-5.5, a_max=2.5, j_min=-6.0, j_max=3.0),
    )
    risk = AdaptiveRiskConfig(min_worst_case_weight=0.15, max_worst_case_weight=0.9, smoothing=0.4)
    ctrl = AdaptiveRiskWeightedSCMPC(
        model=model,
        horizon=10,
        weights=MPCWeights(),
        safety=SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0),
        risk=risk,
    )
    x0 = np.array([0.0, 22.0, 0.0])
    p_a, p_b = predict_lead_scenarios(p0=54.0, v0=22.0, dt=0.2, horizon=10, lead_worst_decel=-6.0)
    sol = ctrl.solve(x0=x0, v_ref=25.0, p_lead_a=p_a, p_lead_b=p_b)

    u0 = float(sol["jerk"])
    wb = float(sol["worst_case_weight"])
    assert model.limits.j_min - 1e-9 <= u0 <= model.limits.j_max + 1e-9
    assert risk.min_worst_case_weight - 1e-9 <= wb <= risk.max_worst_case_weight + 1e-9
