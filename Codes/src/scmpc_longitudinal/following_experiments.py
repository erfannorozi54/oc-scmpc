"""Closed-loop following experiments and metrics for trade-off analysis."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import io

import numpy as np
import pandas as pd

from .logging_utils import get_logger
from .longitudinal_vehicle_model import LongitudinalJerkModel, LongitudinalLimits
from .two_scenario_scmpc import (
    AdaptiveRiskConfig,
    AdaptiveRiskWeightedSCMPC,
    BaselineLongitudinalMPC,
    MPCWeights,
    SafetyConfig,
    TwoScenarioSCMPC,
    predict_lead_scenarios,
)

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class FollowingScenarioConfig:
    dt: float = 0.2
    horizon: int = 15
    sim_steps: int = 90
    v_ref: float = 27.0
    ego_x0: tuple[float, float, float] = (0.0, 23.0, 0.0)
    lead_x0: tuple[float, float, float] = (55.0, 24.0, 0.0)
    brake_start_s: float = 5.0
    lead_true_decel: float = -4.5
    limits: LongitudinalLimits = LongitudinalLimits(
        v_min=0.0, v_max=33.0, a_min=-5.5, a_max=2.5, j_min=-6.0, j_max=3.0
    )


TRAJECTORY_COLUMNS = [
    "time_s",
    "ego_position_m",
    "ego_velocity_mps",
    "ego_acceleration_mps2",
    "lead_position_m",
    "lead_velocity_mps",
    "lead_acceleration_mps2",
    "gap_m",
    "required_gap_m",
    "safety_margin_m",
    "jerk_mps3",
    "worst_case_weight",
]


def _update_lead_state(p_lead: float, v_lead: float, a_lead: float, dt: float) -> tuple[float, float]:
    v_next = max(0.0, v_lead + dt * a_lead)
    if v_next > 0.0:
        p_next = p_lead + dt * v_lead + 0.5 * dt**2 * a_lead
    else:
        t_stop = 0.0 if v_lead <= 0.0 else min(dt, -v_lead / a_lead)
        p_next = p_lead + v_lead * t_stop + 0.5 * a_lead * t_stop**2
    return p_next, v_next


def compute_following_metrics(
    ego: np.ndarray,
    lead: np.ndarray,
    jerks: np.ndarray,
    safety: SafetyConfig,
    v_ref: float,
    dt: float,
) -> dict[str, float]:
    gap = lead[:, 0] - ego[:, 0]
    required_gap = safety.tau * ego[:, 1] + safety.d0
    margin = gap - required_gap

    jerk_diff = np.diff(jerks) if jerks.size >= 2 else np.array([0.0], dtype=float)
    vel_err = ego[:, 1] - v_ref

    headway = gap / np.maximum(ego[:, 1], 0.1)

    return {
        "min_gap_m": float(np.min(gap)),
        "min_required_gap_m": float(np.min(required_gap)),
        "min_safety_margin_m": float(np.min(margin)),
        "safety_violations_count": float(np.sum(margin < -1e-6)),
        "rms_acc_mps2": float(np.sqrt(np.mean(ego[:, 2] ** 2))),
        "rms_jerk_mps3": float(np.sqrt(np.mean(jerks**2))) if jerks.size else 0.0,
        "jerk_variation_mps3": float(np.std(jerk_diff)),
        "velocity_rmse_mps": float(np.sqrt(np.mean(vel_err**2))),
        "mean_control_effort_j2": float(np.mean(jerks**2)) if jerks.size else 0.0,
        "mean_time_headway_s": float(np.mean(headway)),
        "mean_speed_ratio_to_ref": float(np.mean(ego[:, 1]) / max(v_ref, 1e-6)),
        "simulation_duration_s": float(dt * (ego.shape[0] - 1)),
    }


def trajectory_array_to_dataframe(traj: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(traj, columns=TRAJECTORY_COLUMNS)


def run_following_experiment(
    controller_name: str,
    weights: MPCWeights,
    safety: SafetyConfig,
    config: FollowingScenarioConfig,
    adaptive_risk: AdaptiveRiskConfig | None = None,
) -> dict[str, np.ndarray | dict[str, float]]:
    LOGGER.info(
        "Running following experiment: controller=%s, dt=%.3f, horizon=%d, steps=%d",
        controller_name,
        config.dt,
        config.horizon,
        config.sim_steps,
    )
    model = LongitudinalJerkModel(dt=config.dt, limits=config.limits)

    if controller_name == "baseline_mpc":
        controller = BaselineLongitudinalMPC(model=model, horizon=config.horizon, weights=weights, safety=safety)
    elif controller_name == "two_scenario_scmpc":
        controller = TwoScenarioSCMPC(model=model, horizon=config.horizon, weights=weights, safety=safety)
    elif controller_name == "adaptive_two_scenario_scmpc":
        controller = AdaptiveRiskWeightedSCMPC(
            model=model,
            horizon=config.horizon,
            weights=weights,
            safety=safety,
            risk=adaptive_risk if adaptive_risk is not None else AdaptiveRiskConfig(),
        )
    else:
        raise ValueError(f"Unknown controller_name: {controller_name}")

    x_ego = np.array(config.ego_x0, dtype=float)
    p_lead, v_lead, a_lead = [float(x) for x in config.lead_x0]

    hist_ego = [x_ego.copy()]
    hist_lead = [np.array([p_lead, v_lead, a_lead], dtype=float)]
    hist_u: list[float] = []
    hist_worst_weight: list[float] = []
    infeasible_steps = 0

    for k in range(config.sim_steps):
        t = k * config.dt
        p_a, p_b = predict_lead_scenarios(
            p0=p_lead,
            v0=v_lead,
            dt=config.dt,
            horizon=config.horizon,
            lead_worst_decel=safety.lead_worst_decel,
        )

        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                if controller_name == "baseline_mpc":
                    sol = controller.solve(x0=x_ego, v_ref=config.v_ref, p_lead_a=p_a)
                    hist_worst_weight.append(np.nan)
                elif controller_name == "adaptive_two_scenario_scmpc":
                    sol = controller.solve(x0=x_ego, v_ref=config.v_ref, p_lead_a=p_a, p_lead_b=p_b)
                    hist_worst_weight.append(float(sol["worst_case_weight"]))
                else:
                    sol = controller.solve(x0=x_ego, v_ref=config.v_ref, p_lead_a=p_a, p_lead_b=p_b)
                    hist_worst_weight.append(np.nan)
            u = float(sol["jerk"])
        except Exception as exc:
            u = model.limits.j_min
            infeasible_steps += 1
            hist_worst_weight.append(np.nan)
            LOGGER.warning(
                "Controller solve failed at step=%d time=%.3f (%s); applying jerk fallback.",
                k,
                t,
                exc,
            )

        x_ego = model.step(x_ego, u, clip_input=True)
        x_ego = model.clip_state(x_ego)

        a_lead = config.lead_true_decel if t >= config.brake_start_s else 0.0
        p_lead, v_lead = _update_lead_state(p_lead, v_lead, a_lead, config.dt)

        hist_ego.append(x_ego.copy())
        hist_lead.append(np.array([p_lead, v_lead, a_lead], dtype=float))
        hist_u.append(u)
        if (k + 1) % 20 == 0:
            LOGGER.debug(
                "Progress step=%d/%d gap=%.3f ego_v=%.3f lead_v=%.3f jerk=%.3f",
                k + 1,
                config.sim_steps,
                p_lead - x_ego[0],
                x_ego[1],
                v_lead,
                u,
            )

    ego = np.array(hist_ego, dtype=float)
    lead = np.array(hist_lead, dtype=float)
    jerks = np.array(hist_u, dtype=float)

    metrics = compute_following_metrics(ego=ego, lead=lead, jerks=jerks, safety=safety, v_ref=config.v_ref, dt=config.dt)
    metrics["infeasible_fallback_steps"] = float(infeasible_steps)

    gap = lead[:, 0] - ego[:, 0]
    req = safety.tau * ego[:, 1] + safety.d0
    margin = gap - req
    jerk_aligned = np.concatenate([[np.nan], jerks])
    weight_aligned = np.concatenate([[np.nan], np.asarray(hist_worst_weight, dtype=float)])
    t_vec = np.arange(ego.shape[0], dtype=float) * config.dt

    traj = np.column_stack(
        [
            t_vec,
            ego[:, 0],
            ego[:, 1],
            ego[:, 2],
            lead[:, 0],
            lead[:, 1],
            lead[:, 2],
            gap,
            req,
            margin,
            jerk_aligned,
            weight_aligned,
        ]
    )

    LOGGER.info(
        "Experiment complete: controller=%s min_gap=%.3f min_margin=%.3f infeasible_steps=%d",
        controller_name,
        float(np.min(gap)),
        float(np.min(margin)),
        infeasible_steps,
    )
    return {"trajectory": traj, "metrics": metrics}
