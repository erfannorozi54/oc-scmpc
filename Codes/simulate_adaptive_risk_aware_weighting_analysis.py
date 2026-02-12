#!/usr/bin/env python3
"""Task 4 analysis: fixed-weight SCMPC vs adaptive-risk-weighted SCMPC."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.scmpc_longitudinal.following_experiments import (
    FollowingScenarioConfig,
    run_following_experiment,
    trajectory_array_to_dataframe,
)
from src.scmpc_longitudinal.logging_utils import configure_project_logging, get_logger
from src.scmpc_longitudinal.two_scenario_scmpc import AdaptiveRiskConfig, MPCWeights, SafetyConfig


def _controller_label(name: str) -> str:
    if name == "two_scenario_scmpc":
        return "Fixed-Weight Two-Scenario SCMPC"
    if name == "adaptive_two_scenario_scmpc":
        return "Adaptive-Weight Two-Scenario SCMPC"
    return name


def _save_timeseries_plot(traj_fixed: pd.DataFrame, traj_adapt: pd.DataFrame, out_file: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(10, 13), sharex=True)

    t_fixed = traj_fixed["time_s"].to_numpy()
    t_adapt = traj_adapt["time_s"].to_numpy()

    axes[0].plot(t_fixed, traj_fixed["gap_m"], label="Fixed gap")
    axes[0].plot(t_fixed, traj_fixed["required_gap_m"], linestyle="--", label="Fixed required gap")
    axes[0].plot(t_adapt, traj_adapt["gap_m"], label="Adaptive gap")
    axes[0].plot(t_adapt, traj_adapt["required_gap_m"], linestyle="--", label="Adaptive required gap")
    axes[1].plot(t_fixed, traj_fixed["ego_velocity_mps"], label="Fixed ego velocity")
    axes[1].plot(t_adapt, traj_adapt["ego_velocity_mps"], label="Adaptive ego velocity")
    axes[2].plot(t_fixed, traj_fixed["ego_acceleration_mps2"], label="Fixed ego acceleration")
    axes[2].plot(t_adapt, traj_adapt["ego_acceleration_mps2"], label="Adaptive ego acceleration")
    axes[3].plot(t_fixed, traj_fixed["jerk_mps3"], label="Fixed jerk")
    axes[3].plot(t_adapt, traj_adapt["jerk_mps3"], label="Adaptive jerk")
    axes[4].plot(t_adapt, traj_adapt["worst_case_weight"], label="Adaptive worst-case weight")

    axes[0].set_ylabel("Distance [m]")
    axes[1].set_ylabel("Velocity [m/s]")
    axes[2].set_ylabel("Acceleration [m/s^2]")
    axes[3].set_ylabel("Jerk [m/s^3]")
    axes[4].set_ylabel("Weight [-]")
    axes[4].set_xlabel("Time [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def _save_metric_plot(df: pd.DataFrame, out_file: Path) -> None:
    metrics = [
        "min_safety_margin_m",
        "safety_violations_count",
        "rms_jerk_mps3",
        "mean_control_effort_j2",
    ]
    titles = [
        "Min Safety Margin [m]",
        "Safety Violations [count]",
        "RMS Jerk [m/s^3]",
        "Mean Control Effort (j^2)",
    ]
    labels = [_controller_label(c) for c in df["controller"]]
    values = [df[m].to_numpy() for m in metrics]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.flatten()
    x = np.arange(len(labels))
    for i, (title, vals) in enumerate(zip(titles, values, strict=True)):
        axes[i].bar(x, vals, width=0.55)
        axes[i].set_xticks(x, labels, rotation=15)
        axes[i].set_title(title)
        axes[i].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def _build_comparison(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "min_safety_margin_m",
        "safety_violations_count",
        "rms_acc_mps2",
        "rms_jerk_mps3",
        "jerk_variation_mps3",
        "velocity_rmse_mps",
        "mean_control_effort_j2",
        "mean_time_headway_s",
        "mean_speed_ratio_to_ref",
        "infeasible_fallback_steps",
    ]
    piv = df.set_index("controller")[metric_cols]
    comp = pd.DataFrame(index=[0])
    for m in metric_cols:
        comp[f"fixed_{m}"] = [float(piv.loc["two_scenario_scmpc", m])]
        comp[f"adaptive_{m}"] = [float(piv.loc["adaptive_two_scenario_scmpc", m])]
        comp[f"delta_adaptive_minus_fixed_{m}"] = [
            float(piv.loc["adaptive_two_scenario_scmpc", m] - piv.loc["two_scenario_scmpc", m])
        ]
    return comp


def main() -> None:
    results_dir = Path("Codes/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_project_logging(log_file=results_dir / "adaptive_risk_weighting_analysis.log")
    logger = get_logger(__name__)

    config = FollowingScenarioConfig()
    safety = SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0)
    weights = MPCWeights(q_v=1.0, q_a=0.35, q_j=0.2, q_terminal_v=2.5, q_worst_u=1e-3)
    adaptive_risk = AdaptiveRiskConfig(
        min_worst_case_weight=0.15,
        max_worst_case_weight=0.95,
        critical_headway_s=1.0,
        safe_headway_s=2.2,
        critical_margin_m=1.5,
        safe_margin_m=10.0,
        smoothing=0.35,
    )

    controllers = ["two_scenario_scmpc", "adaptive_two_scenario_scmpc"]
    rows: list[dict[str, float | str]] = []
    trajectories: dict[str, pd.DataFrame] = {}

    logger.info("Starting adaptive risk-aware weighting analysis.")
    for controller_name in controllers:
        logger.info("Running controller '%s'.", controller_name)
        res = run_following_experiment(
            controller_name=controller_name,
            weights=weights,
            safety=safety,
            config=config,
            adaptive_risk=adaptive_risk,
        )

        traj_df = trajectory_array_to_dataframe(np.asarray(res["trajectory"], dtype=float))
        met = dict(res["metrics"])
        row: dict[str, float | str] = {
            "controller": controller_name,
            "controller_label": _controller_label(controller_name),
            "q_v": weights.q_v,
            "q_a": weights.q_a,
            "q_j": weights.q_j,
            "q_terminal_v": weights.q_terminal_v,
            "q_worst_u": weights.q_worst_u,
        }
        row.update(met)
        if controller_name == "adaptive_two_scenario_scmpc":
            w_series = traj_df["worst_case_weight"].dropna()
            row["worst_case_weight_mean"] = float(w_series.mean()) if not w_series.empty else np.nan
            row["worst_case_weight_min"] = float(w_series.min()) if not w_series.empty else np.nan
            row["worst_case_weight_max"] = float(w_series.max()) if not w_series.empty else np.nan
        rows.append(row)
        trajectories[controller_name] = traj_df

        traj_file = results_dir / f"adaptive_risk_weighting_trajectory_{controller_name}.csv"
        traj_df.to_csv(traj_file, index=False)

    metrics_df = pd.DataFrame(rows)
    metrics_file = results_dir / "adaptive_risk_weighting_metrics.csv"
    metrics_df.to_csv(metrics_file, index=False)

    comparison_df = _build_comparison(metrics_df)
    comparison_file = results_dir / "adaptive_risk_weighting_comparison.csv"
    comparison_df.to_csv(comparison_file, index=False)

    timeseries_plot = results_dir / "adaptive_risk_weighting_timeseries.png"
    metric_plot = results_dir / "adaptive_risk_weighting_metric_bars.png"
    _save_timeseries_plot(
        trajectories["two_scenario_scmpc"],
        trajectories["adaptive_two_scenario_scmpc"],
        timeseries_plot,
    )
    _save_metric_plot(metrics_df, metric_plot)

    row = comparison_df.iloc[0]
    summary_lines = [
        "Adaptive Risk-Aware Scenario Weighting Analysis",
        "Controllers: Fixed-Weight SCMPC vs Adaptive-Weight SCMPC",
        f"Sampling time (dt): {config.dt}",
        f"Prediction horizon: {config.horizon}",
        f"Simulation steps: {config.sim_steps}",
        "",
        "Adaptive minus fixed deltas:",
        f"- min_safety_margin [m] = {row['delta_adaptive_minus_fixed_min_safety_margin_m']:.6f}",
        f"- safety_violations [count] = {row['delta_adaptive_minus_fixed_safety_violations_count']:.6f}",
        f"- rms_jerk [m/s^3] = {row['delta_adaptive_minus_fixed_rms_jerk_mps3']:.6f}",
        f"- mean_control_effort_j2 = {row['delta_adaptive_minus_fixed_mean_control_effort_j2']:.6f}",
        f"- velocity_rmse [m/s] = {row['delta_adaptive_minus_fixed_velocity_rmse_mps']:.6f}",
        "",
        f"Saved metrics table: {metrics_file}",
        f"Saved comparison table: {comparison_file}",
        f"Saved timeseries plot: {timeseries_plot}",
        f"Saved bar plot: {metric_plot}",
    ]

    summary_file = results_dir / "adaptive_risk_weighting_summary.txt"
    summary_file.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    logger.info("Adaptive risk-aware weighting analysis complete.")
    logger.info("Saved metrics: %s", metrics_file)
    logger.info("Saved comparison: %s", comparison_file)
    logger.info("Saved summary: %s", summary_file)
    logger.info("Saved plot: %s", timeseries_plot)
    logger.info("Saved plot: %s", metric_plot)


if __name__ == "__main__":
    main()
