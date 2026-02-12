#!/usr/bin/env python3
"""Task 3 analysis: baseline MPC vs SCMPC safety-comfort trade-off."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.scmpc_longitudinal.following_experiments import (
    FollowingScenarioConfig,
    trajectory_array_to_dataframe,
    run_following_experiment,
)
from src.scmpc_longitudinal.logging_utils import configure_project_logging, get_logger
from src.scmpc_longitudinal.two_scenario_scmpc import MPCWeights, SafetyConfig


def _make_weight_profiles() -> dict[str, MPCWeights]:
    return {
        "balanced": MPCWeights(q_v=1.0, q_a=0.35, q_j=0.20, q_terminal_v=2.5, q_worst_u=1e-3),
        "comfort_priority": MPCWeights(q_v=0.8, q_a=0.8, q_j=0.6, q_terminal_v=2.0, q_worst_u=1e-3),
        "tracking_priority": MPCWeights(q_v=2.2, q_a=0.2, q_j=0.08, q_terminal_v=4.0, q_worst_u=1e-3),
    }


def _controller_label(name: str) -> str:
    if name == "baseline_mpc":
        return "Baseline MPC"
    if name == "two_scenario_scmpc":
        return "Two-Scenario SCMPC"
    return name


def _save_timeseries_plot(traj_base: pd.DataFrame, traj_scmpc: pd.DataFrame, out_file: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)

    for traj, label in [(traj_base, "Baseline MPC"), (traj_scmpc, "Two-Scenario SCMPC")]:
        t = traj["time_s"].to_numpy()
        axes[0].plot(t, traj["gap_m"], label=f"{label} gap")
        axes[0].plot(t, traj["required_gap_m"], linestyle="--", label=f"{label} required gap")
        axes[1].plot(t, traj["ego_velocity_mps"], label=f"{label} ego velocity")
        axes[2].plot(t, traj["ego_acceleration_mps2"], label=f"{label} ego acceleration")
        axes[3].plot(t, traj["jerk_mps3"], label=f"{label} jerk")

    axes[0].set_ylabel("Distance [m]")
    axes[1].set_ylabel("Velocity [m/s]")
    axes[2].set_ylabel("Acceleration [m/s^2]")
    axes[3].set_ylabel("Jerk [m/s^3]")
    axes[3].set_xlabel("Time [s]")
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)
    axes[2].grid(True, alpha=0.3)
    axes[3].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    axes[1].legend(loc="best", fontsize=8)
    axes[2].legend(loc="best", fontsize=8)
    axes[3].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def _save_metric_bar_plot(df: pd.DataFrame, out_file: Path) -> None:
    metrics = ["min_safety_margin_m", "rms_jerk_mps3", "mean_control_effort_j2"]
    titles = ["Minimum Safety Margin [m]", "RMS Jerk [m/s^3]", "Mean Control Effort (j^2)"]
    profiles = list(df["weight_profile"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(len(profiles))
    w = 0.35

    for i, (metric, title) in enumerate(zip(metrics, titles, strict=True)):
        sub = df.pivot(index="weight_profile", columns="controller", values=metric).reindex(profiles)
        axes[i].bar(x - w / 2, sub["baseline_mpc"].values, width=w, label="Baseline MPC")
        axes[i].bar(x + w / 2, sub["two_scenario_scmpc"].values, width=w, label="Two-Scenario SCMPC")
        axes[i].set_xticks(x, profiles, rotation=20)
        axes[i].set_title(title)
        axes[i].grid(True, axis="y", alpha=0.3)

    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def _build_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["weight_profile", "controller"]
    metric_cols = [
        "min_safety_margin_m",
        "safety_violations_count",
        "rms_jerk_mps3",
        "jerk_variation_mps3",
        "velocity_rmse_mps",
        "mean_control_effort_j2",
        "mean_time_headway_s",
        "mean_speed_ratio_to_ref",
    ]
    piv = df[key_cols + metric_cols].pivot(index="weight_profile", columns="controller")
    comp = pd.DataFrame(index=piv.index)
    for col in metric_cols:
        comp[f"baseline_{col}"] = piv[(col, "baseline_mpc")]
        comp[f"scmpc_{col}"] = piv[(col, "two_scenario_scmpc")]
        comp[f"delta_{col}_scmpc_minus_baseline"] = (
            comp[f"scmpc_{col}"] - comp[f"baseline_{col}"]
        )
    return comp.reset_index()


def main() -> None:
    results_dir = Path("Codes/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_project_logging(log_file=results_dir / "safety_comfort_tradeoff_analysis.log")
    logger = get_logger(__name__)

    config = FollowingScenarioConfig()
    safety = SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0)
    profiles = _make_weight_profiles()
    controllers = ["baseline_mpc", "two_scenario_scmpc"]

    rows: list[dict[str, float | str]] = []
    trajectories: dict[tuple[str, str], pd.DataFrame] = {}

    logger.info("Starting safety-comfort trade-off analysis.")
    for profile_name, weights in profiles.items():
        logger.info(
            "Evaluating weight profile '%s' (q_v=%.3f, q_a=%.3f, q_j=%.3f).",
            profile_name,
            weights.q_v,
            weights.q_a,
            weights.q_j,
        )
        for controller_name in controllers:
            logger.info("Running controller '%s' for profile '%s'.", controller_name, profile_name)
            res = run_following_experiment(
                controller_name=controller_name, weights=weights, safety=safety, config=config
            )
            traj_df = trajectory_array_to_dataframe(np.asarray(res["trajectory"], dtype=float))
            met = dict(res["metrics"])

            row: dict[str, float | str] = {
                "weight_profile": profile_name,
                "controller": controller_name,
                "controller_label": _controller_label(controller_name),
                "q_v": weights.q_v,
                "q_a": weights.q_a,
                "q_j": weights.q_j,
                "q_terminal_v": weights.q_terminal_v,
            }
            row.update(met)
            rows.append(row)
            trajectories[(profile_name, controller_name)] = traj_df

            traj_file = results_dir / f"safety_comfort_tradeoff_trajectory_{profile_name}_{controller_name}.csv"
            traj_df.to_csv(traj_file, index=False)

    df = pd.DataFrame(rows)
    metrics_file = results_dir / "safety_comfort_tradeoff_metrics.csv"
    df.to_csv(metrics_file, index=False)
    comparison_df = _build_comparison_table(df)
    comparison_file = results_dir / "safety_comfort_tradeoff_comparison.csv"
    comparison_df.to_csv(comparison_file, index=False)

    balanced_base = trajectories[("balanced", "baseline_mpc")]
    balanced_scmpc = trajectories[("balanced", "two_scenario_scmpc")]
    timeseries_plot = results_dir / "safety_comfort_tradeoff_balanced_timeseries.png"
    bars_plot = results_dir / "safety_comfort_tradeoff_metric_bars.png"
    _save_timeseries_plot(balanced_base, balanced_scmpc, timeseries_plot)
    _save_metric_bar_plot(df, bars_plot)

    summary_lines = [
        "Safety vs Comfort Trade-off Analysis",
        "Controllers: Baseline MPC vs Two-Scenario SCMPC",
        f"Sampling time (dt): {config.dt}",
        f"Prediction horizon: {config.horizon}",
        f"Simulation steps: {config.sim_steps}",
        "",
        "Per-profile SCMPC minus Baseline deltas:",
    ]

    for profile_name in profiles:
        row = comparison_df.loc[comparison_df["weight_profile"] == profile_name].iloc[0]
        delta_margin = float(row["delta_min_safety_margin_m_scmpc_minus_baseline"])
        delta_jerk = float(row["delta_rms_jerk_mps3_scmpc_minus_baseline"])
        delta_tracking = float(row["delta_velocity_rmse_mps_scmpc_minus_baseline"])
        delta_effort = float(row["delta_mean_control_effort_j2_scmpc_minus_baseline"])
        summary_lines += [
            f"- {profile_name}:",
            f"  delta min_safety_margin [m] = {delta_margin:.6f}",
            f"  delta rms_jerk [m/s^3] = {delta_jerk:.6f}",
            f"  delta velocity_rmse [m/s] = {delta_tracking:.6f}",
            f"  delta mean_control_effort_j2 = {delta_effort:.6f}",
        ]

    summary_lines += [
        "",
        f"Saved metrics table: {metrics_file}",
        f"Saved comparison table: {comparison_file}",
        f"Saved timeseries plot: {timeseries_plot}",
        f"Saved bar plot: {bars_plot}",
    ]

    summary_file = results_dir / "safety_comfort_tradeoff_summary.txt"
    summary_file.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    logger.info("Safety vs comfort trade-off analysis complete.")
    logger.info("Saved metrics: %s", metrics_file)
    logger.info("Saved comparison: %s", comparison_file)
    logger.info("Saved summary: %s", summary_file)
    logger.info("Saved plot: %s", timeseries_plot)
    logger.info("Saved plot: %s", bars_plot)


if __name__ == "__main__":
    main()
