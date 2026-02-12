#!/usr/bin/env python3
"""Receding-horizon two-scenario SCMPC simulation for longitudinal following."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.scmpc_longitudinal import (
    FollowingScenarioConfig,
    configure_project_logging,
    get_logger,
    run_following_experiment,
    trajectory_array_to_dataframe,
)
from src.scmpc_longitudinal.two_scenario_scmpc import MPCWeights, SafetyConfig


def main() -> None:
    results_dir = Path("Codes/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_project_logging(log_file=results_dir / "two_scenario_scmpc_following.log")
    logger = get_logger(__name__)

    config = FollowingScenarioConfig()
    safety = SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0)
    weights = MPCWeights(q_v=1.0, q_a=0.35, q_j=0.2, q_terminal_v=2.5, q_worst_u=1e-3)

    logger.info("Starting two-scenario SCMPC following simulation.")
    result = run_following_experiment(
        controller_name="two_scenario_scmpc",
        weights=weights,
        safety=safety,
        config=config,
    )
    traj_df = trajectory_array_to_dataframe(np.asarray(result["trajectory"], dtype=float))
    metrics = result["metrics"]

    ego = traj_df[["ego_position_m", "ego_velocity_mps", "ego_acceleration_mps2"]].to_numpy()
    lead = traj_df[["lead_position_m", "lead_velocity_mps", "lead_acceleration_mps2"]].to_numpy()
    jerks = traj_df["jerk_mps3"].dropna().to_numpy()
    gap = traj_df["gap_m"].to_numpy()
    safe_req = traj_df["required_gap_m"].to_numpy()
    safety_margin = traj_df["safety_margin_m"].to_numpy()

    summary_file = results_dir / "two_scenario_scmpc_following_summary.txt"
    ego_file = results_dir / "two_scenario_scmpc_following_ego_trajectory.csv"
    lead_file = results_dir / "two_scenario_scmpc_following_lead_trajectory.csv"
    jerk_file = results_dir / "two_scenario_scmpc_following_jerk_sequence.csv"

    np.savetxt(ego_file, ego, delimiter=",", header="position_m,velocity_mps,acceleration_mps2", comments="")
    np.savetxt(lead_file, lead, delimiter=",", header="position_m,velocity_mps,acceleration_mps2", comments="")
    np.savetxt(jerk_file, jerks.reshape(-1, 1), delimiter=",", header="jerk_mps3", comments="")

    logger.info("Two-scenario SCMPC following demo")
    logger.info("dt=%.2fs, horizon=%d, steps=%d", config.dt, config.horizon, config.sim_steps)
    logger.info("Final ego state [p,v,a]=%s", np.round(ego[-1], 4).tolist())
    logger.info("Final lead state [p,v,a]=%s", np.round(lead[-1], 4).tolist())
    logger.info("Min true distance gap=%.3f m", float(gap.min()))
    logger.info("Min nominal required gap=tau*v+d0 => %.3f m", float(safe_req.min()))
    logger.info("Safety margin min(gap-safe_req)=%.3f m", float(safety_margin.min()))
    logger.info("Infeasible fallback steps=%d", int(metrics["infeasible_fallback_steps"]))
    logger.info("Control effort mean(j^2)=%.4f", float(np.mean(jerks**2)))
    logger.info("Saved ego trajectory: %s", ego_file)
    logger.info("Saved lead trajectory: %s", lead_file)
    logger.info("Saved jerk sequence: %s", jerk_file)
    logger.info("Saved summary: %s", summary_file)

    summary_file.write_text(
        "\n".join(
            [
                "Simplified Two-Scenario SCMPC",
                f"Sampling time (dt): {config.dt}",
                f"Prediction horizon: {config.horizon}",
                f"Simulation steps: {config.sim_steps}",
                f"Final ego state [p,v,a]: {np.round(ego[-1], 6).tolist()}",
                f"Final lead state [p,v,a]: {np.round(lead[-1], 6).tolist()}",
                f"Min gap [m]: {float(gap.min()):.6f}",
                f"Min required gap [m]: {float(safe_req.min()):.6f}",
                f"Min safety margin [m]: {float(safety_margin.min()):.6f}",
                f"Infeasible fallback steps: {int(metrics['infeasible_fallback_steps'])}",
                f"Mean jerk^2: {float(np.mean(jerks**2)):.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
