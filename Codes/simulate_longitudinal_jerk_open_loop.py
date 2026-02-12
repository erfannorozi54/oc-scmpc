#!/usr/bin/env python3
"""Open-loop simulation for the longitudinal jerk vehicle model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.scmpc_longitudinal import (
    LongitudinalJerkModel,
    LongitudinalLimits,
    configure_project_logging,
    get_logger,
)


def main() -> None:
    results_dir = Path("Codes/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    configure_project_logging(log_file=results_dir / "longitudinal_jerk_open_loop.log")
    logger = get_logger(__name__)

    dt = 0.2
    model = LongitudinalJerkModel(
        dt=dt,
        limits=LongitudinalLimits(v_min=0.0, v_max=33.0, a_min=-4.0, a_max=2.5, j_min=-3.0, j_max=2.0),
    )

    # Initial state: p [m], v [m/s], a [m/s^2]
    x0 = np.array([0.0, 22.0, 0.0])

    # Smooth accelerate, cruise, and brake profile.
    jerks = np.r_[np.full(10, 1.0), np.zeros(10), np.full(12, -1.5)]

    logger.info("Starting open-loop longitudinal jerk simulation with %d control steps.", jerks.size)
    traj = model.rollout(x0, jerks, clip_input=True)
    violations = model.violations(traj, jerks)
    summary_file = results_dir / "longitudinal_jerk_open_loop_summary.txt"
    trajectory_file = results_dir / "longitudinal_jerk_open_loop_trajectory.csv"

    np.savetxt(
        trajectory_file,
        traj,
        delimiter=",",
        header="position_m,velocity_mps,acceleration_mps2",
        comments="",
    )

    logger.info("Longitudinal jerk model open-loop demo")
    logger.info("dt = %.2f s, horizon steps = %d", dt, jerks.size)
    logger.info("Final state [p, v, a] = %s", np.round(traj[-1], 4).tolist())
    logger.info("Limit violations = %s", violations)
    logger.info("Saved trajectory: %s", trajectory_file)
    logger.info("Saved summary: %s", summary_file)

    summary_file.write_text(
        "\n".join(
            [
                "Longitudinal Vehicle Modeling",
                f"Sampling time (dt): {dt}",
                f"Horizon steps: {jerks.size}",
                f"Final state [p,v,a]: {np.round(traj[-1], 6).tolist()}",
                f"Violations: {violations}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
