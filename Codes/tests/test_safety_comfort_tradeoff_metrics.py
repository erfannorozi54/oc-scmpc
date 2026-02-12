from __future__ import annotations

import numpy as np

from src.scmpc_longitudinal.following_experiments import (
    TRAJECTORY_COLUMNS,
    compute_following_metrics,
    trajectory_array_to_dataframe,
)
from src.scmpc_longitudinal.two_scenario_scmpc import SafetyConfig


def test_compute_following_metrics_shapes_and_signals() -> None:
    safety = SafetyConfig(tau=1.2, d0=7.0, lead_worst_decel=-6.0)

    ego = np.array(
        [
            [0.0, 20.0, 0.0],
            [4.0, 20.0, 0.2],
            [8.1, 20.3, 0.1],
            [12.3, 20.5, -0.1],
        ],
        dtype=float,
    )
    lead = np.array(
        [
            [35.0, 21.0, 0.0],
            [39.2, 20.8, -0.4],
            [43.2, 20.5, -0.4],
            [47.1, 20.2, -0.4],
        ],
        dtype=float,
    )
    jerks = np.array([0.5, -0.3, 0.1], dtype=float)

    m = compute_following_metrics(ego=ego, lead=lead, jerks=jerks, safety=safety, v_ref=22.0, dt=0.2)

    assert m["min_gap_m"] > 0.0
    assert m["mean_control_effort_j2"] >= 0.0
    assert m["rms_jerk_mps3"] >= 0.0
    assert m["rms_acc_mps2"] >= 0.0
    assert np.isclose(m["simulation_duration_s"], 0.6)


def test_trajectory_array_to_dataframe_columns() -> None:
    traj = np.zeros((3, len(TRAJECTORY_COLUMNS)), dtype=float)
    df = trajectory_array_to_dataframe(traj)
    assert list(df.columns) == TRAJECTORY_COLUMNS
    assert df.shape == (3, len(TRAJECTORY_COLUMNS))
