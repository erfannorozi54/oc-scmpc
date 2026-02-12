"""Longitudinal jerk model for the ego vehicle.

Based on ECC 2024 MainRef Eq. (13)/(14), restricted to longitudinal states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logging_utils import get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class LongitudinalLimits:
    """Bounds for longitudinal motion and control."""

    v_min: float = 0.0
    v_max: float = 40.0
    a_min: float = -5.0
    a_max: float = 3.0
    j_min: float = -6.0
    j_max: float = 3.0


@dataclass(frozen=True)
class LongitudinalJerkModel:
    """Discrete-time longitudinal dynamics with jerk as control input.

    State x = [p, v, a]^T.
    Input u = j.
    """

    dt: float
    limits: LongitudinalLimits = LongitudinalLimits()

    def __post_init__(self) -> None:
        if self.dt <= 0:
            LOGGER.error("Invalid sampling time provided: dt=%s", self.dt)
            raise ValueError("dt must be positive")

    @property
    def A(self) -> np.ndarray:
        dt = self.dt
        return np.array(
            [
                [1.0, dt, 0.5 * dt**2],
                [0.0, 1.0, dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @property
    def B(self) -> np.ndarray:
        dt = self.dt
        return np.array([[dt**3 / 6.0], [0.5 * dt**2], [dt]], dtype=float)

    def clip_jerk(self, jerk: float) -> float:
        clipped = float(np.clip(jerk, self.limits.j_min, self.limits.j_max))
        if clipped != float(jerk):
            LOGGER.debug("Jerk clipped from %.4f to %.4f", float(jerk), clipped)
        return clipped

    def is_state_within_limits(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        x = np.asarray(x, dtype=float).reshape(3)
        _, v, a = x
        return (
            self.limits.v_min - tol <= v <= self.limits.v_max + tol
            and self.limits.a_min - tol <= a <= self.limits.a_max + tol
        )

    def clip_state(self, x: np.ndarray) -> np.ndarray:
        """Project state onto velocity/acceleration bounds (position unchanged)."""

        x = np.asarray(x, dtype=float).reshape(3).copy()
        v_raw = float(x[1])
        a_raw = float(x[2])
        x[1] = float(np.clip(x[1], self.limits.v_min, self.limits.v_max))
        x[2] = float(np.clip(x[2], self.limits.a_min, self.limits.a_max))
        if x[1] != v_raw or x[2] != a_raw:
            LOGGER.debug(
                "State clipped: velocity %.4f->%.4f, acceleration %.4f->%.4f",
                v_raw,
                float(x[1]),
                a_raw,
                float(x[2]),
            )
        return x

    def step(self, x: np.ndarray, jerk: float, clip_input: bool = True) -> np.ndarray:
        """Propagate one step using x_{k+1} = A x_k + B j_k."""

        x = np.asarray(x, dtype=float).reshape(3)
        j = self.clip_jerk(jerk) if clip_input else float(jerk)
        x_next = self.A @ x + self.B[:, 0] * j
        return x_next

    def rollout(
        self,
        x0: np.ndarray,
        jerks: np.ndarray,
        clip_input: bool = True,
    ) -> np.ndarray:
        """Roll out trajectory for a jerk sequence.

        Returns array with shape (N+1, 3), including x0.
        """

        jerks = np.asarray(jerks, dtype=float).reshape(-1)
        traj = np.zeros((jerks.size + 1, 3), dtype=float)
        traj[0] = np.asarray(x0, dtype=float).reshape(3)

        for k, j in enumerate(jerks, start=1):
            traj[k] = self.step(traj[k - 1], float(j), clip_input=clip_input)

        return traj

    def violations(self, traj: np.ndarray, jerks: np.ndarray, tol: float = 1e-9) -> dict[str, int]:
        """Count violations of velocity/acceleration/jerk limits."""

        traj = np.asarray(traj, dtype=float)
        jerks = np.asarray(jerks, dtype=float).reshape(-1)

        v = traj[:, 1]
        a = traj[:, 2]
        j = jerks

        return {
            "v": int(np.sum((v < self.limits.v_min - tol) | (v > self.limits.v_max + tol))),
            "a": int(np.sum((a < self.limits.a_min - tol) | (a > self.limits.a_max + tol))),
            "j": int(np.sum((j < self.limits.j_min - tol) | (j > self.limits.j_max + tol))),
        }
