"""Simplified two-scenario longitudinal SCMPC and baseline MPC."""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from .logging_utils import get_logger
from .longitudinal_vehicle_model import LongitudinalJerkModel

LOGGER = get_logger(__name__)

_SOLVER_OPTIONS = {
    "qpsol": "qpoases",
    "verbose": False,
    "print_header": False,
    "print_iteration": False,
    "print_status": False,
    "print_in": False,
    "print_out": False,
    "print_time": False,
    "qpsol_options": {"printLevel": "none", "print_in": False, "print_out": False},
}


@dataclass(frozen=True)
class MPCWeights:
    q_v: float = 1.0
    q_a: float = 0.4
    q_j: float = 0.2
    q_terminal_v: float = 3.0
    q_worst_u: float = 1e-3


@dataclass(frozen=True)
class SafetyConfig:
    tau: float = 1.2
    d0: float = 7.0
    lead_worst_decel: float = -6.0


@dataclass(frozen=True)
class AdaptiveRiskConfig:
    min_worst_case_weight: float = 0.15
    max_worst_case_weight: float = 0.95
    critical_headway_s: float = 1.0
    safe_headway_s: float = 2.2
    critical_margin_m: float = 1.5
    safe_margin_m: float = 10.0
    smoothing: float = 0.35


def predict_lead_scenarios(
    p0: float,
    v0: float,
    dt: float,
    horizon: int,
    lead_worst_decel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the two required lead-vehicle scenarios.

    Scenario A: constant speed v0.
    Scenario B: maximum braking with acceleration = lead_worst_decel until standstill.
    """

    p_a = np.zeros(horizon + 1, dtype=float)
    p_b = np.zeros(horizon + 1, dtype=float)
    p_a[0] = p0
    p_b[0] = p0

    v_a = float(max(v0, 0.0))
    v_b = float(max(v0, 0.0))
    a_b = float(min(lead_worst_decel, 0.0))

    for k in range(horizon):
        p_a[k + 1] = p_a[k] + dt * v_a

        v_next = max(0.0, v_b + dt * a_b)
        # Integrate braking with saturation at standstill.
        if v_next > 0.0:
            p_b[k + 1] = p_b[k] + dt * v_b + 0.5 * dt**2 * a_b
        else:
            # Constant decel until stop within the step.
            t_stop = 0.0 if v_b <= 0.0 else min(dt, -v_b / a_b)
            p_b[k + 1] = p_b[k] + v_b * t_stop + 0.5 * a_b * t_stop**2
        v_b = v_next

    return p_a, p_b


def _build_safe_fallback_solution(
    model: LongitudinalJerkModel,
    x0: np.ndarray,
    horizon: int,
) -> dict[str, np.ndarray | float]:
    """Generate a dynamically consistent fail-safe horizon using max braking jerk."""

    j_safe = float(model.limits.j_min)
    u = np.full(int(horizon), j_safe, dtype=float)
    x = np.asarray(x0, dtype=float).reshape(3)
    x_hist = [x.copy()]
    for uk in u:
        x = model.step(x, float(uk), clip_input=True)
        x = model.clip_state(x)
        x_hist.append(x.copy())
    x_arr = np.array(x_hist, dtype=float)
    LOGGER.warning("Using fail-safe fallback solution with constant jerk %.3f", j_safe)
    return {"jerk": j_safe, "X": x_arr, "U": u, "Xw": x_arr.copy(), "Uw": u.copy()}


class BaselineLongitudinalMPC:
    """Single-scenario baseline MPC (Scenario A only)."""

    def __init__(
        self,
        model: LongitudinalJerkModel,
        horizon: int,
        weights: MPCWeights,
        safety: SafetyConfig,
    ) -> None:
        self.model = model
        self.horizon = int(horizon)
        self.weights = weights
        self.safety = safety
        self._solver, self._lbg, self._ubg, self._w0 = self._build_solver()

    def _build_solver(self) -> tuple[ca.Function, np.ndarray, np.ndarray, np.ndarray]:
        N = self.horizon
        A = self.model.A
        B = self.model.B[:, 0]
        lim = self.model.limits

        x0 = ca.MX.sym("x0", 3)
        v_ref = ca.MX.sym("v_ref")
        p_lead_a = ca.MX.sym("p_lead_a", N + 1)

        X = ca.MX.sym("X", 3, N + 1)
        U = ca.MX.sym("U", N)

        g = []
        lbg = []
        ubg = []

        g += [X[:, 0] - x0]
        lbg += [0.0, 0.0, 0.0]
        ubg += [0.0, 0.0, 0.0]

        for k in range(N):
            x_next = ca.mtimes(A, X[:, k]) + B * U[k]
            g += [X[:, k + 1] - x_next]
            lbg += [0.0, 0.0, 0.0]
            ubg += [0.0, 0.0, 0.0]

        for k in range(N + 1):
            v = X[1, k]
            a = X[2, k]
            gap = p_lead_a[k] - X[0, k]

            g += [v, a]
            lbg += [lim.v_min, lim.a_min]
            ubg += [lim.v_max, lim.a_max]

            g += [gap - (self.safety.tau * v + self.safety.d0)]
            lbg += [0.0]
            ubg += [ca.inf]

        for k in range(N):
            g += [U[k]]
            lbg += [lim.j_min]
            ubg += [lim.j_max]

        J = 0
        for k in range(N):
            v_err = X[1, k] - v_ref
            a = X[2, k]
            u = U[k]
            J += self.weights.q_v * v_err**2 + self.weights.q_a * a**2 + self.weights.q_j * u**2
        J += self.weights.q_terminal_v * (X[1, N] - v_ref) ** 2

        w = ca.vertcat(ca.reshape(X, -1, 1), U)
        nlp = {"x": w, "f": J, "g": ca.vertcat(*g), "p": ca.vertcat(x0, v_ref, p_lead_a)}

        solver = ca.nlpsol("baseline_mpc", "sqpmethod", nlp, _SOLVER_OPTIONS)

        return solver, np.array(lbg, dtype=float), np.array(ubg, dtype=float), np.zeros(int(w.shape[0]), dtype=float)

    def solve(self, x0: np.ndarray, v_ref: float, p_lead_a: np.ndarray) -> dict[str, np.ndarray | float]:
        N = self.horizon
        x0_clip = self.model.clip_state(np.asarray(x0, dtype=float).reshape(3))
        p = np.concatenate([x0_clip, np.array([float(v_ref)]), np.asarray(p_lead_a)])
        try:
            sol = self._solver(x0=self._w0, p=p, lbg=self._lbg, ubg=self._ubg)
        except Exception:
            self._w0 = np.zeros_like(self._w0)
            sol = self._solver(x0=self._w0, p=p, lbg=self._lbg, ubg=self._ubg)

        w_opt = np.array(sol["x"]).squeeze()
        self._w0 = w_opt

        nx = 3 * (N + 1)
        X = w_opt[:nx].reshape(3, N + 1)
        U = w_opt[nx:]

        return {"jerk": float(U[0]), "X": X.T, "U": U}


class TwoScenarioSCMPC:
    """SCMPC with exactly two lead scenarios and hard safety constraints."""

    def __init__(
        self,
        model: LongitudinalJerkModel,
        horizon: int,
        weights: MPCWeights,
        safety: SafetyConfig,
    ) -> None:
        self.model = model
        self.horizon = int(horizon)
        self.weights = weights
        self.safety = safety
        self._solver, self._lbg, self._ubg, self._w0 = self._build_solver()

    def _build_solver(self) -> tuple[ca.Function, np.ndarray, np.ndarray, np.ndarray]:
        N = self.horizon
        A = self.model.A
        B = self.model.B[:, 0]
        lim = self.model.limits

        x0 = ca.MX.sym("x0", 3)
        v_ref = ca.MX.sym("v_ref")
        p_lead_a = ca.MX.sym("p_lead_a", N + 1)
        p_lead_b = ca.MX.sym("p_lead_b", N + 1)

        X = ca.MX.sym("X", 3, N + 1)
        U = ca.MX.sym("U", N)
        Xw = ca.MX.sym("Xw", 3, N + 1)
        Uw = ca.MX.sym("Uw", N)

        g = []
        lbg = []
        ubg = []

        g += [X[:, 0] - x0, Xw[:, 0] - x0]
        lbg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ubg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        for k in range(N):
            x_next = ca.mtimes(A, X[:, k]) + B * U[k]
            xw_next = ca.mtimes(A, Xw[:, k]) + B * Uw[k]
            g += [X[:, k + 1] - x_next, Xw[:, k + 1] - xw_next]
            lbg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ubg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        for k in range(N + 1):
            v = X[1, k]
            a = X[2, k]
            vw = Xw[1, k]
            aw = Xw[2, k]

            gap_a = p_lead_a[k] - X[0, k]
            gap_b = p_lead_b[k] - Xw[0, k]

            g += [v, a, vw, aw]
            lbg += [lim.v_min, lim.a_min, lim.v_min, lim.a_min]
            ubg += [lim.v_max, lim.a_max, lim.v_max, lim.a_max]

            # Scenario A safety distance from proposal/MainRef.
            g += [gap_a - (self.safety.tau * v + self.safety.d0)]
            lbg += [0.0]
            ubg += [ca.inf]

            # Scenario B hard safety in worst-case (paper simplification uses d0 only).
            g += [gap_b - self.safety.d0]
            lbg += [0.0]
            ubg += [ca.inf]

        for k in range(N):
            g += [U[k], Uw[k]]
            lbg += [lim.j_min, lim.j_min]
            ubg += [lim.j_max, lim.j_max]

        # First control action must be identical (worst-case recursive safety logic).
        g += [U[0] - Uw[0]]
        lbg += [0.0]
        ubg += [0.0]

        J = 0
        for k in range(N):
            v_err = X[1, k] - v_ref
            a = X[2, k]
            u = U[k]
            J += self.weights.q_v * v_err**2 + self.weights.q_a * a**2 + self.weights.q_j * u**2
            J += self.weights.q_worst_u * (Uw[k] ** 2)

        J += self.weights.q_terminal_v * (X[1, N] - v_ref) ** 2

        w = ca.vertcat(ca.reshape(X, -1, 1), U, ca.reshape(Xw, -1, 1), Uw)
        nlp = {
            "x": w,
            "f": J,
            "g": ca.vertcat(*g),
            "p": ca.vertcat(x0, v_ref, p_lead_a, p_lead_b),
        }

        solver = ca.nlpsol("scmpc", "sqpmethod", nlp, _SOLVER_OPTIONS)

        return solver, np.array(lbg, dtype=float), np.array(ubg, dtype=float), np.zeros(int(w.shape[0]), dtype=float)

    def solve(
        self,
        x0: np.ndarray,
        v_ref: float,
        p_lead_a: np.ndarray,
        p_lead_b: np.ndarray,
    ) -> dict[str, np.ndarray | float]:
        N = self.horizon
        x0_clip = self.model.clip_state(np.asarray(x0, dtype=float).reshape(3))
        p = np.concatenate(
            [
                x0_clip,
                np.array([float(v_ref)]),
                np.asarray(p_lead_a, dtype=float).reshape(-1),
                np.asarray(p_lead_b, dtype=float).reshape(-1),
            ]
        )
        try:
            sol = self._solver(x0=self._w0, p=p, lbg=self._lbg, ubg=self._ubg)
            w_opt = np.array(sol["x"]).squeeze()
            self._w0 = w_opt
        except Exception as exc:
            # Receding-horizon safety fallback if solver is numerically infeasible.
            self._w0 = np.zeros_like(self._w0)
            LOGGER.warning("TwoScenarioSCMPC solver failed (%s); applying safe fallback.", exc)
            return _build_safe_fallback_solution(model=self.model, x0=x0_clip, horizon=N)

        nx = 3 * (N + 1)
        X = w_opt[:nx].reshape(3, N + 1)
        U = w_opt[nx : nx + N]
        Xw = w_opt[nx + N : nx + N + nx].reshape(3, N + 1)
        Uw = w_opt[nx + N + nx :]

        return {
            "jerk": float(U[0]),
            "X": X.T,
            "U": U,
            "Xw": Xw.T,
            "Uw": Uw,
        }


class AdaptiveRiskWeightedSCMPC:
    """Two-scenario SCMPC with adaptive Scenario-B objective weighting."""

    def __init__(
        self,
        model: LongitudinalJerkModel,
        horizon: int,
        weights: MPCWeights,
        safety: SafetyConfig,
        risk: AdaptiveRiskConfig,
    ) -> None:
        self.model = model
        self.horizon = int(horizon)
        self.weights = weights
        self.safety = safety
        self.risk = risk
        self._prev_weight = float(risk.min_worst_case_weight)
        self._solver, self._lbg, self._ubg, self._w0 = self._build_solver()

    @staticmethod
    def _linear_risk(value: float, safe_value: float, critical_value: float) -> float:
        if safe_value <= critical_value:
            return 1.0 if value <= critical_value else 0.0
        risk_raw = (safe_value - value) / (safe_value - critical_value)
        return float(np.clip(risk_raw, 0.0, 1.0))

    def compute_worst_case_weight(
        self,
        x0: np.ndarray,
        lead_position_now: float,
        previous_weight: float | None = None,
    ) -> float:
        x = np.asarray(x0, dtype=float).reshape(3)
        ego_v = float(max(x[1], 0.0))
        gap = float(lead_position_now - x[0])
        required_gap = float(self.safety.tau * ego_v + self.safety.d0)
        safety_margin = gap - required_gap
        headway = gap / max(ego_v, 0.1)

        risk_margin = self._linear_risk(
            value=safety_margin,
            safe_value=self.risk.safe_margin_m,
            critical_value=self.risk.critical_margin_m,
        )
        risk_headway = self._linear_risk(
            value=headway,
            safe_value=self.risk.safe_headway_s,
            critical_value=self.risk.critical_headway_s,
        )
        risk_level = max(risk_margin, risk_headway)

        weight_target = self.risk.min_worst_case_weight + (
            self.risk.max_worst_case_weight - self.risk.min_worst_case_weight
        ) * risk_level
        prev = self._prev_weight if previous_weight is None else float(previous_weight)
        smoothed = (1.0 - self.risk.smoothing) * prev + self.risk.smoothing * weight_target
        weight = float(np.clip(smoothed, self.risk.min_worst_case_weight, self.risk.max_worst_case_weight))
        LOGGER.debug(
            "Adaptive risk weight computed: gap=%.3f required_gap=%.3f margin=%.3f headway=%.3f weight=%.3f",
            gap,
            required_gap,
            safety_margin,
            headway,
            weight,
        )
        return weight

    def _build_solver(self) -> tuple[ca.Function, np.ndarray, np.ndarray, np.ndarray]:
        N = self.horizon
        A = self.model.A
        B = self.model.B[:, 0]
        lim = self.model.limits

        x0 = ca.MX.sym("x0", 3)
        v_ref = ca.MX.sym("v_ref")
        p_lead_a = ca.MX.sym("p_lead_a", N + 1)
        p_lead_b = ca.MX.sym("p_lead_b", N + 1)
        w_b = ca.MX.sym("w_b")

        X = ca.MX.sym("X", 3, N + 1)
        U = ca.MX.sym("U", N)
        Xw = ca.MX.sym("Xw", 3, N + 1)
        Uw = ca.MX.sym("Uw", N)

        g = []
        lbg = []
        ubg = []

        g += [X[:, 0] - x0, Xw[:, 0] - x0]
        lbg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ubg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        for k in range(N):
            x_next = ca.mtimes(A, X[:, k]) + B * U[k]
            xw_next = ca.mtimes(A, Xw[:, k]) + B * Uw[k]
            g += [X[:, k + 1] - x_next, Xw[:, k + 1] - xw_next]
            lbg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ubg += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        for k in range(N + 1):
            v = X[1, k]
            a = X[2, k]
            vw = Xw[1, k]
            aw = Xw[2, k]
            gap_a = p_lead_a[k] - X[0, k]
            gap_b = p_lead_b[k] - Xw[0, k]

            g += [v, a, vw, aw]
            lbg += [lim.v_min, lim.a_min, lim.v_min, lim.a_min]
            ubg += [lim.v_max, lim.a_max, lim.v_max, lim.a_max]

            # Keep hard safety constraints active in both scenarios.
            g += [gap_a - (self.safety.tau * v + self.safety.d0)]
            lbg += [0.0]
            ubg += [ca.inf]

            g += [gap_b - self.safety.d0]
            lbg += [0.0]
            ubg += [ca.inf]

        for k in range(N):
            g += [U[k], Uw[k]]
            lbg += [lim.j_min, lim.j_min]
            ubg += [lim.j_max, lim.j_max]

        g += [U[0] - Uw[0]]
        lbg += [0.0]
        ubg += [0.0]

        J = 0
        for k in range(N):
            v_err_a = X[1, k] - v_ref
            v_err_b = Xw[1, k] - v_ref
            stage_a = self.weights.q_v * v_err_a**2 + self.weights.q_a * X[2, k] ** 2 + self.weights.q_j * U[k] ** 2
            stage_b = (
                self.weights.q_v * v_err_b**2
                + self.weights.q_a * Xw[2, k] ** 2
                + self.weights.q_j * Uw[k] ** 2
                + self.weights.q_worst_u * Uw[k] ** 2
            )
            J += (1.0 - w_b) * stage_a + w_b * stage_b

        terminal_a = self.weights.q_terminal_v * (X[1, N] - v_ref) ** 2
        terminal_b = self.weights.q_terminal_v * (Xw[1, N] - v_ref) ** 2
        J += (1.0 - w_b) * terminal_a + w_b * terminal_b

        w = ca.vertcat(ca.reshape(X, -1, 1), U, ca.reshape(Xw, -1, 1), Uw)
        nlp = {
            "x": w,
            "f": J,
            "g": ca.vertcat(*g),
            "p": ca.vertcat(x0, v_ref, p_lead_a, p_lead_b, w_b),
        }

        solver = ca.nlpsol("adaptive_scmpc", "sqpmethod", nlp, _SOLVER_OPTIONS)

        return solver, np.array(lbg, dtype=float), np.array(ubg, dtype=float), np.zeros(int(w.shape[0]), dtype=float)

    def solve(
        self,
        x0: np.ndarray,
        v_ref: float,
        p_lead_a: np.ndarray,
        p_lead_b: np.ndarray,
        *,
        worst_case_weight: float | None = None,
    ) -> dict[str, np.ndarray | float]:
        N = self.horizon
        x0_clip = self.model.clip_state(np.asarray(x0, dtype=float).reshape(3))

        if worst_case_weight is None:
            w_b = self.compute_worst_case_weight(x0=x0_clip, lead_position_now=float(p_lead_b[0]))
        else:
            w_b = float(worst_case_weight)
        w_b = float(np.clip(w_b, self.risk.min_worst_case_weight, self.risk.max_worst_case_weight))
        self._prev_weight = w_b

        p = np.concatenate(
            [
                x0_clip,
                np.array([float(v_ref)]),
                np.asarray(p_lead_a, dtype=float).reshape(-1),
                np.asarray(p_lead_b, dtype=float).reshape(-1),
                np.array([w_b]),
            ]
        )
        try:
            sol = self._solver(x0=self._w0, p=p, lbg=self._lbg, ubg=self._ubg)
            w_opt = np.array(sol["x"]).squeeze()
            self._w0 = w_opt
        except Exception as exc:
            self._w0 = np.zeros_like(self._w0)
            LOGGER.warning("AdaptiveRiskWeightedSCMPC solver failed (%s); applying safe fallback.", exc)
            fallback = _build_safe_fallback_solution(model=self.model, x0=x0_clip, horizon=N)
            fallback["worst_case_weight"] = w_b
            return fallback

        nx = 3 * (N + 1)
        X = w_opt[:nx].reshape(3, N + 1)
        U = w_opt[nx : nx + N]
        Xw = w_opt[nx + N : nx + N + nx].reshape(3, N + 1)
        Uw = w_opt[nx + N + nx :]

        return {
            "jerk": float(U[0]),
            "X": X.T,
            "U": U,
            "Xw": Xw.T,
            "Uw": Uw,
            "worst_case_weight": w_b,
        }
