"""Modelo mecanístico Monod–Luedeking–Piret."""

from __future__ import annotations

from collections.abc import Mapping;
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


class FermentationModel:

    def __init__(self, params: Mapping[str, float] | None = None) -> None:
        self.params: dict[str, float] = {
            "mu_max": 0.1,
            "K_s": 1.0,
            "Y_xs": 0.12,
            "Y_ps": 0.45,
            "alpha": 0.2,
            "beta": 0.2,
            "k_d": 0.005,
            "X0": 2.0,
            "S0": 100.0,
            "P0": 0.0,
            "t_total": 36.0,
        }
        if params is not None:
            self.params.update(params)

    def rhs(
        self,
        X: Any,
        S: Any,
        P: Any,
        params: Mapping[str, Any] | None = None,
    ) -> tuple[Any, Any, Any]:
        p = self.params if params is None else params
        fraccion_sustrato = S / (p["K_s"] + S)
        mu = p["mu_max"] * fraccion_sustrato
        r_g = mu * X
        dX_dt = r_g - p["k_d"] * X
        dP_dt = p["alpha"] * r_g + p["beta"] * X * fraccion_sustrato

        dS_dt = -r_g / p["Y_xs"] - dP_dt / p["Y_ps"]
        return dX_dt, dS_dt, dP_dt

    def rhs_scipy(self, t: float, y: np.ndarray) -> tuple[float, float, float]:
        del t
        X, S, P = y
        S_seguro = max(float(S), 0.0)
        derivadas = self.rhs(float(X), S_seguro, float(P), self.params)
        return tuple(float(valor) for valor in derivadas)

    def simulate(self, t_eval: np.ndarray) -> np.ndarray:
        tiempos = np.asarray(t_eval, dtype=float)
        if tiempos.ndim != 1 or tiempos.size == 0:
            raise ValueError("t_eval debe ser un vector no vacío de tiempos.")
        if not np.isclose(tiempos[0], 0.0):
            raise ValueError("t_eval debe comenzar en t=0 para usar las condiciones iniciales.")
        if np.any(np.diff(tiempos) <= 0.0):
            if tiempos.size != 1:
                raise ValueError("Los tiempos de t_eval deben ser estrictamente crecientes.")
        y0 = np.array([self.params["X0"], self.params["S0"], self.params["P0"]])
        if tiempos.size == 1 or np.isclose(tiempos[-1], 0.0):
            return y0.reshape(1, 3)

        solucion = solve_ivp(
            self.rhs_scipy,
            (0.0, float(tiempos[-1])),
            y0,
            method="LSODA",
            t_eval=tiempos,
            rtol=1e-8,
            atol=1e-10,
        )
        if not solucion.success:
            raise RuntimeError(f"Falló la simulación de fermentación: {solucion.message}")


        return np.maximum(solucion.y.T, 0.0)

    def check_mass_balance(self, t: np.ndarray, y: np.ndarray) -> float:
        tiempos = np.asarray(t, dtype=float)
        estados = np.asarray(y, dtype=float)
        if tiempos.ndim != 1 or tiempos.size < 2:
            raise ValueError("Se requieren al menos dos tiempos para integrar el balance.")
        if estados.shape != (tiempos.size, 3):
            raise ValueError("y debe tener forma (len(t), 3), con columnas X, S y P.")
        if not np.isclose(tiempos[0], 0.0):
            raise ValueError("t debe comenzar en cero para verificar el balance del lote.")
        if np.any(np.diff(tiempos) <= 0.0):
            raise ValueError("t debe ser estrictamente creciente.")

        X = estados[:, 0]
        S = np.maximum(estados[:, 1], 0.0)
        P = estados[:, 2]
        p = self.params
        r_g = p["mu_max"] * S / (p["K_s"] + S) * X
        sustrato_por_crecimiento = np.trapezoid(r_g, tiempos) / p["Y_xs"]
        sustrato_por_etanol = (P[-1] - P[0]) / p["Y_ps"]
        sustrato_contabilizado = sustrato_por_crecimiento + sustrato_por_etanol
        sustrato_consumido = S[0] - S[-1]
        escala = max(abs(sustrato_consumido), np.finfo(float).eps)
        return float(abs(sustrato_consumido - sustrato_contabilizado) / escala)
