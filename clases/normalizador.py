"""Normalización de tiempos y concentraciones."""

from __future__ import annotations

import numpy as np

from .modelo import FermentationModel


class Normalizer:

    def __init__(
        self,
        model: FermentationModel,
        y_obs: np.ndarray | None = None,
        min_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.t_max = float(model.params["t_total"])
        self.min_scale = float(min_scale)
        if y_obs is None:
            t_limpio = np.linspace(0.0, self.t_max, 300)
            y_obs = model.simulate(t_limpio)
        observado = np.asarray(y_obs, dtype=float)
        if observado.ndim != 2 or observado.shape[1] != 3:
            raise ValueError("y_obs debe tener forma (n, 3) con columnas X, S y P.")
        self.x_scale = max(float(np.max(observado[:, 0])), self.min_scale)
        self.s_scale = max(float(model.params["S0"]), self.min_scale)
        self.p_scale = max(float(np.max(observado[:, 2])), self.min_scale)
        self.scales = np.array([self.x_scale, self.s_scale, self.p_scale])

    def transform_t(self, t: np.ndarray) -> np.ndarray:
        return np.asarray(t, dtype=float) / self.t_max

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=float) / self.scales

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        return np.asarray(y_norm, dtype=float) * self.scales

    def derivative_factor(self) -> np.ndarray:
        return self.scales / self.t_max
