"""Baseline de Random Forest con recorte al rango temporal visto."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class TreeBaseline:

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: int = 42,
        max_depth: int | None = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.max_depth = max_depth
        self._model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            max_depth=self.max_depth,
            n_jobs=-1,
        )
        self.t_min: float | None = None
        self.t_max: float | None = None
        self._models: list[RandomForestRegressor | None] = []
        self._masked_fit: bool = False

    def fit(
        self,
        t_obs: np.ndarray,
        y_obs: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> TreeBaseline:
        tiempos = np.asarray(t_obs, dtype=float).reshape(-1)
        observaciones = np.asarray(y_obs, dtype=float)
        if observaciones.shape != (tiempos.size, 3):
            raise ValueError("y_obs debe tener forma (len(t_obs), 3).")
        if tiempos.size < 2:
            raise ValueError("Se requieren al menos dos mediciones.")
        mascara = np.ones(observaciones.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if mascara.shape != observaciones.shape:
            raise ValueError("mask debe tener la misma forma que y_obs.")
        mascara = mascara & np.isfinite(observaciones)
        self.t_min = float(np.min(tiempos))
        self.t_max = float(np.max(tiempos))
        self._masked_fit = bool((~mascara).any())
        if not self._masked_fit:
            self._model.fit(tiempos.reshape(-1, 1), observaciones)
            self._models = []
        else:
            self._models = []
            for col in range(3):
                validos = mascara[:, col]
                if validos.sum() < 1:
                    self._models.append(None)
                    continue
                rf = RandomForestRegressor(
                    n_estimators=self.n_estimators,
                    random_state=self.random_state,
                    max_depth=self.max_depth,
                    n_jobs=-1,
                )
                rf.fit(tiempos[validos].reshape(-1, 1), observaciones[validos, col])
                self._models.append(rf)
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        if self.t_min is None or self.t_max is None:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        tiempos_recortados = np.clip(tiempos, self.t_min, self.t_max)
        entrada = tiempos_recortados.reshape(-1, 1)
        if self._masked_fit:
            columnas = []
            for col, rf in enumerate(self._models):
                if rf is None:
                    columnas.append(np.zeros(tiempos.size))
                else:
                    columnas.append(rf.predict(entrada))
            return np.column_stack(columnas)
        return self._model.predict(entrada)
