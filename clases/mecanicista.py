"""Ajuste mecanicista por mínimos cuadrados con SciPy."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .modelo import FermentationModel
from .normalizador import Normalizer


class MechanisticFitter:

    PARAM_NAMES = ("mu_max", "K_s", "Y_xs", "Y_ps", "alpha", "beta")
    PERTURBACIONES = {
        "mu_max": 1.5,
        "K_s": 2.0,
        "Y_xs": 0.7,
        "Y_ps": 1.3,
        "alpha": 1.5,
        "beta": 0.5,
    }
    LIMITES = {
        "mu_max": (1e-3, 1.0),
        "K_s": (1e-3, 100.0),
        "Y_xs": (0.01, 1.0),
        "Y_ps": (0.01, 1.0),
        "alpha": (1e-3, 5.0),
        "beta": (1e-3, 5.0),
    }

    def __init__(
        self,
        model: FermentationModel,
        normalizer: Normalizer | None = None,
        max_nfev: int = 200,
    ) -> None:
        self.model = model
        self.normalizer = normalizer or Normalizer(model)
        self.max_nfev = int(max_nfev)
        self.initial_params = {
            nombre: float(model.params[nombre]) * self.PERTURBACIONES[nombre]
            for nombre in self.PARAM_NAMES
        }
        self.result: Any | None = None
        self.fitted_params: dict[str, float] = {}
        self.estimated_params: dict[str, float] = {}
        self._estimated_model: FermentationModel | None = None

    def fit(
        self,
        t_obs: np.ndarray,
        y_obs: np.ndarray,
        mask: np.ndarray | None = None,
        batch: np.ndarray | None = None,
        ic: np.ndarray | None = None,
    ) -> MechanisticFitter:
        tiempos = np.asarray(t_obs, dtype=float).reshape(-1)
        observaciones = np.asarray(y_obs, dtype=float)
        if observaciones.shape != (tiempos.size, 3):
            raise ValueError("y_obs debe tener forma (len(t_obs), 3).")
        if tiempos.size < 2:
            raise ValueError("Se requieren al menos dos mediciones.")

        n = tiempos.size
        mascara = np.ones((n, 3), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if mascara.shape != (n, 3):
            raise ValueError("mask debe tener forma (len(t_obs), 3).")
        mascara = mascara & np.isfinite(observaciones)
        obs = np.where(mascara, observaciones, 0.0)
        if batch is None:
            lotes = np.zeros(n, dtype=int)
        else:
            lotes = np.asarray(batch).reshape(-1)
            if lotes.shape[0] != n:
                raise ValueError("batch debe tener len(t_obs).")
            _, lotes = np.unique(lotes, return_inverse=True)
        n_lotes = int(lotes.max()) + 1
        if ic is None:
            ic_arr = np.tile(
                np.array([
                    self.model.params["X0"], self.model.params["S0"], self.model.params["P0"],
                ], dtype=float),
                (n_lotes, 1),
            )
        else:
            ic_arr = np.asarray(ic, dtype=float)
            if ic_arr.shape != (n_lotes, 3):
                raise ValueError(f"ic debe tener forma ({n_lotes},3).")


        grupos = []
        for b in range(n_lotes):
            idx = np.flatnonzero(lotes == b)
            tb = tiempos[idx]
            orden = np.argsort(tb, kind="stable")
            tb = tb[orden]
            tb_rel = tb - tb[0]
            grupos.append((tb_rel, obs[idx][orden], mascara[idx][orden], ic_arr[b]))


        n_valid = int(mascara.sum())

        nombres = self.PARAM_NAMES
        escalas = self.normalizer.scales
        theta0 = np.log([self.initial_params[nombre] for nombre in nombres])
        limites = np.array([self.LIMITES[nombre] for nombre in nombres])
        inferior = np.log(limites[:, 0])
        superior = np.log(limites[:, 1])
        theta0 = np.clip(theta0, inferior + 1e-9, superior - 1e-9)
        modelo_trabajo = FermentationModel(self.model.params)

        def residuales(theta: np.ndarray) -> np.ndarray:
            params = dict(self.model.params)
            for nombre, valor in zip(nombres, np.exp(theta)):
                params[nombre] = float(valor)
            piezas = []
            for tb_rel, obs_b, masc_b, ic_b in grupos:
                modelo_trabajo.params = {**params, "X0": float(ic_b[0]), "S0": float(ic_b[1]), "P0": float(ic_b[2])}
                try:
                    y_sim = modelo_trabajo.simulate(tb_rel)
                except Exception:
                    return np.full(max(n_valid, 1), 1e3)
                residuo = (y_sim - obs_b) / escalas
                piezas.append(residuo[masc_b])
            salida = np.concatenate(piezas) if piezas else np.zeros(max(n_valid, 1))
            if not np.all(np.isfinite(salida)):
                return np.full(max(n_valid, 1), 1e3)
            return salida

        resultado = least_squares(
            residuales,
            theta0,
            bounds=(inferior, superior),
            max_nfev=self.max_nfev,
            method="trf",
        )
        self.result = resultado
        self.fitted_params = {
            nombre: float(valor)
            for nombre, valor in zip(nombres, np.exp(resultado.x))
        }
        self.estimated_params = {**self.model.params, **self.fitted_params}
        self._estimated_model = FermentationModel(self.estimated_params)
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        if self._estimated_model is None:
            raise RuntimeError("El modelo debe ajustarse con fit() antes de predecir.")
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        if tiempos.size == 0:
            raise ValueError("t no puede estar vacío.")
        if np.any(tiempos < 0.0):
            raise ValueError("t no puede contener tiempos negativos.")
        unicos = np.unique(tiempos)
        if unicos[0] > 0.0:
            grid = np.concatenate(([0.0], unicos))
        else:
            grid = unicos
        y_grid = self._estimated_model.simulate(grid)
        posicion = np.searchsorted(grid, unicos)
        y_unicos = y_grid[posicion]
        return y_unicos[np.searchsorted(unicos, tiempos)]
