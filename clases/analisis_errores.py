"""Análisis de errores por variable y por zona de agotamiento."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .modelo import FermentationModel


class ErrorAnalyzer:

    @staticmethod
    def errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        if verdad.shape != pred.shape:
            raise ValueError("y_true y y_pred deben tener la misma forma.")
        return np.abs(pred - verdad)

    @staticmethod
    def sugar_exhaustion_time(
        t: np.ndarray,
        y_true: np.ndarray,
        model: FermentationModel | None = None,
        frac: float = 0.01,
    ) -> float:
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        verdad = np.asarray(y_true, dtype=float)
        if verdad.shape != (tiempos.size, 3):
            raise ValueError("y_true debe tener forma (len(t), 3).")
        s0 = (
            float(model.params["S0"])
            if model is not None
            else float(verdad[0, 1])
        )
        indices = np.flatnonzero(verdad[:, 1] <= frac * s0)
        return float(tiempos[indices[0]]) if indices.size else float("nan")

    @staticmethod
    def zone_summary(
        t: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model: FermentationModel | None = None,
        frac: float = 0.01,
    ) -> pd.DataFrame:
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        errores = ErrorAnalyzer.errors(y_true, y_pred)
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        t_agotamiento = ErrorAnalyzer.sugar_exhaustion_time(tiempos, verdad, model, frac)
        if np.isnan(t_agotamiento):
            antes = np.ones(tiempos.size, dtype=bool)
            despues = np.zeros(tiempos.size, dtype=bool)
        else:
            antes = tiempos < t_agotamiento
            despues = tiempos >= t_agotamiento
        idx_agotamiento = int(np.argmin(np.abs(tiempos - t_agotamiento))) if not np.isnan(t_agotamiento) else 0

        nombres = ("X", "S", "P")
        filas = []
        for columna, nombre in enumerate(nombres):
            idx_max = int(np.argmax(errores[:, columna]))
            diferencia = float(pred[idx_agotamiento, columna] - verdad[idx_agotamiento, columna])
            if abs(diferencia) < 1e-12:
                signo = "exacto"
            elif diferencia > 0:
                signo = "sobreestima"
            else:
                signo = "subestima"
            filas.append(
                {
                    "Variable": nombre,
                    "Error máximo (g/L)": float(errores[idx_max, columna]),
                    "t del máximo (h)": float(tiempos[idx_max]),
                    "MAE antes (g/L)": float(np.mean(errores[antes, columna])) if np.any(antes) else float("nan"),
                    "MAE después (g/L)": float(np.mean(errores[despues, columna])) if np.any(despues) else float("nan"),
                    "Error en t_agotamiento (g/L)": diferencia,
                    "Signo en t_agotamiento": signo,
                    "t_agotamiento (h)": t_agotamiento,
                }
            )
        return pd.DataFrame(filas).set_index("Variable")
