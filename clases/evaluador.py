"""Métricas de error, negatividad y violación física."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


class Evaluator:

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        return np.sqrt(np.mean((pred - verdad) ** 2, axis=0))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        return np.mean(np.abs(pred - verdad), axis=0)

    @staticmethod
    def negativity(y_pred: np.ndarray) -> tuple[np.ndarray, float]:
        pred = np.asarray(y_pred, dtype=float)
        minimos = np.min(pred, axis=0)
        porcentaje = float(100.0 * np.mean(pred < 0.0))
        return minimos, porcentaje

    @staticmethod
    def metrics(
        modelo: Any,
        t_eval: np.ndarray,
        y_true: np.ndarray,
    ) -> dict[str, float]:
        pred = np.asarray(modelo.predict(np.asarray(t_eval, dtype=float)), dtype=float)
        verdad = np.asarray(y_true, dtype=float)
        if pred.shape != verdad.shape:
            raise ValueError("La predicción y la verdad deben tener la misma forma.")
        rmse_var = Evaluator.rmse(verdad, pred)
        mae_var = Evaluator.mae(verdad, pred)
        _, porcentaje_negativo = Evaluator.negativity(pred)
        violacion = (
            float(modelo.physics_violation())
            if hasattr(modelo, "physics_violation")
            else float("nan")
        )
        return {
            "RMSE X": float(rmse_var[0]),
            "RMSE S": float(rmse_var[1]),
            "RMSE P": float(rmse_var[2]),
            "RMSE medio": float(np.mean(rmse_var)),
            "MAE X": float(mae_var[0]),
            "MAE S": float(mae_var[1]),
            "MAE P": float(mae_var[2]),
            "MAE medio": float(np.mean(mae_var)),
            "Violación física": violacion,
            "% negativos": porcentaje_negativo,
        }

    @staticmethod
    def summary(
        models: Mapping[str, Any],
        t_eval: np.ndarray,
        y_true: np.ndarray,
    ) -> pd.DataFrame:
        filas = [Evaluator.metrics(modelo, t_eval, y_true) for modelo in models.values()]
        return pd.DataFrame(
            filas,
            index=pd.Index(list(models.keys()), name="Modelo"),
        )
