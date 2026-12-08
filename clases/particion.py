"""Partición determinista de mediciones en train/val/test."""

from __future__ import annotations

import numpy as np
import pandas as pd


class MeasurementSplit:

    PATRON = ("train", "val", "train", "test")

    def __init__(self, t: np.ndarray, y: np.ndarray) -> None:
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        observaciones = np.asarray(y, dtype=float)
        if observaciones.shape != (tiempos.size, 3):
            raise ValueError("y debe tener forma (len(t), 3).")
        if tiempos.size < 4:
            raise ValueError("Se requieren al menos cuatro mediciones para partir.")
        if not np.all(np.isfinite(tiempos)) or not np.all(np.isfinite(observaciones)):
            raise ValueError("t y y deben contener solo valores finitos.")

        orden = np.argsort(tiempos, kind="stable")
        t_ordenado = tiempos[orden]
        y_ordenado = observaciones[orden]
        asignacion = np.array(
            [self.PATRON[i % len(self.PATRON)] for i in range(tiempos.size)]
        )

        self.indices: dict[str, np.ndarray] = {}
        for nombre in ("train", "val", "test"):
            posiciones = np.flatnonzero(asignacion == nombre)
            if posiciones.size < 1:
                raise ValueError(f"El conjunto {nombre} quedó vacío.")
            self.indices[nombre] = orden[posiciones]

        mascara_train = asignacion == "train"
        mascara_val = asignacion == "val"
        mascara_test = asignacion == "test"
        self.t_train = t_ordenado[mascara_train]
        self.y_train = y_ordenado[mascara_train]
        self.t_val = t_ordenado[mascara_val]
        self.y_val = y_ordenado[mascara_val]
        self.t_test = t_ordenado[mascara_test]
        self.y_test = y_ordenado[mascara_test]

    def as_dict(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            "train": (self.t_train, self.y_train),
            "val": (self.t_val, self.y_val),
            "test": (self.t_test, self.y_test),
        }

    def summary(self) -> pd.DataFrame:
        filas = []
        for nombre in ("train", "val", "test"):
            tiempos = getattr(self, f"t_{nombre}")
            filas.append(
                {
                    "Conjunto": nombre,
                    "n": int(tiempos.size),
                    "t mínimo (h)": float(np.min(tiempos)),
                    "t máximo (h)": float(np.max(tiempos)),
                }
            )
        return pd.DataFrame(filas).set_index("Conjunto")
