"""Modelos deterministas y datos sintéticos para fermentación alcohólica batch.

En las partes siguientes del proyecto se agregarán nuevas clases al final de
este archivo; el notebook importa estas clases desde el mismo directorio.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp


class FermentationModel:
    """Modelo cinético de fermentación alcohólica por lotes.

    Las concentraciones están en g/L y el tiempo en horas. Los parámetros son:
    ``mu_max`` (h⁻¹), ``K_s`` (g/L), ``Y_xs`` (gX/gS), ``Y_ps`` (gP/gS),
    ``alpha`` (gP/gX), ``beta`` (h⁻¹), ``k_d`` (h⁻¹), y las condiciones
    iniciales ``X0``, ``S0`` y ``P0`` (g/L), más ``t_total`` (h).
    """

    def __init__(self, params: Mapping[str, float] | None = None) -> None:
        """Inicializa el modelo con parámetros nominales y unidades explícitas.

        ``alpha`` tiene unidades gP/gX para que ``alpha * r_g`` resulte en
        gP/(L·h); ``beta`` tiene unidades h⁻¹ para que su término también
        represente una velocidad de producción volumétrica.
        """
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
        """Calcula ``(dX/dt, dS/dt, dP/dt)`` sin dependencias de backend.

        Las operaciones de la fórmula son aritmética elemental y funcionan con
        escalares, arreglos NumPy y tensores PyTorch. ``P`` se recibe para
        mantener una interfaz uniforme, aunque esta cinética no depende
        directamente de la concentración de etanol.
        """
        p = self.params if params is None else params
        fraccion_sustrato = S / (p["K_s"] + S)
        mu = p["mu_max"] * fraccion_sustrato
        r_g = mu * X
        dX_dt = r_g - p["k_d"] * X
        dP_dt = p["alpha"] * r_g + p["beta"] * X * fraccion_sustrato
        # Se usa crecimiento bruto r_g: la muerte no devuelve sustrato al caldo.
        dS_dt = -r_g / p["Y_xs"] - dP_dt / p["Y_ps"]
        return dX_dt, dS_dt, dP_dt

    def rhs_scipy(self, t: float, y: np.ndarray) -> tuple[float, float, float]:
        """Adapta ``rhs`` a ``solve_ivp`` y protege contra azúcar negativa.

        El argumento ``t`` es requerido por la interfaz de SciPy, aunque el
        sistema autónomo no depende explícitamente del tiempo.
        """
        del t
        X, S, P = y
        S_seguro = max(float(S), 0.0)
        derivadas = self.rhs(float(X), S_seguro, float(P), self.params)
        return tuple(float(valor) for valor in derivadas)

    def simulate(self, t_eval: np.ndarray) -> np.ndarray:
        """Resuelve el lote y devuelve concentraciones con forma ``(n, 3)``.

        ``t_eval`` debe ser un vector creciente en horas que comience en cero.
        Las columnas de salida son biomasa ``X``, azúcar ``S`` y etanol ``P``.
        """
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
        # LSODA puede dejar residuos negativos del orden de su tolerancia al
        # alcanzar S=0; se recortan solo las concentraciones de salida.
        return np.maximum(solucion.y.T, 0.0)

    def check_mass_balance(self, t: np.ndarray, y: np.ndarray) -> float:
        """Devuelve el error relativo del balance integrado de azúcar.

        Compara el azúcar consumido, ``S(0)-S(t)``, con la suma del sustrato
        usado en crecimiento bruto y el requerido para el etanol: ``∫r_g dt /
        Y_xs + ΔP / Y_ps``. La integral se aproxima mediante trapecios.
        """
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


class SyntheticDataGenerator:
    """Genera curvas y mediciones reproducibles para probar los métodos."""

    def __init__(self, model: FermentationModel, seed: int = 42) -> None:
        """Guarda el modelo y crea un generador pseudoaleatorio reproducible."""
        self.model = model
        self.rng = np.random.default_rng(seed)

    def clean_curve(self, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve tiempos y curva determinista en todo el lote."""
        if n < 2:
            raise ValueError("n debe ser al menos 2 para representar el lote.")
        t = np.linspace(0.0, self.model.params["t_total"], n)
        return t, self.model.simulate(t)

    def sample(
        self,
        n_points: int,
        noise_level: float,
        t_max_train: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Muestrea observaciones equiespaciadas con ruido gaussiano relativo.

        ``noise_level=0.05`` significa una desviación estándar igual al 5 %
        del valor absoluto de cada concentración. El punto inicial se conserva
        exactamente y las mediciones negativas se recortan a cero.
        """
        if n_points < 2:
            raise ValueError("n_points debe ser al menos 2 para incluir t=0 y el final.")
        if noise_level < 0.0:
            raise ValueError("noise_level no puede ser negativo.")
        t_final = self.model.params["t_total"] if t_max_train is None else float(t_max_train)
        if not 0.0 < t_final <= self.model.params["t_total"]:
            raise ValueError("t_max_train debe estar en el intervalo (0, t_total].")

        t = np.linspace(0.0, t_final, n_points)
        exacta = self.model.simulate(t)
        desviacion = noise_level * np.abs(exacta)
        y = exacta + self.rng.normal(loc=0.0, scale=desviacion, size=exacta.shape)
        y = np.maximum(y, 0.0)
        y[0] = np.array([
            self.model.params["X0"],
            self.model.params["S0"],
            self.model.params["P0"],
        ])
        return t, y
