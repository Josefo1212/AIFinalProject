"""Modelos deterministas y datos sintéticos para fermentación alcohólica batch.

En las partes siguientes del proyecto se agregarán nuevas clases al final de
este archivo; el notebook importa estas clases desde el mismo directorio.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from sklearn.ensemble import RandomForestRegressor


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Devuelve el dispositivo pedido o el mejor disponible.

    Con ``device=None`` se usa CUDA si está disponible y, si no, CPU. Para
    forzar un dispositivo concreto basta pasar ``device="cuda"`` o
    ``device="cpu"``.
    """
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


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


# ---------------------------------------------------------------------------
# Parte 2: normalización, redes neuronales, ajuste mecanicista y evaluación
# ---------------------------------------------------------------------------


class Normalizer:
    """Normaliza tiempo y concentraciones para entrenar los modelos.

    El tiempo se divide por ``T_max = t_total``. Cada concentración se divide
    por una escala positiva: para ``X`` y ``P`` se usa el máximo observado (con
    un mínimo de seguridad) y para ``S`` se usa ``S0``. No se resta un mínimo,
    de modo que la transformación inversa es una simple multiplicación.
    """

    def __init__(
        self,
        model: FermentationModel,
        y_obs: np.ndarray | None = None,
        min_scale: float = 1.0,
    ) -> None:
        """Calcula las escalas a partir de las observaciones o de la curva limpia."""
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
        """Devuelve el tiempo normalizado ``t / T_max``."""
        return np.asarray(t, dtype=float) / self.t_max

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        """Divide cada columna de concentraciones por su escala."""
        return np.asarray(y, dtype=float) / self.scales

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        """Recupera concentraciones en g/L multiplicando por las escalas."""
        return np.asarray(y_norm, dtype=float) * self.scales

    def derivative_factor(self) -> np.ndarray:
        """Devuelve ``escala / T_max`` por variable para la regla de la cadena."""
        return self.scales / self.t_max


class FermentationNet(torch.nn.Module):
    """MLP que mapea tiempo normalizado a las tres concentraciones.

    Los pesos se inicializan con Xavier. Si ``positive=True``, la salida pasa
    por Softplus y queda estrictamente positiva; si es ``False``, la salida es
    lineal y puede tomar valores negativos, como en un MLP estándar.
    """

    def __init__(
        self,
        hidden_layers: int = 3,
        width: int = 64,
        positive: bool = True,
    ) -> None:
        """Construye el MLP con ``hidden_layers`` capas ocultas de ancho ``width``."""
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers debe ser al menos 1.")
        if width < 1:
            raise ValueError("width debe ser positivo.")

        capas: list[torch.nn.Module] = []
        entrada = 1
        for _ in range(hidden_layers):
            capas.append(torch.nn.Linear(entrada, width))
            capas.append(torch.nn.Tanh())
            entrada = width
        capas.append(torch.nn.Linear(entrada, 3))
        self.backbone = torch.nn.Sequential(*capas)
        self.positive = bool(positive)
        self._init_weights()

    def _init_weights(self) -> None:
        """Aplica inicialización Xavier a las capas lineales y sesgos en cero."""
        for modulo in self.backbone:
            if isinstance(modulo, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(modulo.weight)
                torch.nn.init.zeros_(modulo.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Devuelve concentraciones normalizadas con forma ``(n, 3)``."""
        salida = self.backbone(t)
        if self.positive:
            return torch.nn.functional.softplus(salida)
        return salida


class NeuralTrainer:
    """Entrena un MLP o una PINN con pérdida de datos, CI y física.

    La pérdida total es ``L_datos + L_CI + lam * L_fisica`` en escala
    normalizada. La parte física se calcula con ``FermentationModel.rhs`` y
    derivadas automáticas de PyTorch. Si ``learn_params`` no es ``None``, las
    constantes indicadas se estiman en escala logarítmica para mantenerlas
    positivas.
    """

    _PARAMETROS_APRENDIBLES = ("mu_max", "K_s", "Y_xs", "Y_ps", "alpha", "beta")

    def __init__(
        self,
        model: FermentationModel,
        normalizer: Normalizer,
        physics: bool = False,
        lam: float = 1.0,
        learn_params: list[str] | None = None,
        n_collocation: int = 200,
        epochs: int = 1200,
        seed: int = 0,
        hidden_layers: int = 3,
        width: int = 64,
        lr: float = 1e-3,
        warmup_fraction: float = 0.2,
        lbfgs: bool = True,
        lbfgs_max_iter: int = 100,
        verbose: bool = False,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        val_every: int = 25,
        patience: int = 500,
        min_delta: float = 1e-9,
        device: str | torch.device | None = None,
        positive_output: bool | None = None,
    ) -> None:
        """Configura el entrenamiento sin ejecutarlo todavía.

        Si se entrega ``validation_data=(t_val, y_val)``, se evalúa la pérdida
        de validación cada ``val_every`` épocas, se guarda el mejor estado y se
        aplica parada temprana tras ``patience`` épocas sin mejora. Esa
        validación es la que decide las épocas efectivas; nunca se usa la
        prueba para seleccionar hiperparámetros.

        ``device=None`` usa CUDA si está disponible y CPU en caso contrario.
        La red se crea en CPU y luego se mueve, de modo que la inicialización
        aleatoria sigue dependiendo solo de ``seed`` y no del dispositivo.
        """
        self.device = resolve_device(device)
        self.model = model
        self.normalizer = normalizer
        self.physics = bool(physics)
        self.lam = float(lam)
        if self.lam < 0.0:
            raise ValueError("lam no puede ser negativo.")
        if val_every < 1:
            raise ValueError("val_every debe ser al menos 1.")
        if patience < 0:
            raise ValueError("patience no puede ser negativo.")
        self.validation_data = validation_data
        self.val_every = int(val_every)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_val: float | None = None
        self.best_epoch: int | None = None
        self.stopped_epoch: int | None = None
        self._best_state: dict[str, torch.Tensor] | None = None
        self._best_log: dict[str, torch.Tensor] | None = None
        self.param_names = list(learn_params) if learn_params else []
        desconocidos = set(self.param_names) - set(self._PARAMETROS_APRENDIBLES)
        if desconocidos:
            raise ValueError(f"Parámetros no entrenables: {sorted(desconocidos)}")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError("learn_params no puede contener nombres repetidos.")
        if n_collocation < 2:
            raise ValueError("n_collocation debe ser al menos 2.")
        if epochs < 1:
            raise ValueError("epochs debe ser al menos 1.")

        self.n_collocation = int(n_collocation)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.hidden_layers = int(hidden_layers)
        self.width = int(width)
        self.lr = float(lr)
        self.warmup_fraction = float(np.clip(warmup_fraction, 0.0, 1.0))
        self.lbfgs = bool(lbfgs)
        self.lbfgs_max_iter = int(lbfgs_max_iter)
        self.verbose = bool(verbose)
        self.positive_output = positive_output
        self.dtype = torch.float64
        self.scales = torch.tensor(
            self.normalizer.scales, dtype=self.dtype, device=self.device
        )
        # Factores T_max / escala para pasar de derivadas físicas a normalizadas.
        self.inv_factors = torch.tensor(
            self.normalizer.t_max / self.normalizer.scales,
            dtype=self.dtype,
            device=self.device,
        )
        self.net: FermentationNet
        self.log_params: dict[str, torch.nn.Parameter]
        self.initial_params: dict[str, float]
        self._reset_network()
        self.history: dict[str, list[float]] = {}
        self.fitted = False

    def _reset_network(self) -> None:
        """Reinicia red y parámetros para que ``fit`` sea reproducible."""
        torch.manual_seed(self.seed)
        self.net = FermentationNet(
            hidden_layers=self.hidden_layers,
            width=self.width,
            positive=self.positive_output if self.positive_output is not None else self.physics,
        )
        self.net.to(device=self.device, dtype=self.dtype)

        rng = np.random.default_rng(self.seed)
        self.log_params = {}
        self.initial_params = {}
        for nombre in self.param_names:
            nominal = float(self.model.params[nombre])
            factor = 1.0 + 0.3 * float(rng.uniform(-1.0, 1.0))
            valor_inicial = nominal * factor
            self.initial_params[nombre] = valor_inicial
            self.log_params[nombre] = torch.nn.Parameter(
                torch.tensor(
                    np.log(valor_inicial),
                    dtype=self.dtype,
                    device=self.device,
                )
            )

        self._initialize_output_bias()

    def _initialize_output_bias(self) -> None:
        """Ajusta el sesgo final para partir cerca de las condiciones iniciales.

        En la PINN, Softplus no puede representar exactamente cero. Sin este
        ajuste, la salida inicial de P sería ``softplus(0)`` y la pérdida de CI
        quedaría atrapada en un valor alto. Por eso el sesgo se fija con la
        inversa de Softplus del valor inicial normalizado (mínimo ``1e-3``).
        En el MLP lineal se usa directamente el valor inicial normalizado.
        """
        inicial = np.array([[
            self.model.params["X0"],
            self.model.params["S0"],
            self.model.params["P0"],
        ]])
        objetivo = self.normalizer.transform_y(inicial)[0]
        if self.physics:
            sesgo = np.log(np.expm1(np.maximum(objetivo, 1e-3)))
        else:
            sesgo = objetivo
        ultima_capa = self.net.backbone[-1]
        assert isinstance(ultima_capa, torch.nn.Linear)
        with torch.no_grad():
            ultima_capa.bias.copy_(
                torch.tensor(sesgo, dtype=self.dtype, device=self.device)
            )

    def _current_params(self) -> dict[str, Any]:
        """Construye el diccionario de constantes, incluidas las aprendidas."""
        params: dict[str, Any] = dict(self.model.params)
        for nombre, parametro in self.log_params.items():
            # El recorte evita desbordamientos si la optimización se sale de rango.
            params[nombre] = torch.exp(torch.clamp(parametro, -10.0, 10.0))
        return params

    def _physics_loss(self) -> torch.Tensor:
        """MSE del residuo físico en puntos de colocación equiespaciados."""
        y_norm = self.net(self.t_col)
        derivadas = []
        for columna in range(3):
            gradiente = torch.autograd.grad(
                y_norm[:, columna].sum(),
                self.t_col,
                create_graph=True,
                retain_graph=True,
            )[0]
            derivadas.append(gradiente)
        dy_dt_norm = torch.cat(derivadas, dim=1)

        y_fisica = y_norm * self.scales
        params = self._current_params()
        f_x, f_s, f_p = self.model.rhs(
            y_fisica[:, 0],
            y_fisica[:, 1],
            y_fisica[:, 2],
            params,
        )
        f = torch.stack([f_x, f_s, f_p], dim=1)
        residuo = dy_dt_norm - self.inv_factors * f
        return torch.mean(residuo**2)

    def _compute_loss(
        self,
        lam_efectiva: float,
    ) -> tuple[torch.Tensor, tuple[float, float, float, float]]:
        """Calcula la pérdida total y devuelve sus cuatro componentes."""
        prediccion = self.net(self.t_data)
        if self._masked:
            # Pérdida de datos con máscara (n,3): ignora variables ausentes,
            # no elimina la fila. NaN ya sustituido por 0 donde mask=0.
            error2 = self._mask_data * (prediccion - self.y_data) ** 2
            perdida_datos = torch.sum(error2) / torch.sum(self._mask_data).clamp(min=1e-12)
        else:
            perdida_datos = torch.mean((prediccion - self.y_data) ** 2)
        prediccion_ci = self.net(self.t_ci)
        perdida_ci = torch.mean((prediccion_ci - self.y_ci) ** 2)
        if self.physics and lam_efectiva > 0.0:
            perdida_fisica = self._physics_loss()
        else:
            perdida_fisica = torch.zeros(
                (), dtype=self.dtype, device=self.device
            )
        total = perdida_datos + perdida_ci + lam_efectiva * perdida_fisica
        partes = (
            float(total.detach()),
            float(perdida_datos.detach()),
            float(perdida_ci.detach()),
            float(perdida_fisica.detach()),
        )
        return total, partes

    def _record(self, partes: tuple[float, float, float, float]) -> None:
        """Añade una época al historial de pérdidas y constantes."""
        total, datos, ci, fisica = partes
        self.history["loss"].append(total)
        self.history["datos"].append(datos)
        self.history["CI"].append(ci)
        self.history["fisica"].append(fisica)
        for nombre, parametro in self.log_params.items():
            valor = torch.exp(torch.clamp(parametro, -10.0, 10.0)).detach()
            self.history[nombre].append(float(valor))

    def _validation_loss(self) -> float:
        """MSE de validación en escala normalizada (solo datos)."""
        if self.t_val is None or self.y_val is None:
            return float("nan")
        self.net.eval()
        with torch.no_grad():
            prediccion = self.net(self.t_val)
            if getattr(self, "_mask_val", None) is not None:
                mv = self._mask_val
                error2 = mv * (prediccion - self.y_val) ** 2
                perdida = torch.sum(error2) / torch.sum(mv).clamp(min=1e-12)
            else:
                perdida = torch.mean((prediccion - self.y_val) ** 2)
        self.net.train()
        return float(perdida.detach())

    def _save_best(self, epoca: int, valor: float) -> None:
        """Guarda una copia del mejor estado observado en validación."""
        self.best_val = float(valor)
        self.best_epoch = int(epoca)
        self._best_state = copy.deepcopy(self.net.state_dict())
        self._best_log = {
            nombre: parametro.detach().clone()
            for nombre, parametro in self.log_params.items()
        }

    def _restore_best(self) -> None:
        """Restaura la red y las constantes del mejor estado de validación."""
        if self._best_state is None:
            return
        self.net.load_state_dict(self._best_state)
        for nombre, parametro in self.log_params.items():
            if nombre in self._best_log:
                with torch.no_grad():
                    parametro.copy_(self._best_log[nombre])

    def _polish(self) -> None:
        """Afinado final con L-BFGS sobre la misma pérdida total."""
        parametros = list(self.net.parameters()) + list(self.log_params.values())
        optimizador = torch.optim.LBFGS(
            parametros,
            lr=0.5,
            max_iter=self.lbfgs_max_iter,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizador.zero_grad()
            lam_efectiva = self.lam if self.physics else 0.0
            perdida, _ = self._compute_loss(lam_efectiva)
            perdida.backward()
            return perdida

        optimizador.step(closure)
        lam_efectiva = self.lam if self.physics else 0.0
        _, partes = self._compute_loss(lam_efectiva)
        self._record(partes)

    def fit(
        self,
        t_obs: np.ndarray,
        y_obs: np.ndarray,
        mask: np.ndarray | None = None,
        batch: np.ndarray | None = None,
        ic: np.ndarray | None = None,
    ) -> NeuralTrainer:
        """Entrena la red con las mediciones y devuelve ``self``.

        Parámetros adicionales (opcionales; sin ellos el comportamiento es
        idéntico a la versión mono-lote original):

        - ``mask``: array booleano (n,3); False marca una variable ausente en
          una muestra. Esas entradas se ignoran en la pérdida de datos y en la
          de validación; no se eliminan filas. ``NaN`` en ``y_obs`` se trata
          automáticamente como enmascarado.
        - ``batch``: array (n,) con el id de lote por muestra. Si hay varios
          lotes, la física se evalúa por lote en su propio intervalo temporal,
          la pérdida de datos se agrupa enmascarada, y la condición inicial
          (CI) se impone por lote. El tiempo debe venir ya relativo por lote
          (p. ej. ``t - t_primera_muestra``).
        - ``ic``: array (n_lotes,3) con la condición inicial (X0,S0,P0) por
          lote. ``None`` usa los parámetros del ``FermentationModel``.
        """
        tiempos = np.asarray(t_obs, dtype=float).reshape(-1)
        observaciones = np.asarray(y_obs, dtype=float)
        if observaciones.shape != (tiempos.size, 3):
            raise ValueError("y_obs debe tener forma (len(t_obs), 3).")
        if tiempos.size < 2:
            raise ValueError("Se requieren al menos dos mediciones.")

        n = tiempos.size
        # --- máscara (n,3): NaN en y_obs se trata como variable ausente ---
        mascara = np.ones((n, 3), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if mascara.shape != (n, 3):
            raise ValueError("mask debe tener forma (len(t_obs), 3).")
        mascara = mascara & np.isfinite(observaciones)
        obs_limpia = np.where(mascara, observaciones, 0.0)
        self._masked = bool((~mascara).any())

        # --- lotes: por defecto un solo lote ---
        if batch is None:
            lotes = np.zeros(n, dtype=int)
        else:
            lotes = np.asarray(batch).reshape(-1)
            if lotes.shape[0] != n:
                raise ValueError("batch debe tener len(t_obs).")
            # reindexar a 0..k-1 preservando orden de aparición
            _, lotes = np.unique(lotes, return_inverse=True)
        n_lotes = int(lotes.max()) + 1

        if ic is None:
            ic_arr = np.tile(
                np.array([
                    self.model.params["X0"],
                    self.model.params["S0"],
                    self.model.params["P0"],
                ], dtype=float),
                (n_lotes, 1),
            )
        else:
            ic_arr = np.asarray(ic, dtype=float)
            if ic_arr.shape != (n_lotes, 3):
                raise ValueError(f"ic debe tener forma ({n_lotes},3).")

        self._reset_network()
        self.best_val = None
        self.best_epoch = None
        self.stopped_epoch = None
        self._best_state = None
        self._best_log = None
        self.t_data = torch.tensor(
            self.normalizer.transform_t(tiempos).reshape(-1, 1),
            dtype=self.dtype,
            device=self.device,
        )
        self.y_data = torch.tensor(
            self.normalizer.transform_y(obs_limpia),
            dtype=self.dtype,
            device=self.device,
        )
        self._mask_data = torch.tensor(mascara.astype(float), dtype=self.dtype, device=self.device)

        # --- condición inicial por lote, en su tiempo mínimo normalizado ---
        # Mono-lote: CI en t=0 con los parámetros del modelo (comportamiento original).
        t_norm = self.normalizer.transform_t(tiempos)
        ci_t_list, ci_y_list = [], []
        for b in range(n_lotes):
            idx = np.flatnonzero(lotes == b)
            if n_lotes == 1:
                t_min_b = 0.0
            else:
                t_min_b = float(np.min(t_norm[idx])) if idx.size else 0.0
            ci_t_list.append([t_min_b])
            ci_y_list.append(self.normalizer.transform_y(ic_arr[b].reshape(1, 3))[0])
        self.t_ci = torch.tensor(ci_t_list, dtype=self.dtype, device=self.device)
        self.y_ci = torch.tensor(np.array(ci_y_list), dtype=self.dtype, device=self.device)

        # --- puntos de colocación para la física ---
        if n_lotes == 1:
            t_col_list = [torch.linspace(0.0, 1.0, self.n_collocation, dtype=self.dtype, device=self.device)]
        else:
            t_col_list = []
            for b in range(n_lotes):
                idx = np.flatnonzero(lotes == b)
                lo = float(np.min(t_norm[idx])) if idx.size else 0.0
                hi = float(np.max(t_norm[idx])) if idx.size else 1.0
                t_col_list.append(
                    torch.linspace(lo, hi, self.n_collocation, dtype=self.dtype, device=self.device)
                )
        self.t_col = torch.cat(t_col_list).reshape(-1, 1)
        self.t_col.requires_grad_(True)

        self.t_val: torch.Tensor | None = None
        self.y_val: torch.Tensor | None = None
        if self.validation_data is not None:
            t_val, y_val = self.validation_data
            t_val = np.asarray(t_val, dtype=float).reshape(-1)
            y_val = np.asarray(y_val, dtype=float)
            if y_val.shape != (t_val.size, 3):
                raise ValueError("La validación debe tener forma (len(t_val), 3).")
            if t_val.size < 1:
                raise ValueError("La validación no puede estar vacía.")
            self.t_val = torch.tensor(
                self.normalizer.transform_t(t_val).reshape(-1, 1),
                dtype=self.dtype,
                device=self.device,
            )
            mascara_val = np.isfinite(y_val)
            self._mask_val = torch.tensor(
                mascara_val.astype(float), dtype=self.dtype, device=self.device
            )
            self.y_val = torch.tensor(
                self.normalizer.transform_y(np.where(mascara_val, y_val, 0.0)),
                dtype=self.dtype,
                device=self.device,
            )

        parametros = list(self.net.parameters()) + list(self.log_params.values())
        optimizador = torch.optim.Adam(parametros, lr=self.lr)
        self.history = {"loss": [], "datos": [], "CI": [], "fisica": []}
        for nombre in self.param_names:
            self.history[nombre] = []
        self.history["val"] = []
        self.history["val_epoca"] = []

        n_calentamiento = int(round(self.warmup_fraction * self.epochs))
        sin_mejora = 0
        parar = False
        for epoca in range(self.epochs):
            if self.physics and self.lam > 0.0 and epoca < n_calentamiento:
                lam_efectiva = self.lam * (epoca + 1) / max(n_calentamiento, 1)
            else:
                lam_efectiva = self.lam if self.physics else 0.0
            optimizador.zero_grad()
            perdida, partes = self._compute_loss(lam_efectiva)
            perdida.backward()
            optimizador.step()
            self._record(partes)

            if self.t_val is not None and (
                (epoca + 1) % self.val_every == 0 or epoca + 1 == self.epochs
            ):
                valor_val = self._validation_loss()
                self.history["val"].append(valor_val)
                self.history["val_epoca"].append(epoca + 1)
                if self.best_val is None or valor_val < self.best_val - self.min_delta:
                    self._save_best(epoca + 1, valor_val)
                    sin_mejora = 0
                else:
                    sin_mejora += 1
                if self.patience > 0 and sin_mejora * self.val_every >= self.patience:
                    self.stopped_epoch = epoca + 1
                    parar = True

            if self.verbose and (epoca + 1) % max(1, self.epochs // 10) == 0:
                print(
                    f"época {epoca + 1:5d} | total {partes[0]:.3e} | "
                    f"datos {partes[1]:.3e} | CI {partes[2]:.3e} | "
                    f"física {partes[3]:.3e}"
                )
            if parar:
                break

        # El afinado L-BFGS parte del mejor estado de validación y solo se
        # conserva si mejora la pérdida de validación; así la elección de
        # épocas efectivas sigue siendo válida.
        if self.t_val is not None and self._best_state is not None:
            self._restore_best()

        if self.lbfgs:
            self._polish()

        if self.t_val is not None and self._best_state is not None:
            valor_final = self._validation_loss()
            self.history["val"].append(valor_final)
            self.history["val_epoca"].append(len(self.history["loss"]))
            if valor_final < self.best_val - self.min_delta:
                self._save_best(len(self.history["loss"]), valor_final)
            else:
                self._restore_best()
                lam_efectiva = self.lam if self.physics else 0.0
                _, partes = self._compute_loss(lam_efectiva)
                self._record(partes)

        self.fitted = True
        return self

    @torch.no_grad()
    def predict(self, t: np.ndarray) -> np.ndarray:
        """Predice concentraciones en g/L con la red ya entrenada."""
        if not self.fitted:
            raise RuntimeError("El modelo debe entrenarse con fit() antes de predecir.")
        tiempos = np.asarray(t, dtype=float).reshape(-1)
        t_norm = torch.tensor(
            self.normalizer.transform_t(tiempos).reshape(-1, 1),
            dtype=self.dtype,
            device=self.device,
        )
        self.net.eval()
        pred_norm = self.net(t_norm).detach().cpu().numpy()
        return self.normalizer.inverse_y(pred_norm)

    @property
    def estimated_params(self) -> dict[str, float]:
        """Constantes aprendidas, devueltas a su escala lineal."""
        return {
            nombre: float(
                torch.exp(torch.clamp(parametro, -10.0, 10.0)).detach()
            )
            for nombre, parametro in self.log_params.items()
        }

    def physics_violation(self, n: int = 500, params: Mapping[str, Any] | None = None) -> float:
        """Residuo físico medio absoluto en g/(L·h) sobre todo el lote.

        Se usan las constantes verdaderas del ``FermentationModel`` para que la
        métrica sea comparable entre modelos, incluso en la PINN inversa. El
        valor es la media temporal de la suma de los tres residuos absolutos.

        Con ``params`` se pasa un diccionario alternativo (p. ej. constantes
        **estimadas**); sin él se usan ``self.model.params`` (comportamiento
        original). En datos reales se recomienda pasar los parámetros
        estimados (ver Parte 3).
        """
        if n < 2:
            raise ValueError("n debe ser al menos 2.")
        if not self.fitted:
            raise RuntimeError("El modelo debe entrenarse antes de evaluar la física.")

        tiempos = torch.linspace(
            0.0,
            self.normalizer.t_max,
            n,
            dtype=self.dtype,
            device=self.device,
        ).reshape(-1, 1)
        tiempos.requires_grad_(True)
        t_norm = tiempos / self.normalizer.t_max
        self.net.eval()
        y_norm = self.net(t_norm)
        y = y_norm * self.scales
        derivadas = []
        for columna in range(3):
            gradiente = torch.autograd.grad(
                y[:, columna].sum(),
                tiempos,
                retain_graph=True,
            )[0]
            derivadas.append(gradiente)
        dy_dt = torch.cat(derivadas, dim=1)

        # Igual que rhs_scipy: se evita un S negativo que rompa Monod.
        s_seguro = torch.clamp(y[:, 1], min=0.0)
        f_x, f_s, f_p = self.model.rhs(
            y[:, 0],
            s_seguro,
            y[:, 2],
            self.model.params if params is None else params,
        )
        f = torch.stack([f_x, f_s, f_p], dim=1)
        residuo = dy_dt - f
        return float(torch.mean(torch.abs(residuo).sum(dim=1)).detach())


class MechanisticFitter:
    """Ajusta las EDO del modelo a las mediciones con mínimos cuadrados.

    Se estiman ``mu_max``, ``K_s``, ``Y_xs``, ``Y_ps``, ``alpha`` y ``beta`` en
    escala logarítmica. ``k_d`` queda fijo porque con pocas mediciones su efecto
    es difícil de separar del crecimiento. El inicio está deliberadamente
    desviado de los valores verdaderos para no facilitar el ajuste.
    """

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
        """Guarda el modelo, las escalas y el inicio perturbado."""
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
        """Ajusta las constantes y devuelve ``self``.

        Opciones adicionales (sin ellas el comportamiento es idéntico al
        original, un solo lote sin máscara):

        - ``mask``: (n,3) booleana; entradas False (o NaN) se ignoran en los
          residuales **por variable**; no se eliminan filas.
        - ``batch``: (n,) id de lote; cada lote se simula por separado y los
          residuales enmascarados se agrupan. El tiempo debe venir relativo
          por lote (``t - t_primera``).
        - ``ic``: (n_lotes,3) condición inicial por lote; ``None`` usa los
          parámetros X0/S0/P0 del modelo.
        """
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

        # grupos: (t_rel, obs, mascara, ic) por lote
        grupos = []
        for b in range(n_lotes):
            idx = np.flatnonzero(lotes == b)
            tb = tiempos[idx]
            orden = np.argsort(tb, kind="stable")
            tb = tb[orden]
            tb_rel = tb - tb[0]
            grupos.append((tb_rel, obs[idx][orden], mascara[idx][orden], ic_arr[b]))

        # número de residuales (constante entre evaluaciones)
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
        """Predice en tiempos no negativos arbitrarios.

        ``simulate`` exige empezar en cero, pero las particiones de validación
        y prueba no contienen necesariamente ``t=0``. Por eso se simula sobre
        la unión ordenada ``{0} ∪ tiempos`` y se devuelven solo los solicitados.
        """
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


class TreeBaseline:
    """Random Forest multisalida con el tiempo como única característica.

    Un árbol no extrapola: fuera del rango de entrenamiento repite el valor
    del borde. Aquí se recorta el tiempo a ``[t_min, t_max]`` para hacer
    explícito ese comportamiento, que será relevante en el experimento de
    extrapolación de la Parte 3.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: int = 42,
        max_depth: int | None = None,
    ) -> None:
        """Configura el bosque con un número fijo de árboles, semilla y profundidad."""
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
        """Entrena el bosque para las tres concentraciones.

        Con ``mask`` (n,3) o NaN en ``y_obs``, se **ajusta por variable**: un
        bosque por salida entrenado solo con las muestras donde esa variable
        es válida; no se eliminan filas. Sin enmascarado se usa un único
        bosque multisalida (comportamiento original).
        """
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
        """Predice dentro del rango y repite el borde fuera de él."""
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


class Evaluator:
    """Métricas comunes para comparar modelos sobre una malla densa."""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """RMSE por variable (X, S, P) en g/L."""
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        return np.sqrt(np.mean((pred - verdad) ** 2, axis=0))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """MAE por variable (X, S, P) en g/L."""
        verdad = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
        return np.mean(np.abs(pred - verdad), axis=0)

    @staticmethod
    def negativity(y_pred: np.ndarray) -> tuple[np.ndarray, float]:
        """Devuelve el mínimo por variable y el porcentaje global de negativos."""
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
        """Calcula todas las métricas de un modelo ya entrenado."""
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
        """Construye una tabla con una fila por modelo y todas las métricas."""
        filas = [Evaluator.metrics(modelo, t_eval, y_true) for modelo in models.values()]
        return pd.DataFrame(
            filas,
            index=pd.Index(list(models.keys()), name="Modelo"),
        )


class MeasurementSplit:
    """Partición reproducible de mediciones en entrenamiento, validación y prueba.

    El patrón ``train, val, train, test`` se repite sobre los tiempos ordenados.
    Así los tres conjuntos cubren todo el intervalo y la comparación de la
    Parte 2 no se convierte sin querer en un experimento de extrapolación (que
    se reserva para la Parte 3). El primer tiempo (``t=0``) siempre queda en
    entrenamiento.

    Para datos reales de varios lotes, esta clase debe aplicarse **por lote** o
    sustituirse por una validación dejando un lote completo fuera; nunca se
    deben mezclar mediciones del mismo lote entre entrenamiento y prueba.
    """

    PATRON = ("train", "val", "train", "test")

    def __init__(self, t: np.ndarray, y: np.ndarray) -> None:
        """Divide las mediciones y guarda los tres subconjuntos."""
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
        """Devuelve los tres pares ``(t, y)`` listos para entrenar o evaluar."""
        return {
            "train": (self.t_train, self.y_train),
            "val": (self.t_val, self.y_val),
            "test": (self.t_test, self.y_test),
        }

    def summary(self) -> pd.DataFrame:
        """Tabla con el tamaño y el rango temporal de cada subconjunto."""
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


class ErrorAnalyzer:
    """Utilidades para localizar en el tiempo los errores de un modelo."""

    @staticmethod
    def errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Error absoluto por variable con forma ``(n, 3)``."""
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
        """Primer tiempo en que el azúcar cae por debajo de ``frac * S0``."""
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
        """Resume el error máximo y su comportamiento antes/después del agotamiento.

        Las columnas permiten identificar ejemplos concretos: en qué instante se
        concentra el error, si el modelo sobreestima o subestima y cuánto cambia
        el MAE antes y después de que se agote el azúcar.
        """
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
