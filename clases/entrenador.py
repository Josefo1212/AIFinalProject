"""Entrenamiento de MLP/PINN con pérdida de datos, CI y término físico."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from .dispositivo import resolve_device
from .modelo import FermentationModel
from .normalizador import Normalizer
from .red import FermentationNet


class NeuralTrainer:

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
        params: dict[str, Any] = dict(self.model.params)
        for nombre, parametro in self.log_params.items():

            params[nombre] = torch.exp(torch.clamp(parametro, -10.0, 10.0))
        return params

    def _physics_loss(self) -> torch.Tensor:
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
        prediccion = self.net(self.t_data)
        if self._masked:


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
        total, datos, ci, fisica = partes
        self.history["loss"].append(total)
        self.history["datos"].append(datos)
        self.history["CI"].append(ci)
        self.history["fisica"].append(fisica)
        for nombre, parametro in self.log_params.items():
            valor = torch.exp(torch.clamp(parametro, -10.0, 10.0)).detach()
            self.history[nombre].append(float(valor))

    def _validation_loss(self) -> float:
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
        self.best_val = float(valor)
        self.best_epoch = int(epoca)
        self._best_state = copy.deepcopy(self.net.state_dict())
        self._best_log = {
            nombre: parametro.detach().clone()
            for nombre, parametro in self.log_params.items()
        }

    def _restore_best(self) -> None:
        if self._best_state is None:
            return
        self.net.load_state_dict(self._best_state)
        for nombre, parametro in self.log_params.items():
            if nombre in self._best_log:
                with torch.no_grad():
                    parametro.copy_(self._best_log[nombre])

    def _polish(self) -> None:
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
        obs_limpia = np.where(mascara, observaciones, 0.0)
        self._masked = bool((~mascara).any())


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
        return {
            nombre: float(
                torch.exp(torch.clamp(parametro, -10.0, 10.0)).detach()
            )
            for nombre, parametro in self.log_params.items()
        }

    def physics_violation(self, n: int = 500, params: Mapping[str, Any] | None = None) -> float:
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
