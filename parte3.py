"""Parte 3 — evaluación sin fuga (LOBO) de los 4 métodos + PINN inversa en datos reales.

Protocolo declarado (aplicado IGUAL a todos los métodos):
- Partición **por lote completo** (Leave-One-Batch-Out sobre B1–B4). En cada
  fold, validación interna = un segundo lote (rotación test=Bi, val=B(i+1));
  train = los otros 2. Prueba evaluada **una sola vez** por fold.
- **Condición inicial conocida** ("se conoce el estado inicial"): el lote
  aporta SU PROPIA primera muestra como condición inicial; ningún lote tiene
  t=0; se reescala t'=t−t_primera. X0/S0/P0 por lote; si una variable está
  enmascarada en la primera muestra (p. ej. B2 S1) se usa su primer valor
  válido. Nunca se usa información de otro lote para la CI ni para la
  normalización. FB nunca entra al entrenamiento batch.
- **Normalizador ajustado solo con train** del fold.
- **Máscara por variable** (n,3); no se eliminan filas.

Métricas (g/L): RMSE y MAE por variable X,S,P y media; RMSE normalizado por
rango de train; violación física (VF) con **parámetros estimados**; %negativos.
En PINN inversa el "valor de referencia" es el ajuste mecanicista sobre TODOS
los lotes batch (no es una verdad absoluta; no se llama "true").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from clases import (
    FermentationModel,
    MechanisticFitter,
    NeuralTrainer,
    Normalizer,
    TreeBaseline,
)
from datos_reales import ESCALAS_REALES, LOTES_BATCH, LoteReal

NOMBRES_PARAM = list(MechanisticFitter.PARAM_NAMES)  # mu_max, K_s, Y_xs, Y_ps, alpha, beta
VARIABLES = ("X", "S", "P")

# rangos biológicamente razonables para el veredicto de identificabilidad
RANGOS_PLAUSIBLES: dict[str, tuple[float, float]] = {
    "mu_max": (0.05, 1.5), "K_s": (1e-3, 50.0), "Y_xs": (0.02, 0.5), "Y_ps": (0.2, 0.6),
    "alpha": (1e-3, 1.0), "beta": (1e-3, 1.0),
}

PROTOCOLO_CI = (
    "se conoce el estado inicial (protocolo declarado): cada lote aporta su "
    "propia primera muestra como condición inicial; t'=t−t_primera; misma regla "
    "para todos los métodos; el lote de prueba no aporta nada más que su CI; "
    "nunca se usa para estimar ni para normalizar."
)

CONFIG3: dict[str, Any] = {
    "epochs": 1000,
    "lbfgs": True,
    "lbfgs_max_iter": 80,
    "val_every": 25,
    "patience": 600,
    "n_collocation": 120,
    "lam": 1.0,
    "hidden_layers": 3,
    "width": 64,
    "lr": 1e-3,
    "rf_n_estimators": 200,
    "rf_max_depth": None,
    "lambda_candidates": [0.0, 0.01, 0.1, 1.0, 10.0, 100.0],
    "escasez_puntos": [3, 5, 8, 12],
    "ruido_niveles": [0.0, 0.02, 0.05, 0.1, 0.2],
    "seeds": [0, 1, 2],
    "modo_rapido": False,
}


def config(modo_rapido: bool = False, **kwargs: Any) -> dict[str, Any]:
    cfg = dict(CONFIG3)
    if modo_rapido:
        cfg.update(epochs=300, lbfgs_max_iter=30, n_collocation=60, patience=200, seeds=[0, 1])
    cfg.update(kwargs)
    return cfg


# ---------------------------------------------------------------------------
@dataclass
class Preparado:
    """Lote real re-escalado a t'=0 con máscara e IC."""

    nombre: str
    t: np.ndarray          # t' = t - t_primera, creciente, t'[0]=0
    y: np.ndarray          # (n,3) valores observados (NaN→0 donde mask=False se ignora)
    mask: np.ndarray       # (n,3) bool
    ic: np.ndarray         # (3,) condición inicial (X0,S0,P0)
    t_abs: np.ndarray      # tiempos originales
    y_obs_raw: np.ndarray  # (n,3) con NaN donde mask=False

    @property
    def t_max(self) -> float:
        return float(self.t.max())


def ic_de_lote(lote: LoteReal) -> np.ndarray:
    """CI conocida: primera muestra; variable enmascarada → primer valor válido."""
    x0 = float(lote.X[0])
    p0 = float(lote.P[0])
    s_valid = lote.S[lote.mask[:, 1]]
    s_valid = s_valid[np.isfinite(s_valid)]
    s0 = float(s_valid[0]) if s_valid.size else float("nan")
    return np.array([x0, s0, p0])


def preparar_lote(lote: LoteReal) -> Preparado:
    """Reescala a t'=0, rellena NaN con 0 (ignorados por máscara)."""
    t = lote.t - lote.t[0]
    y_raw = lote.y.copy()
    y_filled = np.where(lote.mask, np.nan_to_num(y_raw, nan=0.0), 0.0)
    return Preparado(
        nombre=lote.nombre, t=t, y=y_filled, mask=lote.mask.copy(),
        ic=ic_de_lote(lote), t_abs=lote.t.copy(), y_obs_raw=y_raw,
    )


def submuestrear(prep: Preparado, k: int, seed: int = 0, conservar_finales: bool = False) -> Preparado:
    """Submuestreo reproducible a k puntos; siempre conserva t'=0 (la CI)."""
    n = len(prep.t)
    k = int(max(2, min(k, n)))
    if k >= n:
        return prep
    rng = np.random.default_rng(seed)
    # índices equiespaciados + jitter reproducible, siempre incluye 0
    base = np.linspace(0, n - 1, k).round().astype(int)
    idx = np.sort(np.unique(np.concatenate([[0], base, rng.integers(0, n, size=max(0, k - len(base)))])))[:k]
    idx = np.sort(np.unique(np.concatenate([[0], idx])))
    if conservar_finales and (n - 1) not in idx:
        idx = np.sort(np.unique(np.concatenate([idx, [n - 1]])))
    return Preparado(
        nombre=prep.nombre, t=prep.t[idx], y=prep.y[idx], mask=prep.mask[idx],
        ic=prep.ic, t_abs=prep.t_abs[idx], y_obs_raw=prep.y_obs_raw[idx],
    )


# ---------------------------------------------------------------------------
def modelo_real(nombre_fold: str, params_train: np.ndarray | None = None) -> FermentationModel:
    """FermentationModel con escalas reales; X0/S0/P0 por protocolo de CI conocida."""
    p = dict(ESCALAS_REALES)
    if params_train is not None:
        p["X0"], p["S0"], p["P0"] = float(params_train[0]), float(params_train[1]), float(params_train[2])
    return FermentationModel(p)


def _pool(train: list[Preparado]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_all, y_all, m_all, b_all, ic = [], [], [], [], []
    for b, prep in enumerate(train):
        t_all.extend(prep.t); y_all.extend(prep.y); m_all.extend(prep.mask); b_all.extend([b] * len(prep.t)); ic.append(prep.ic)
    return np.array(t_all), np.array(y_all), np.array(m_all), np.array(b_all), np.array(ic)


def _normalizer_train(model: FermentationModel, train: list[Preparado], t_max: float) -> Normalizer:
    """Normalizer SOLO con datos de train (anti-fuga); t_max del train pooled."""
    t, y, m, _, _ = _pool(train)
    model.params["t_total"] = float(t_max)
    y_para_norm = np.where(m, y, np.nan)
    # escalas de X/P/S de train enmascarado; s_scale = S0 de train
    norm = Normalizer(model, np.where(m, y, 0.0))
    # recalcular x_scale/p_scale ignorando enmascarados
    xs = np.concatenate([p.y[p.mask[:, 0], 0] for p in train]) if train else np.array([model.params["X0"]])
    ps = np.concatenate([p.y[p.mask[:, 2], 2] for p in train]) if train else np.array([model.params["P0"]])
    norm.x_scale = max(float(np.max(xs)) if xs.size else model.params["X0"], norm.min_scale)
    norm.p_scale = max(float(np.max(ps)) if ps.size else model.params["P0"], norm.min_scale)
    norm.scales = np.array([norm.x_scale, norm.s_scale, norm.p_scale])
    norm.t_max = float(t_max)
    return norm


def rangos_train(train: list[Preparado]) -> np.ndarray:
    """Rango (max-min) por variable enmascarada en train (para RMSE normalizado)."""
    rangos = np.ones(3)
    for col in range(3):
        vals = np.concatenate([p.y[p.mask[:, col], col] for p in train]) if train else np.array([1.0])
        vals = vals[np.isfinite(vals)]
        rangos[col] = max(float(vals.max() - vals.min()), 1e-6) if vals.size else 1.0
    return rangos


# ---------------------------------------------------------------------------
def ajustar_mecanicista_real(model: FermentationModel, norm: Normalizer, train: list[Preparado]) -> MechanisticFitter:
    t, y, m, b, ic = _pool(train)
    fitter = MechanisticFitter(model, norm).fit(t, y, mask=m, batch=b, ic=ic)
    return fitter


def predecir_mecanicista_real(fitter: MechanisticFitter, prep: Preparado, t_eval: np.ndarray) -> np.ndarray:
    """Predice por lote con SU propia CI (protocolo conocido)."""
    t_eval = np.asarray(t_eval, float)
    est = dict(fitter.estimated_params)
    est["X0"], est["S0"], est["P0"] = prep.ic
    modelo = FermentationModel(est)
    grid = np.concatenate(([0.0], np.sort(np.unique(np.clip(t_eval, 0.0, None)))))
    grid = np.unique(grid)
    y_grid = modelo.simulate(grid)
    pos = np.searchsorted(grid, np.clip(t_eval, 0.0, None))
    return y_grid[pos]


def ajustar_rf_real(norm: Normalizer, train: list[Preparado], cfg: dict[str, Any], seed: int) -> TreeBaseline:
    t, y, m, _, _ = _pool(train)
    tb = TreeBaseline(n_estimators=cfg["rf_n_estimators"], random_state=seed, max_depth=cfg["rf_max_depth"])
    tb.fit(t, y, mask=m)
    return tb


def _ajustar_nn_real(model, norm, train, val, cfg, seed, physics, lam, learn_params=None, positive_output=None, lbfgs=None):
    t, y, m, b, ic = _pool(train)
    # validación interna: otro lote, no el de prueba
    if val is not None:
        tv, yv, mv = val.t, np.where(val.mask, val.y, np.nan), val.mask
        yv = np.where(mv, val.y_obs_raw, np.nan)
        validation_data = (tv, yv)
    else:
        validation_data = None
    tr = NeuralTrainer(
        model, norm, physics=physics, lam=lam, n_collocation=cfg["n_collocation"],
        epochs=cfg["epochs"], seed=seed, hidden_layers=cfg["hidden_layers"], width=cfg["width"],
        lr=cfg["lr"], lbfgs=cfg["lbfgs"] if lbfgs is None else lbfgs, lbfgs_max_iter=cfg["lbfgs_max_iter"],
        validation_data=validation_data, val_every=cfg["val_every"], patience=cfg["patience"],
        learn_params=learn_params, positive_output=positive_output, device="cpu",
    )
    tr.fit(t, y, mask=m, batch=b, ic=ic)
    return tr


def predecir_nn_real(modelo, prep: Preparado, t_eval: np.ndarray) -> np.ndarray:
    return np.asarray(modelo.predict(np.asarray(t_eval, float)), dtype=float)


# ---------------------------------------------------------------------------
def vf_numerica(predict_fn, params: dict[str, float], t_max: float, n: int = 300) -> float:
    """Violación física numérica (derivada por diferencias finitas) con params dados."""
    modelo = FermentationModel(params)
    t = np.linspace(0.0, t_max, n)
    y = np.asarray(predict_fn(t), dtype=float)
    dydt = np.gradient(y, t, axis=0)
    s_seguro = np.clip(y[:, 1], 0.0, None)
    fx, fs, fp = modelo.rhs(y[:, 0], s_seguro, y[:, 2], modelo.params)
    f = np.stack([np.asarray(fx, float), np.asarray(fs, float), np.asarray(fp, float)], axis=1)
    return float(np.mean(np.abs(dydt - f).sum(axis=1)))


def metricas_mascara(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray, rangos: np.ndarray) -> dict[str, float]:
    """RMSE/MAE por variable enmascarada + media + RMSE normalizado por rango. %negativos denso aparte."""
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float); mask = np.asarray(mask, bool)
    m = mask & np.isfinite(y_true)
    err = (y_pred - y_true)
    out: dict[str, float] = {}
    rmses, maes, rmses_norm = [], [], []
    for col, nom in enumerate(VARIABLES):
        mc = m[:, col]
        if mc.any():
            e = err[mc, col]
            rmse = float(np.sqrt(np.mean(e**2))); mae = float(np.mean(np.abs(e)))
        else:
            rmse = float("nan"); mae = float("nan")
        out[f"RMSE {nom}"] = rmse; out[f"MAE {nom}"] = mae
        out[f"RMSE_norm {nom}"] = rmse / rangos[col] if np.isfinite(rmse) else float("nan")
        rmses.append(rmse); maes.append(mae); rmses_norm.append(out[f"RMSE_norm {nom}"])
    out["RMSE medio"] = float(np.nanmean(rmses)); out["MAE medio"] = float(np.nanmean(maes))
    out["RMSE_norm medio"] = float(np.nanmean(rmses_norm))
    return out


def negatividad_densa(pred_dense: np.ndarray) -> float:
    return float(100.0 * np.mean(np.asarray(pred_dense, float) < 0.0))


# ---------------------------------------------------------------------------
def folds_lobo(lotes: dict[str, LoteReal], nombres: tuple[str, ...] = LOTES_BATCH):
    """Leave-One-Batch-Out. test=Bi, val=B(i+1 mod k), train=resto. FB excluido."""
    preps = {nom: preparar_lote(lotes[nom]) for nom in nombres}
    k = len(nombres)
    for i, test_nom in enumerate(nombres):
        val_nom = nombres[(i + 1) % k]
        train_noms = [n for n in nombres if n != test_nom and n != val_nom]
        yield {
            "test": test_nom, "val": val_nom, "train_noms": train_noms,
            "test_prep": preps[test_nom], "val_prep": preps[val_nom],
            "train": [preps[n] for n in train_noms],
        }


def assert_sin_fuga(fold: dict[str, Any]) -> None:
    """Test anti-fuga: ningún lote de prueba/validación aparece en train; normalizer solo train."""
    test_nom = fold["test"]; val_nom = fold["val"]
    train_noms = {p.nombre for p in fold["train"]}
    assert test_nom not in train_noms, f"FUGA: {test_nom} en train"
    assert val_nom not in train_noms, f"FUGA: {val_nom} en train"
    assert test_nom != val_nom, "test y val no pueden ser el mismo lote"
    assert LOTE_FEDBATCH not in train_noms, "FB nunca entra al entrenamiento batch"


LOTE_FEDBATCH = "FB"


# ---------------------------------------------------------------------------
def evaluar_fold(fold: dict[str, Any], cfg: dict[str, Any], seed: int = 0,
                 k_puntos: int | None = None, lam: float | None = None,
                 positive_output: bool | None = None, lbfgs: bool | None = None,
                 subseed: int = 0) -> list[dict[str, Any]]:
    """Entrena los 4 métodos en un fold LOBO y evalúa prueba una sola vez. Sin fuga."""
    assert_sin_fuga(fold)
    train = fold["train"]
    if k_puntos is not None:
        train = [submuestrear(p, k_puntos, seed=subseed) for p in train]
    test = fold["test_prep"]; val = fold["val_prep"]
    rangos = rangos_train(train)

    # escalas de train (promedio de lotes de train, nunca test)
    ic_train = np.array([p.ic for p in train])
    params_train = np.array([np.nanmean(ic_train, axis=0)])
    model = modelo_real(fold["test"], params_train.reshape(-1) if params_train.size else None)
    t_max = max(p.t_max for p in train)
    norm = _normalizer_train(model, train, t_max)
    model.params["t_total"] = float(t_max)

    lam = cfg["lam"] if lam is None else lam
    predicciones_densas = {}

    # --- mecanicista ---
    mec = ajustar_mecanicista_real(model, norm, train)
    t_obs_test = test.t
    # --- RF ---
    rf = ajustar_rf_real(norm, train, cfg, seed)
    # --- MLP ---
    mlp = _ajustar_nn_real(model, norm, train, val, cfg, seed, physics=False, lam=0.0, lbfgs=lbfgs)
    # --- PINN ---
    pinn = _ajustar_nn_real(model, norm, train, val, cfg, seed, physics=True, lam=lam,
                            positive_output=positive_output, lbfgs=lbfgs)

    t_grid = np.linspace(0.0, test.t_max, 300)
    preds_obs = {
        "Mecanicista": predecir_mecanicista_real(mec, test, t_obs_test),
        "Random Forest": rf.predict(t_obs_test),
        "MLP": mlp.predict(t_obs_test),
        "PINN": pinn.predict(t_obs_test),
    }
    preds_dense = {
        "Mecanicista": predecir_mecanicista_real(mec, test, t_grid),
        "Random Forest": rf.predict(t_grid),
        "MLP": mlp.predict(t_grid),
        "PINN": pinn.predict(t_grid),
    }
    est_mecanicista = mec.fitted_params
    est_pinn = {**model.params, **pinn.estimated_params}

    filas = []
    for nombre, pred in preds_obs.items():
        m = metricas_mascara(test.y_obs_raw, pred, test.mask, rangos)
        pd_ = preds_dense[nombre]
        m["% negativos"] = negatividad_densa(pd_)
        if nombre == "Mecanicista":
            m["Violación física"] = vf_numerica(lambda t: predecir_mecanicista_real(mec, test, t), {**model.params, **est_mecanicista, "X0": test.ic[0], "S0": test.ic[1], "P0": test.ic[2]}, test.t_max)
        elif nombre in ("MLP", "PINN"):
            modelo = mlp if nombre == "MLP" else pinn
            # VF con PARÁMETROS ESTIMADOS: kinéticos estimados por mecanicista en el mismo train;
            # para PINN inversa (si aplica) se añaden los aprendidos por la red. (Req. 4.1.)
            params_vf = {**model.params, **est_mecanicista, **(est_pinn if nombre == "PINN" else {}),
                         "X0": test.ic[0], "S0": test.ic[1], "P0": test.ic[2]}
            m["Violación física"] = float(modelo.physics_violation(params=params_vf))
        else:
            m["Violación física"] = float("nan")
        m["Método"] = nombre; m["test"] = test.nombre; m["val"] = val.nombre
        m["train"] = ",".join(p.nombre for p in train); m["seed"] = seed
        m["_pred_dense"] = pd_; m["_t_grid"] = t_grid
        filas.append(m)
    return filas


# ---------------------------------------------------------------------------
def corr_jacobiano(fitter: MechanisticFitter, nombres: list[str]) -> np.ndarray:
    """Correlación entre columnas del Jacobiano de least_squares (identificabilidad)."""
    jac = np.asarray(fitter.result.jac, float)
    k = len(nombres)
    C = np.eye(k)
    for i in range(k):
        for j in range(k):
            a, b = jac[:, i], jac[:, j]
            sa, sb = a.std(), b.std()
            if sa < 1e-12 or sb < 1e-12:
                C[i, j] = np.nan
            else:
                C[i, j] = float(np.corrcoef(a, b)[0, 1])
    return C


def profile_1d(fitter: MechanisticFitter, model: FermentationModel, nombre: str,
               factores: np.ndarray, train_preps: list[Preparado]) -> tuple[np.ndarray, np.ndarray]:
    """Perfil de la función de costo: fija `nombre` en factor×óptimo, re-optimiza el resto."""
    opt = fitter.fitted_params[nombre]
    t, y, m, b, ic = _pool(train_preps)
    nombres = [n for n in NOMBRES_PARAM if n != nombre]
    escalas = fitter.normalizer.scales
    grupos = []
    for bb in range(int(b.max()) + 1):
        idx = np.flatnonzero(b == bb)
        tb = t[idx]; o = np.argsort(tb); tb = tb[o]; grupos.append((tb - tb[0], np.where(m[idx][o], y[idx][o], 0.0), m[idx][o], ic[bb]))
    # grupos (t_rel, obs, mask, ic)
    def costo_fijado(valor_fijo: float) -> float:
        def resid(theta_free):
            params = dict(fitter.estimated_params); params[nombre] = valor_fijo
            for n, v in zip(nombres, np.exp(theta_free)):
                params[n] = float(v)
            piezas = []
            modelo = FermentationModel(params)
            for tb_rel, obs_b, masc_b, ic_b in grupos:
                modelo.params = {**params, "X0": float(ic_b[0]), "S0": float(ic_b[1]), "P0": float(ic_b[2])}
                try:
                    y_sim = modelo.simulate(tb_rel)
                except Exception:
                    return np.full(int(m.sum()), 1e3)
                piezas.append(((y_sim - obs_b) / escalas)[masc_b])
            r = np.concatenate(piezas)
            return r if np.all(np.isfinite(r)) else np.full(len(r), 1e3)
        theta0 = np.log([fitter.fitted_params[n] for n in nombres])
        sol = least_squares(resid, theta0, max_nfev=150, method="trf")
        return float(np.sum(sol.fun**2))
    xs = opt * factores
    ys = np.array([costo_fijado(x) for x in xs])
    return xs, ys


# ---------------------------------------------------------------------------
def ajustar_inversa_real(model: FermentationModel, norm: Normalizer, prep: Preparado | None,
                         train: list[Preparado] | None, cfg: dict[str, Any], seed: int,
                         referencia: dict[str, float] | None = None) -> dict[str, Any]:
    """PINN inversa en datos reales. Por lote (prep) o pooled (train)."""
    tr = _ajustar_nn_real(model, norm, train if train is not None else [prep], None, cfg, seed,
                          physics=True, lam=cfg["lam"], learn_params=NOMBRES_PARAM)
    est = tr.estimated_params
    params = {n: est.get(n, model.params[n]) for n in NOMBRES_PARAM}
    error_rel = {}
    if referencia is not None:
        for n in NOMBRES_PARAM:
            ref = referencia.get(n, float("nan"))
            error_rel[n] = float(100.0 * (params[n] - ref) / ref) if np.isfinite(ref) and ref != 0 else float("nan")
    return {
        "params": params, "error_rel": error_rel, "trainer": tr,
        "history": tr.history, "initial": tr.initial_params,
    }


# ---------------------------------------------------------------------------
# Experimentos sintéticos (verdad conocida)
# ---------------------------------------------------------------------------
def entrenar_metodos_sintetico(model: FermentationModel, split, norm: Normalizer, seed: int,
                               cfg: dict[str, Any], lam: float | None = None,
                               positive_output: bool | None = None, lbfgs: bool | None = None) -> dict[str, Any]:
    """Los 4 métodos sobre un split sintético mono-lote (interfaz fit/predict)."""
    lam = cfg["lam"] if lam is None else lam
    mec = MechanisticFitter(model, norm).fit(split.t_train, split.y_train)
    rf = TreeBaseline(n_estimators=cfg["rf_n_estimators"], random_state=seed, max_depth=cfg["rf_max_depth"]).fit(split.t_train, split.y_train)
    comun = dict(
        model=model, normalizer=norm, epochs=cfg["epochs"], seed=seed,
        hidden_layers=cfg["hidden_layers"], width=cfg["width"], lr=cfg["lr"],
        lbfgs=cfg["lbfgs"] if lbfgs is None else lbfgs, lbfgs_max_iter=cfg["lbfgs_max_iter"],
        validation_data=(split.t_val, split.y_val), val_every=cfg["val_every"], patience=cfg["patience"],
        n_collocation=cfg["n_collocation"], device="cpu",
    )
    mlp = NeuralTrainer(physics=False, lam=0.0, positive_output=positive_output, **comun).fit(split.t_train, split.y_train)
    pinn = NeuralTrainer(physics=True, lam=lam, n_collocation=cfg["n_collocation"],
                         positive_output=positive_output, **{k: v for k, v in comun.items() if k != "n_collocation"}).fit(split.t_train, split.y_train)
    return {"Mecanicista": mec, "Random Forest": rf, "MLP": mlp, "PINN": pinn}


def experimento_ruido_sintetico(model: FermentationModel, niveles: list[float], seeds: list[int],
                                cfg: dict[str, Any], n_puntos: int = 16) -> list[dict[str, Any]]:
    """Sweep de ruido 0/2/5/10/20 % en sintético con verdad conocida; 4 métodos + bandas."""
    from clases import SyntheticDataGenerator, MeasurementSplit
    t_dense = np.linspace(0.0, model.params["t_total"], 300)
    y_true = model.simulate(t_dense)
    filas = []
    for ruido in niveles:
        for seed in seeds:
            gen = SyntheticDataGenerator(model, seed=1000 + seed)
            t_obs, y_obs = gen.sample(n_puntos, noise_level=ruido)
            split = MeasurementSplit(t_obs, y_obs)
            norm = Normalizer(model, split.y_train)
            modelos = entrenar_metodos_sintetico(model, split, norm, seed, cfg)
            for nombre, mdl in modelos.items():
                pred = mdl.predict(t_dense)
                rmse = np.sqrt(np.mean((pred - y_true) ** 2, axis=0))
                filas.append({"Método": nombre, "ruido": ruido, "seed": seed,
                              "RMSE medio": float(rmse.mean()), "RMSE X": float(rmse[0]),
                              "RMSE S": float(rmse[1]), "RMSE P": float(rmse[2]),
                              "% negativos": float(100.0 * np.mean(pred < 0.0))})
    return filas


def experimento_extrapolacion_sintetico(model: FermentationModel, t_max_train: float, cfg: dict[str, Any],
                                        n_puntos: int = 16, seed: int = 0, ruido: float = 0.0) -> list[dict[str, Any]]:
    """Entrena en t≤t_max_train (12 h) y evalúa en todo el lote (36 h)."""
    from clases import SyntheticDataGenerator, MeasurementSplit
    t_total = model.params["t_total"]
    t_dense = np.linspace(0.0, t_total, 300)
    y_true = model.simulate(t_dense)
    gen = SyntheticDataGenerator(model, seed=1000 + seed)
    t_obs, y_obs = gen.sample(n_puntos, noise_level=ruido, t_max_train=t_max_train)
    split = MeasurementSplit(t_obs, y_obs)
    norm = Normalizer(model, split.y_train)
    modelos = entrenar_metodos_sintetico(model, split, norm, seed, cfg)
    # evaluar separado: interpolación (t≤t_max_train) vs extrapolación (t>t_max_train)
    filas = []
    for nombre, mdl in modelos.items():
        pred = mdl.predict(t_dense)
        for zona, m in (("interp", t_dense <= t_max_train + 1e-9), ("extrap", t_dense > t_max_train + 1e-9)):
            e = pred[m] - y_true[m]
            filas.append({"Método": nombre, "zona": zona, "t_max_train": t_max_train,
                          "RMSE medio": float(np.sqrt(np.mean(e**2)).mean()),
                          "RMSE X": float(np.sqrt(np.mean(e[:, 0] ** 2))),
                          "RMSE S": float(np.sqrt(np.mean(e[:, 1] ** 2))),
                          "RMSE P": float(np.sqrt(np.mean(e[:, 2] ** 2)))})
        # curva predicha completa para la figura
        filas[-1]["_pred"] = pred; filas[-1]["_t_dense"] = t_dense; filas[-1]["_y_true"] = y_true
    return filas
