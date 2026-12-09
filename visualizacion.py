
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np

FIGURAS = Path("figuras")


COLORES: dict[str, str] = {
    "Mecanicista": "#4d4d4d",
    "Random Forest": "#009e73",
    "MLP": "#e69f00",
    "PINN": "#0072b2",
    "PINN inversa": "#cc79a7",
}
ESTILOS: dict[str, str] = {
    "Mecanicista": "--",
    "Random Forest": "-.",
    "MLP": ":",
    "PINN": "-",
    "PINN inversa": "-",
}

COLORES_LOTE: dict[str, str] = {
    "B1": "#0072b2", "B2": "#e69f00", "B3": "#009e73", "B4": "#cc79a7", "FB": "#d55e00",
}
COLORES_VAR: dict[str, str] = {"X": "#009e73", "S": "#e69f00", "P": "#0072b2"}

SERIES = [
    (0, "Biomasa X", "gX/L", "X"),
    (1, "Azúcar S", "gS/L", "S"),
    (2, "Etanol P", "gP/L", "P"),
]
NOMBRES_VAR = ("X", "S", "P")

DPI = 150
ESTILO = "seaborn-v0_8-whitegrid"


def configurar_estilo() -> None:
    plt.style.use(ESTILO)
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    })


def guardar_figura(fig: plt.Figure, nombre: str, carpeta: str | Path | None = None) -> Path:
    carpeta = Path(carpeta) if carpeta is not None else FIGURAS
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.png"
    fig.savefig(ruta, dpi=DPI, bbox_inches="tight")
    return ruta



def graficar_curva_y_mediciones(
    t_dense: np.ndarray,
    y_true: np.ndarray,
    t_obs: np.ndarray | None = None,
    y_obs: np.ndarray | None = None,
    titulo: str = "",
    nombre_archivo: str | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, (col, nombre, unidad, _) in zip(axes, SERIES):
        ax.plot(t_dense, y_true[:, col], color="black", lw=2, label="Curva exacta")
        if t_obs is not None and y_obs is not None:
            ax.scatter(t_obs, y_obs[:, col], color="black", s=30, zorder=3, label="Mediciones")
        ax.set_title(nombre); ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"Concentración ({unidad})")
        ax.legend(loc="best")
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_predicciones(
    t_dense: np.ndarray,
    y_true: np.ndarray,
    predicciones: dict[str, np.ndarray],
    titulo: str = "",
    nombre_archivo: str | None = None,
    referencia_label: str = "Referencia",
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (col, nombre, unidad, _) in zip(axes, SERIES):
        ax.plot(t_dense, y_true[:, col], color="black", lw=2.5, label=referencia_label)
        for nombre_modelo, pred in predicciones.items():
            ax.plot(t_dense, pred[:, col], ESTILOS.get(nombre_modelo, "-"),
                    color=COLORES.get(nombre_modelo, None), lw=1.7, label=nombre_modelo)
        ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"Concentración ({unidad})"); ax.set_title(nombre)
        ax.legend(fontsize=7)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_predicciones_lote(
    t_dense: np.ndarray,
    y_true: np.ndarray,
    predicciones: dict[str, np.ndarray],
    t_train: np.ndarray | None = None,
    y_train: np.ndarray | None = None,
    t_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    t_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    mask_train: np.ndarray | None = None,
    mask_val: np.ndarray | None = None,
    mask_test: np.ndarray | None = None,
    titulo: str = "",
    nombre_archivo: str | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (col, nombre, unidad, _) in zip(axes, SERIES):
        if y_true is not None:
            ax.plot(t_dense, y_true[:, col], color="black", lw=2.5, label="Observado", alpha=0.5)
        _scatter_masked(ax, t_train, y_train, col, mask_train, "Entrenamiento", "#333333", "o")
        _scatter_masked(ax, t_val, y_val, col, mask_val, "Validación", "#7f7f7f", "s")
        _scatter_masked(ax, t_test, y_test, col, mask_test, "Prueba", "#d62728", "^")
        for nombre_modelo, pred in predicciones.items():
            ax.plot(t_dense, pred[:, col], ESTILOS.get(nombre_modelo, "-"),
                    color=COLORES.get(nombre_modelo, None), lw=1.7, label=nombre_modelo)
        ax.axhline(0.0, color="gray", lw=0.5, ls=":")
        ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"Concentración ({unidad})"); ax.set_title(nombre)
        ax.legend(fontsize=7)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def _scatter_masked(ax, t, y, col, mask, label, color, marker) -> None:
    if t is None or y is None or len(t) == 0:
        return
    t = np.asarray(t); y = np.asarray(y)
    m = np.ones(len(t), dtype=bool) if mask is None else mask[:, col]
    m = m & np.isfinite(y[:, col])
    if m.any():
        ax.scatter(t[m], y[m, col], s=34, zorder=4, label=label, color=color, marker=marker)


def graficar_curvas_entrenamiento(history: dict[str, list[float]], best_epoch: int | None,
                                  titulo: str = "", nombre_archivo: str | None = None) -> plt.Figure:
    epocas = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].semilogy(epocas, np.maximum(history["datos"], 1e-20), label="Datos")
    axes[0].semilogy(epocas, np.maximum(history["CI"], 1e-20), label="Condición inicial")
    axes[0].semilogy(epocas, np.maximum(history["fisica"], 1e-20), label="Física")
    if best_epoch:
        axes[0].axvline(best_epoch, color="black", ls=":", label="Mejor época (val)")
    axes[0].set_xlabel("Época"); axes[0].set_ylabel("Pérdida (escala normalizada)")
    axes[0].set_title("Componentes de la pérdida"); axes[0].legend(fontsize=8); axes[0].grid(True, which="both", alpha=0.3)
    if history.get("val_epoca"):
        axes[1].semilogy(history["val_epoca"], np.maximum(history["val"], 1e-20), color="#0072b2", label="Validación")
        if best_epoch:
            axes[1].axvline(best_epoch, color="black", ls=":", label="Mejor época (val)")
    axes[1].set_xlabel("Época"); axes[1].set_ylabel("MSE de validación (normalizado)")
    axes[1].set_title("Pérdida de validación y parada temprana"); axes[1].legend(fontsize=8); axes[1].grid(True, which="both", alpha=0.3)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_diagnostico_entrenamiento(
    entrenadores: dict[str, Any],
    titulo: str = "Diagnóstico de entrenamiento",
    nombre_archivo: str | None = None,
) -> plt.Figure:
    """Train vs validación (izquierda) y componentes (derecha) por modelo.

    Responde a: ¿seguir entrenando o ya está sobreentrenado? La curva de
    validación que deja de bajar (o sube) mientras train sigue bajando indica
    sobreajuste; una ``best_epoch`` muy anterior al final confirma que la
    parada temprana ya actuó.
    """
    nombres = list(entrenadores)
    n = max(len(nombres), 1)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.9 * n), squeeze=False)
    for fila, nombre in enumerate(nombres):
        tr = entrenadores[nombre]
        h = tr.history
        epocas = np.arange(1, len(h.get("loss", [])) + 1)

        ax = axes[fila, 0]
        if epocas.size:
            ax.semilogy(epocas, np.maximum(np.asarray(h["datos"], float), 1e-20),
                        color="#0072b2", lw=1.6, label="Train (datos)")
        if len(h.get("val", [])):
            ax.semilogy(np.asarray(h["val_epoca"], float),
                        np.maximum(np.asarray(h["val"], float), 1e-20),
                        color="#d55e00", lw=1.6, label="Validación")
        best = getattr(tr, "best_epoch", None)
        stop = getattr(tr, "stopped_epoch", None)
        if best:
            ax.axvline(best, color="black", ls=":", lw=1.2, label=f"Mejor época ({best})")
        if stop:
            ax.axvline(stop, color="#d62728", ls="--", lw=1.2, label=f"Parada temprana ({stop})")
        ax.set_xlabel("Época"); ax.set_ylabel("MSE (normalizado)")
        ax.set_title(f"{nombre} — train vs validación")
        ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)

        ax = axes[fila, 1]
        if epocas.size:
            ax.semilogy(epocas, np.maximum(np.asarray(h["datos"], float), 1e-20),
                        color="#0072b2", label="Datos")
            ax.semilogy(epocas, np.maximum(np.asarray(h["CI"], float), 1e-20),
                        color="#009e73", label="Condición inicial")
            fisica = np.asarray(h.get("fisica", []), float)
            if fisica.size and np.any(fisica > 0):
                ax.semilogy(epocas, np.maximum(fisica, 1e-20),
                            color="#cc79a7", label="Física")
        ax.set_xlabel("Época"); ax.set_ylabel("Pérdida")
        ax.set_title(f"{nombre} — componentes")
        ax.legend(fontsize=7); ax.grid(True, which="both", alpha=0.3)

    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_rmse_vs_x(df, x_col: str, valor_col: str, std_col: str | None = None,
                       xlabel: str = "", ylabel: str = "RMSE medio (g/L)",
                       titulo: str = "", nombre_archivo: str | None = None,
                       xscale: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for metodo, sub in df.groupby("Método"):
        sub = sub.sort_values(x_col)
        x = sub[x_col].to_numpy(float); y = sub[valor_col].to_numpy(float)
        ax.plot(x, y, marker="o", color=COLORES.get(metodo, None), label=metodo, lw=1.6)
        if std_col and std_col in sub:
            s = sub[std_col].to_numpy(float)
            ax.fill_between(x, np.maximum(y - s, 0), y + s, color=COLORES.get(metodo, None), alpha=0.15)
    ax.set_xlabel(xlabel or x_col); ax.set_ylabel(ylabel)
    if titulo:
        ax.set_title(titulo)
    if xscale:
        ax.set_xscale(xscale)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_barras_rmse(df, cat_col: str, valor_col: str = "RMSE medio", std_col: str | None = "RMSE std",
                         titulo: str = "", nombre_archivo: str | None = None) -> plt.Figure:
    metodos = sorted(df["Método"].unique())
    cats = list(dict.fromkeys(df[cat_col]))
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(cats) * len(metodos) / 2 + 4), 4.8))
    ancho = 0.8 / max(len(metodos), 1)
    for i, metodo in enumerate(metodos):
        sub = df[df["Método"] == metodo].set_index(cat_col).reindex(cats)
        x = np.arange(len(cats)) + i * ancho
        err = sub[std_col].to_numpy(float) if std_col and std_col in sub else None
        ax.bar(x, sub[valor_col].to_numpy(float), width=ancho, label=metodo,
               color=COLORES.get(metodo, None), yerr=err, capsize=3)
    ax.set_xticks(np.arange(len(cats)) + ancho * (len(metodos) - 1) / 2)
    ax.set_xticklabels([str(c) for c in cats])
    ax.set_ylabel(valor_col)
    if titulo:
        ax.set_title(titulo)
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_error_temporal(t, errores: np.ndarray, t_agotamiento: float | None,
                            titulo: str = "", nombre_archivo: str | None = None,
                            semilog: bool = True) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (col, nombre, unidad, clave) in zip(axes, SERIES):
        e = np.maximum(errores[:, col], 1e-14)
        (ax.semilogy if semilog else ax.plot)(t, e, color=COLORES_VAR[clave])
        if t_agotamiento is not None and np.isfinite(t_agotamiento):
            ax.axvline(t_agotamiento, color="gray", ls="--", lw=1.2, label=f"Agotamiento ≈ {t_agotamiento:.2f} h")
        idx = int(np.argmax(errores[:, col]))
        ax.scatter(t[idx], e[idx], color="black", s=35, zorder=5, label=f"Máx en {t[idx]:.2f} h")
        ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"Error absoluto ({unidad})"); ax.set_title(nombre)
        ax.legend(fontsize=8)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_residuos_fisicos(t, residuos: dict[str, np.ndarray], nombre_archivo: str | None = None,
                              titulo: str = "Residuos físicos en el tiempo") -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    nombres = ["X", "S", "P"]
    for ax, col, nom in zip(axes, range(3), nombres):
        for modelo, res in residuos.items():
            ax.plot(t, np.maximum(np.abs(res[:, col]), 1e-14), color=COLORES.get(modelo, None),
                    label=modelo, lw=1.5, ls=ESTILOS.get(modelo, "-"))
        ax.set_yscale("log"); ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"|d{nom}/dt - f_{nom}|")
        ax.set_title(f"Residuo físico {nom}"); ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(titulo); fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_parametros_inversos(history: dict[str, list[float]], nombres_param: Iterable[str],
                                 referencia: dict[str, float] | None = None, inicial: dict[str, float] | None = None,
                                 titulo: str = "", nombre_archivo: str | None = None,
                                 referencia_label: str = "Referencia") -> plt.Figure:
    nombres_param = list(nombres_param)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for ax, nombre in zip(axes.flat, nombres_param):
        ax.plot(history.get(nombre, []), color="#0072b2", label="PINN inversa")
        if referencia and nombre in referencia:
            ax.axhline(referencia[nombre], color="black", ls="--", label=referencia_label)
        if inicial and nombre in inicial:
            ax.axhline(inicial[nombre], color="gray", ls=":", label="Inicial")
        ax.set_title(nombre); ax.set_xlabel("Época"); ax.set_ylabel("Valor"); ax.set_yscale("log")
        ax.legend(fontsize=7)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_matriz_correlacion(matriz: np.ndarray, etiquetas: list[str], nombre_archivo: str | None = None,
                                titulo: str = "Correlación entre parámetros estimados") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matriz, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(etiquetas))); ax.set_yticks(range(len(etiquetas)))
    ax.set_xticklabels(etiquetas, rotation=45, ha="right"); ax.set_yticklabels(etiquetas)
    for i in range(len(etiquetas)):
        for j in range(len(etiquetas)):
            ax.text(j, i, f"{matriz[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title(titulo); fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig


def graficar_lote_real(lote, titulo: str | None = None, nombre_archivo: str | None = None,
                       marcar_agotamiento: bool = True) -> plt.Figure:
    t = lote.t
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    datos = [(lote.X, "X", "gX/L", 0, "Biomasa X"), (lote.S, "S", "gS/L", 1, "Azúcar S"), (lote.P, "P", "gP/L", 2, "Etanol P")]
    s_min = 1.0
    t_ag = None
    mS = lote.mask[:, 1]; s_valid = lote.S[mS]; t_valid = t[mS]
    idx = np.flatnonzero(s_valid <= s_min)
    if idx.size:
        t_ag = float(t_valid[idx[0]])
    for ax, (arr, clave, unidad, col, nombre) in zip(axes, datos):
        color = COLORES_VAR[clave]
        m = lote.mask[:, col]
        ax.plot(t[m], arr[m], "-o", color=color, ms=4, label=nombre)
        if (~m).any():

            ax.scatter(t[~m], np.zeros((~m).sum()), color="red", marker="x", s=45, zorder=5, label="enmascarado")
        if (lote.flag_outlier[:, col]).any():
            f = lote.flag_outlier[:, col] & m
            ax.scatter(t[f], arr[f], facecolors="none", edgecolors="red", s=90, lw=1.5, label="outlier marcado")
        if lote.n[~m].size and clave == "S":
            pass
        if marcar_agotamiento and t_ag is not None:
            ax.axvline(t_ag, color="gray", ls="--", lw=1.0)
        ax.set_xlabel("Tiempo (h)"); ax.set_ylabel(f"Concentración ({unidad})"); ax.set_title(nombre); ax.legend(fontsize=7)
    titulo = titulo or f"Lote real {lote.nombre}"
    fig.suptitle(titulo + (f"  ·  agotamiento ≈ {t_ag:.2f} h" if t_ag else ""))
    fig.tight_layout()
    if nombre_archivo:
        guardar_figura(fig, nombre_archivo)
    return fig
