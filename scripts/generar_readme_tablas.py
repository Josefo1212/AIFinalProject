"""Genera tablas markdown para el README leyendo `results/*` (sin cifras tipeadas a mano).

Escribe `results/readme_tablas.md`. Verifica que cada imagen referenciada en
README exista (`scripts/verificar_imagenes.py` aparte).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _tabla_md(df: pd.DataFrame, floatfmt: int = 4) -> str:
    df = df.copy()
    for c in df.select_dtypes(include="number").columns:
        df[c] = df[c].map(lambda v: f"{v:.{floatfmt}f}" if pd.notna(v) else "—")
    return df.to_markdown(index=False)


def main() -> None:
    out = ["<!-- Tablas autogeneradas desde results/* por scripts/generar_readme_tablas.py; no editar a mano. -->", ""]

    resumen = RESULTS / "resumen.csv"
    if resumen.exists():
        df = pd.read_csv(resumen)
        out += ["## Tabla resumen final (results/resumen.csv)", "", _tabla_md(df), ""]

    lobo = RESULTS / "lobo_por_fold.csv"
    if lobo.exists():
        df = pd.read_csv(lobo)
        cols = ["RMSE X", "RMSE S", "RMSE P", "RMSE medio", "MAE medio", "RMSE_norm medio", "Violación física", "% negativos"]
        cols = [c for c in cols if c in df.columns]
        agg = df.groupby("Método")[cols].mean().reset_index().round(4)
        out += ["## LOBO por método (media entre folds × semillas)", "", _tabla_md(agg), ""]

    inv = RESULTS / "parametros_inversos.csv"
    if inv.exists():
        df = pd.read_csv(inv)
        k = [c for c in ["mu_max", "K_s", "Y_xs", "Y_ps", "alpha", "beta"] if c in df.columns]
        sub = df[df.get("nivel", "por lote") == "por lote"] if "nivel" in df else df
        agg = sub.groupby("lote")[k].agg(["mean", "std"]).round(4).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        out += ["## PINN inversa — parámetros por lote (media, dispersión)", "", _tabla_md(agg, 4), ""]

    crit = RESULTS / "criterios_exito.csv"
    if crit.exists():
        out += ["## Criterios de éxito (✅/❌)", "", pd.read_csv(crit).to_markdown(index=False), ""]

    destino = RESULTS / "readme_tablas.md"
    destino.write_text("\n".join(out), encoding="utf-8")
    print("Escrito", destino)


if __name__ == "__main__":
    main()
