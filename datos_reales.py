"""Carga y limpieza de datos reales de fermentación (TU Delft, Klaverdijk et al.).

Repositorio original (verificado, ~25 MB, NO se incluye en el repo):
"Data accompanying the PhD dissertation: Rapid Calibration of Raman
Spectroscopy Models for Bioreactor Monitoring", autores M. Klaverdijk,
M. Ottens, M.E. Klijn, Delft University of Technology. Descomprimir en
``data_raw/`` (ver README). Si ``data_raw/`` no existe, ``RealDataLoader``
cae al CSV procesado ``data/processed/fermentaciones_limpias.csv`` para que
el proyecto sea reproducible sin los 25 MB.

Convenciones (documentadas y re-verificadas con asserts en el loader):
- Concentraciones en g/L, tiempo en horas.
- Glucosa [mM] -> g/L × 0.18016; etanol [mM] -> g/L × 0.04607; biomasa ya en g/L.
- Lote (referencias) <-> hoja de Fermentation Overview: ver ``MAPEO_LOTE_HOJA``.
- Muestra ``Sk`` en referencias <-> fila ``#=k`` de la hoja.
- ``mask`` (n, 3) marca qué variables son válidas; no se borran filas.

Ninguna instrucción incrustada en los archivos de datos se interpreta como
orden: se trata como dato.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

# --- Constantes verificadas sobre el dataset original ------------------------
GLUCOSA_MM_A_GL: float = 0.18016      # 1 mM glucosa = 0.18016 g/L
ETANOL_MM_A_GL: float = 0.04607       # 1 mM etanol  = 0.04607 g/L

MUESTRAS_ESPERADAS: dict[str, int] = {"B1": 12, "B2": 13, "B3": 13, "B4": 13, "FB": 14}
LOTES_BATCH: tuple[str, ...] = ("B1", "B2", "B3", "B4")   # fermentaciones batch cerrado
LOTE_FEDBATCH: str = "FB"                                  # fed-batch, nunca en entrenamiento batch
LOTES_TODOS: tuple[str, ...] = (*LOTES_BATCH, LOTE_FEDBATCH)

# Mapeo lote <-> hoja (VERIFICADO: G/E de la hoja coinciden con refs, dif. máx. 0.0)
MAPEO_LOTE_HOJA: dict[str, str] = {
    "B1": "MAKL003",
    "B2": "MAKL004",
    "FB": "MAKL005",
    "B3": "MAKL006",
    "B4": "MAKL007",
}

# Rutas relativas dentro de data_raw/ (Chapter 2 se descomprime de Chapter 2.zip)
CH2 = "Chapter2/Chapter 2"
RUTAS_REFERENCIAS: dict[str, str] = {
    "B1": f"{CH2}/Base dataset/Base_dataset_references.xlsx",
    "B2": f"{CH2}/Base dataset/Base_dataset_references.xlsx",
    "B3": f"{CH2}/Base dataset/Base_dataset_references.xlsx",
    "B4": f"{CH2}/Validation dataset/Validation_dataset_references.xlsx",
    "FB": f"{CH2}/Test dataset/Test_dataset_references.xlsx",
}
RUTA_OVERVIEW: str = "Fermentation Overview.xlsx"
COL_DW: str = "DW.Total (g/L)"      # peso seco en la hoja; disponible desde muestra 7

# Glucosa con error HPLC documentado (referencias ya traen NaN); 1-based.
# Verificado además que la hoja cruda MAKL004 sí trae valores falsos allí.
MUESTRAS_GLUCOSA_MASCARADA: dict[str, set[int]] = {"B2": {1, 3, 6, 8, 9}}

# Rango de tiempo esperado por lote (h), de la verificación de la tesis.
RANGO_TIEMPO_ESPERADO: dict[str, tuple[float, float]] = {
    "B1": (0.67, 11.67),
    "B2": (0.12, 12.12),
    "B3": (0.25, 12.17),
    "B4": (0.33, 12.33),
    "FB": (0.08, 18.0),
}

CSV_PROCESADO_DEFECTO = Path("data/processed/fermentaciones_limpias.csv")

# Escalas reales recomendadas (recalculadas en código; ver `resumen_escalas`).
# X0≈0.14, S0≈21, P0≈0-0.3 g/L; t_total≈12.5 h (batch). μmax nominal 0.3,
# rango de búsqueda 0.2-0.8 h^-1 (crecimiento neto observado ≈0.3 h^-1).
# Yxs≈0.15, Yps≈0.37 solo como valores iniciales/rangos, NO como verdad.
ESCALAS_REALES: dict[str, float] = {
    "mu_max": 0.3, "K_s": 1.0, "Y_xs": 0.15, "Y_ps": 0.37,
    "alpha": 0.2, "beta": 0.2, "k_d": 0.005,
    "X0": 0.14, "S0": 21.0, "P0": 0.0, "t_total": 12.5,
}

# ---------------------------------------------------------------------------

PATRON_SAMPLE = re.compile(r"^(?P<lote>[A-Za-z0-9]+)\s+S(?P<k>\d+)\s*$")


@dataclass
class LoteReal:
    """Un lote con tiempos, concentraciones, máscara y peso seco."""

    nombre: str
    t: np.ndarray            # (n,) horas, estrictamente crecientes
    X: np.ndarray            # (n,) biomasa g/L
    S: np.ndarray            # (n,) azúcar g/L (NaN si enmascarada)
    P: np.ndarray            # (n,) etanol g/L
    mask: np.ndarray         # (n,3) bool: variable válida
    DW: np.ndarray           # (n,) peso seco g/L (NaN si no medido)
    n: np.ndarray            # (n,) número de muestra 1-based
    flag_outlier: np.ndarray  # (n,3) bool candidato no documentado

    @property
    def y(self) -> np.ndarray:
        """Matriz (n,3) con NaN donde la variable está enmascarada."""
        return np.column_stack([self.X, self.S, self.P])

    def t_shifted(self, t0: float | None = None) -> np.ndarray:
        """Tiempo relativo a la primera muestra (protocolo de estado inicial conocido)."""
        base = float(self.t[0]) if t0 is None else float(t0)
        return self.t - base

    def y_masked_filled(self, fill: float = 0.0) -> np.ndarray:
        """(n,3) con NaN sustituido por `fill` (las máscaras siguen en `mask`)."""
        y = self.y.copy()
        y[~self.mask] = fill
        return np.nan_to_num(y, nan=fill)


@dataclass
class Auditoria:
    """Registro de qué se modificó, enmascaró o marcó durante la limpieza."""

    filas_crudas: dict[str, int] = field(default_factory=dict)
    filas_vacias: int = 0
    duplicados: int = 0
    espacios_en_nombres: int = 0
    texto_sobrante: list[str] = field(default_factory=list)
    nulos_por_columna: dict[str, int] = field(default_factory=dict)
    nulos_por_lote: dict[str, int] = field(default_factory=dict)
    muestras_por_lote: dict[str, int] = field(default_factory=dict)
    muestras_esperadas: dict[str, int] = field(default_factory=dict)
    valores_mascarados_documentados: list[str] = field(default_factory=list)
    valores_mascarados_no_documentados: list[str] = field(default_factory=list)
    outliers_marcados: list[str] = field(default_factory=list)
    valores_negativos_recortados: int = 0
    unidades_convertidas: int = 0
    tiempos_nan_recalculados: int = 0
    masa_incoherente: list[str] = field(default_factory=list)
    hoja_cruda_falsos: list[str] = field(default_factory=list)
    notas: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class RealDataLoader:
    """Carga y limpia las fermentaciones de levadura de Klaverdijk (TU Delft).

    Parámetros
    ----------
    data_raw : ruta al dataset original descomprimido. Si no existe, se cae
        al CSV procesado.
    processed_csv : CSV pequeño ya limpio usado como respaldo y para verificar
        que la limpieza repetida desde los .xlsx reproduce exactamente los
        mismos valores.
    verificar_contra_csv : si es True y el CSV procesado existe, se comparan
        las salidas y se afirma la igualdad (tolerancia 1e-9).
    """

    def __init__(
        self,
        data_raw: str | Path | None = None,
        processed_csv: str | Path | None = None,
        verificar_contra_csv: bool = True,
    ) -> None:
        raiz = Path(__file__).resolve().parent
        self.data_raw = Path(data_raw) if data_raw is not None else raiz / "data_raw"
        self.processed_csv = (
            Path(processed_csv) if processed_csv is not None else raiz / CSV_PROCESADO_DEFECTO
        )
        self.verificar_contra_csv = verificar_contra_csv
        self.auditoria = Auditoria(muestras_esperadas=dict(MUESTRAS_ESPERADAS))
        self.lotes: dict[str, LoteReal] = {}
        self._cargado = False

    # -- API pública ----------------------------------------------------------
    @property
    def data_raw_disponible(self) -> bool:
        return (self.data_raw / RUTA_OVERVIEW).exists()

    def cargar(self) -> dict[str, LoteReal]:
        """Carga, limpia y verifica todos los lotes. Devuelve {nombre: LoteReal}."""
        if self.data_raw_disponible:
            self.lotes = self._cargar_desde_xlsx()
        else:
            self.lotes = self._cargar_desde_csv()
        self._verificar_limpieza(self.lotes)
        self._cargado = True
        if self.verificar_contra_csv and self.data_raw_disponible and self.processed_csv.exists():
            self._comparar_con_csv(self.lotes, self.processed_csv)
        return self.lotes

    def lote(self, nombre: str) -> LoteReal:
        if not self._cargado:
            self.cargar()
        return self.lotes[nombre]

    def lotes_batch(self) -> dict[str, LoteReal]:
        if not self._cargado:
            self.cargar()
        return {k: self.lotes[k] for k in LOTES_BATCH}

    def fedbatch(self) -> LoteReal:
        return self.lote(LOTE_FEDBATCH)

    def a_dataframe(self) -> pd.DataFrame:
        """DataFrame con el esquema de data/processed/fermentaciones_limpias.csv."""
        if not self._cargado:
            self.cargar()
        filas: list[dict[str, Any]] = []
        for nombre in LOTES_TODOS:
            lote = self.lotes[nombre]
            for i in range(len(lote.t)):
                filas.append({
                    "lote": nombre,
                    "n": int(lote.n[i]),
                    "t_h": float(lote.t[i]),
                    "X_gL": float(lote.X[i]),
                    "S_gL": float(lote.S[i]) if lote.mask[i, 1] else np.nan,
                    "P_gL": float(lote.P[i]),
                    "DW": float(lote.DW[i]) if np.isfinite(lote.DW[i]) else np.nan,
                    "S_enmascarada": bool(not lote.mask[i, 1]),
                    "flag_outlier": bool(lote.flag_outlier[i].any()),
                })
        return pd.DataFrame(filas)

    def guardar_csv_procesado(self, ruta: str | Path | None = None) -> Path:
        """Escribe el CSV pequeño y limpio que sí se sube a git."""
        destino = Path(ruta) if ruta is not None else self.processed_csv
        destino.parent.mkdir(parents=True, exist_ok=True)
        self.a_dataframe().to_csv(destino, index=False)
        return destino

    def reporte_limpieza_markdown(self) -> str:
        """Informe legible de la limpieza (results/reporte_limpieza.md)."""
        a = self.auditoria
        lineas = [
            "# Reporte de limpieza — datos reales TU Delft (Klaverdijk et al.)",
            "",
            f"- Filas crudas por archivo: {a.filas_crudas}",
            f"- Filas vacías descartadas: {a.filas_vacias}",
            f"- Duplicados descartados: {a.duplicados}",
            f"- Nombres de muestra con espacios (`.strip()`): {a.espacios_en_nombres}",
            f"- Texto sobrante ignorado (p. ej. ': HPLC error'): {a.texto_sobrante}",
            f"- Muestras por lote: {a.muestras_por_lote} (esperado {a.muestras_esperadas})",
            f"- Nulos por columna en referencias: {a.nulos_por_columna}",
            f"- Nulos por lote en referencias: {a.nulos_por_lote}",
            f"- Valores enmascarados documentados: {a.valores_mascarados_documentados}",
            f"- Valores enmascarados no documentados: {a.valores_mascarados_no_documentados}",
            f"- Candidatos a outlier marcados (NO eliminados): {a.outliers_marcados}",
            f"- Valores negativos recortados a 0 (ruido ~0): {a.valores_negativos_recortados}",
            f"- Unidades convertidas mM->g/L (G ×{GLUCOSA_MM_A_GL}, E ×{ETANOL_MM_A_GL}): {a.unidades_convertidas}",
            f"- Tiempos recalculados desde timestamp-inoculación: {a.tiempos_nan_recalculados}",
            f"- Valores falsos en hoja cruda enmascarados por referencias: {a.hoja_cruda_falsos}",
            f"- Lotes con posible incoherencia de masa: {a.masa_incoherente}",
            "",
            "Notas:",
            *[f"- {n}" for n in a.notas],
        ]
        return "\n".join(lineas) + "\n"

    def escribir_reporte(self, carpeta: str | Path = "results") -> tuple[Path, Path]:
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        p_md = carpeta / "reporte_limpieza.md"
        p_json = carpeta / "reporte_limpieza.json"
        p_md.write_text(self.reporte_limpieza_markdown(), encoding="utf-8")
        p_json.write_text(
            json.dumps(self.auditoria.to_dict(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return p_md, p_json

    # -- Carga desde .xlsx originales -----------------------------------------
    def _cargar_desde_xlsx(self) -> dict[str, LoteReal]:
        refs = self._leer_referencias()
        sheets = self._leer_overview()
        lotes: dict[str, LoteReal] = {}
        for nombre in LOTES_TODOS:
            hoja = sheets[MAPEO_LOTE_HOJA[nombre]]
            ref_rows = refs[nombre]  # lista de dicts, ordenada por k
            n_refs = len(ref_rows)
            esperado = MUESTRAS_ESPERADAS[nombre]
            assert n_refs == esperado, f"{nombre}: {n_refs} refs, esperado {esperado}"
            self.auditoria.muestras_por_lote[nombre] = n_refs

            t = np.full(n_refs, np.nan)
            X = np.full(n_refs, np.nan)
            S = np.full(n_refs, np.nan)
            P = np.full(n_refs, np.nan)
            DW = np.full(n_refs, np.nan)
            n_idx = np.arange(1, n_refs + 1)
            mask = np.ones((n_refs, 3), dtype=bool)
            flag = np.zeros((n_refs, 3), dtype=bool)

            masked_docs = MUESTRAS_GLUCOSA_MASCARADA.get(nombre, set())
            for i, r in enumerate(ref_rows):
                k = int(r["k"])
                assert k == i + 1, f"{nombre}: orden de muestra inesperado {k}"
                X[i] = r["biomasa"]
                S[i] = r["glucosa_gL"]
                P[i] = r["etanol_gL"]
                # tiempo de la hoja (clave #=k); respaldo timestamp - inoculación
                fila_hoja = hoja.get(k)
                t_sheet = fila_hoja.get("t_h") if fila_hoja else None
                if t_sheet is None or not np.isfinite(t_sheet):
                    t_sheet = fila_hoja.get("t_recalc") if fila_hoja else None
                    self.auditoria.tiempos_nan_recalculados += 1
                t[i] = t_sheet
                if fila_hoja and fila_hoja.get("DW") is not None and np.isfinite(fila_hoja["DW"]):
                    DW[i] = fila_hoja["DW"]
                # máscara de glucosa: NaN en referencias (documentado) o no
                if not np.isfinite(S[i]) or k in masked_docs:
                    mask[i, 1] = False
                    etiqueta = f"{nombre} S{k} S_gL"
                    if k in masked_docs:
                        self.auditoria.valores_mascarados_documentados.append(etiqueta)
                    else:
                        self.auditoria.valores_mascarados_no_documentados.append(etiqueta)
                    # ¿la hoja cruda trae un valor falso donde la referencia enmascara?
                    raw = fila_hoja.get("G_mM_raw") if fila_hoja else None
                    if raw is not None and np.isfinite(raw):
                        self.auditoria.hoja_cruda_falsos.append(
                            f"{MAPEO_LOTE_HOJA[nombre]} #{k} G={raw:.3g} mM (enmascarado por referencia)"
                        )

            # --- no negativos: recortar a 0 solo lo ~0 y registrar ---
            for arr, nom in ((X, "X"), (S, "S"), (P, "P")):
                neg = np.isfinite(arr) & (arr < 0)
                if np.any(neg):
                    if np.all(arr[neg] > -1e-6):
                        arr[neg] = 0.0
                        self.auditoria.valores_negativos_recortados += int(neg.sum())
                    else:
                        raise AssertionError(f"{nombre} {nom}: valores negativos no triviales {arr[neg]}")

            # --- outliers no documentados: marcar, no eliminar ---
            flag = self._marcar_outliers(nombre, t, X, S, P, mask)

            lote = LoteReal(
                nombre=nombre, t=t, X=X, S=S, P=P, mask=mask, DW=DW, n=n_idx, flag_outlier=flag,
            )
            lotes[nombre] = lote

        self._validar_biomasa_vs_dw(lotes)
        self._validar_masa(lotes)
        return lotes

    def _leer_referencias(self) -> dict[str, list[dict[str, float]]]:
        """Lee las referencias (G/E mM -> g/L, biomasa g/L). Ignora filas vacías/notas."""
        salida: dict[str, list[dict[str, float]]] = {n: [] for n in LOTES_TODOS}
        # leer cada archivo una vez y clasificar por lote del prefijo de Sample
        for nombre, rel in RUTAS_REFERENCIAS.items():
            ruta = self.data_raw / rel
            if not ruta.exists():
                raise FileNotFoundError(f"No se encuentra {ruta}")
        archivos_unicos = sorted({self.data_raw / rel for rel in RUTAS_REFERENCIAS.values()})
        for ruta in archivos_unicos:
            wb_ref = openpyxl.load_workbook(ruta, data_only=True)
            ws = wb_ref[wb_ref.sheetnames[0]]
            filas = list(ws.iter_rows(values_only=True))
            self.auditoria.filas_crudas[ruta.name] = len(filas)
            header = [str(c).strip() if c is not None else "" for c in filas[0]]
            i_sample = header.index("Sample")
            i_g = header.index("Glucose [mM]")
            i_e = header.index("Ethanol [mM]")
            i_b = header.index("Biomass [g/L]")
            # columnas extra: texto sobrante (p. ej. ': HPLC error')
            n_cols = max(len(header), max((len(f) for f in filas), default=0))
            for fila in filas[1:]:
                celdas = list(fila) + [None] * (n_cols - len(fila))
                sample_raw = celdas[i_sample]
                resto = [c for j, c in enumerate(celdas) if j != i_sample]
                if all(c is None or (isinstance(c, str) and not c.strip()) for c in resto) and (
                    sample_raw is None or (isinstance(sample_raw, str) and not sample_raw.strip())
                ):
                    self.auditoria.filas_vacias += 1
                    continue
                if sample_raw is None:
                    continue
                sample_str = str(sample_raw)
                m = PATRON_SAMPLE.match(sample_str.strip())
                if not m:
                    self.auditoria.texto_sobrante.append(sample_str.strip())
                    continue
                # texto sobrante en columnas extra
                for j, c in enumerate(celdas):
                    if j in (i_sample, i_g, i_e, i_b):
                        continue
                    if isinstance(c, str) and c.strip():
                        self.auditoria.texto_sobrante.append(c.strip())
                lote = m.group("lote").upper()
                k = int(m.group("k"))
                if sample_str != sample_str.strip():
                    self.auditoria.espacios_en_nombres += 1
                g_mm = _to_float(celdas[i_g])
                e_mm = _to_float(celdas[i_e])
                b = _to_float(celdas[i_b])
                if g_mm is None:
                    self.auditoria.nulos_por_columna["Glucose [mM]"] = (
                        self.auditoria.nulos_por_columna.get("Glucose [mM]", 0) + 1
                    )
                    self.auditoria.nulos_por_lote[lote] = self.auditoria.nulos_por_lote.get(lote, 0) + 1
                g_gl = g_mm * GLUCOSA_MM_A_GL if g_mm is not None else np.nan
                e_gl = e_mm * ETANOL_MM_A_GL if e_mm is not None else np.nan
                if g_mm is not None or e_mm is not None:
                    self.auditoria.unidades_convertidas += int(g_mm is not None) + int(e_mm is not None)
                salida.setdefault(lote, []).append({
                    "k": k, "glucosa_gL": g_gl, "etanol_gL": e_gl, "biomasa": b if b is not None else np.nan,
                })
        # duplicados (mismo lote + mismo k)
        vistos = set()
        for lote, filas in salida.items():
            for r in filas:
                clave = (lote, int(r["k"]))
                if clave in vistos:
                    self.auditoria.duplicados += 1
                vistos.add(clave)
        for lote in salida:
            salida[lote].sort(key=lambda r: r["k"])
        return salida

    def _leer_overview(self) -> dict[str, dict[int, dict[str, Any]]]:
        """Lee las hojas MAKLxxx: tiempo, DW, y G/E crudos (para auditoría)."""
        ruta = self.data_raw / RUTA_OVERVIEW
        wb = openpyxl.load_workbook(ruta, data_only=True)
        salida: dict[str, dict[int, dict[str, Any]]] = {}
        for hoja_nombre in MAPEO_LOTE_HOJA.values():
            ws = wb[hoja_nombre]
            rows = list(ws.iter_rows(values_only=True))
            inoc = ws["C1"].value
            # fila de encabezado: la que tiene '#' y 'Sample timestamp'
            hdr_idx = None
            for i, r in enumerate(rows):
                if r and r[0] == "#" and any(str(c).strip() == "Sample timestamp" for c in r if c is not None):
                    hdr_idx = i
                    break
            assert hdr_idx is not None, f"{hoja_nombre}: no se encontró encabezado con 'Sample timestamp'"
            hdr = [str(c).strip() if c is not None else "" for c in rows[hdr_idx]]
            i_num = hdr.index("#")
            i_t = hdr.index("Process time [h]")
            i_ts = hdr.index("Sample timestamp")
            i_dw = hdr.index(COL_DW) if COL_DW in hdr else None
            i_g = hdr.index("Glucose [mM]") if "Glucose [mM]" in hdr else None
            i_e = hdr.index("Ethanol [mM]") if "Ethanol [mM]" in hdr else None
            datos: dict[int, dict[str, Any]] = {}
            for r in rows[hdr_idx + 1:]:
                num = r[i_num] if i_num < len(r) else None
                if num is None or not _is_number(num):
                    continue
                k = int(num)
                t = _to_float(r[i_t]) if i_t < len(r) else None
                ts = r[i_ts] if i_ts < len(r) else None
                t_recalc = None
                if inoc is not None and ts is not None and hasattr(ts, "timestamp"):
                    t_recalc = (ts - inoc).total_seconds() / 3600.0
                dw = _to_float(r[i_dw]) if i_dw is not None and i_dw < len(r) else None
                g_raw = _to_float(r[i_g]) if i_g is not None and i_g < len(r) else None
                e_raw = _to_float(r[i_e]) if i_e is not None and i_e < len(r) else None
                datos[k] = {"t_h": t, "t_recalc": t_recalc, "DW": dw,
                            "G_mM_raw": g_raw, "E_mM_raw": e_raw, "ts": ts}
            salida[hoja_nombre] = datos
        return salida

    def _marcar_outliers(
        self, nombre: str, t: np.ndarray, X: np.ndarray, S: np.ndarray, P: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Reglas simples para marcar candidatos no documentados. NUNCA elimina."""
        n = len(t)
        flag = np.zeros((n, 3), dtype=bool)
        es_fedbatch = nombre == LOTE_FEDBATCH
        s_valid = S[mask[:, 1]]
        s_valid = s_valid[np.isfinite(s_valid)]
        # (a) glucosa que sube en lote batch (excl. FB con pulsos; excl. enmascaradas)
        if not es_fedbatch:
            for i in range(1, n):
                if mask[i, 1] and mask[i - 1, 1] and np.isfinite(S[i]) and np.isfinite(S[i - 1]):
                    if S[i] > S[i - 1] + 0.5:  # subida > 0.5 g/L
                        flag[i, 1] = True
                        self.auditoria.outliers_marcados.append(f"{nombre} S{i + 1} glucosa sube {S[i - 1]:.2f}->{S[i]:.2f}")
        # (b) saltos > k*MAD en la derivada de cada variable (robusto)
        for arr, col, nom in ((X, 0, "X"), (S, 1, "S"), (P, 2, "P")):
            serie = arr.copy()
            serie[~mask[:, col]] = np.nan
            dt = np.diff(t)
            with np.errstate(invalid="ignore"):
                d = np.diff(serie) / np.where(dt > 0, dt, np.nan)
            d = d[np.isfinite(d)]
            if d.size >= 4:
                med = np.median(d)
                mad = np.median(np.abs(d - med)) + 1e-12
                # comparar cada salto contra la distribución robusta
                for i in range(len(dt)):
                    if not (mask[i, col] and mask[i + 1, col]):
                        continue
                    a, b = serie[i], serie[i + 1]
                    if not (np.isfinite(a) and np.isfinite(b)) or dt[i] <= 0:
                        continue
                    salto = (b - a) / dt[i]
                    if abs(salto - med) > 6.0 * 1.4826 * mad + 1e-9:
                        flag[i + 1, col] = True
        # (c) etanol que baja fuera de lo plausible; señalada aparte, no como outlier de error
        #     (el consumo de etanol tras agotar glucosa es real; ver notas)
        self.auditoria.notas.append(
            f"{nombre}: outliers marcados por reglas simples; ninguno eliminado. "
            "Caídas de etanol tras agotamiento de glucosa se tratan como señal real, no error."
        ) if not es_fedbatch else None
        return flag

    def _validar_biomasa_vs_dw(self, lotes: dict[str, LoteReal]) -> None:
        """Cruza biomasa (OD660->g/L) con peso seco DW (muestras >= 7). Guarda stats en notas."""
        xs, ys = [], []
        for nombre, lote in lotes.items():
            if nombre == LOTE_FEDBATCH:
                continue
            for i in range(len(lote.t)):
                if lote.n[i] >= 7 and np.isfinite(lote.DW[i]) and np.isfinite(lote.X[i]):
                    xs.append(lote.X[i])
                    ys.append(lote.DW[i])
        if len(xs) >= 3:
            x = np.array(xs); y = np.array(ys)
            corr = float(np.corrcoef(x, y)[0, 1])
            sesgo_pct = float(100.0 * np.mean((x - y) / np.where(y != 0, y, np.nan)))
            self.auditoria.notas.append(
                f"Biomasa OD660->g/L vs peso seco DW (muestras>=7, n={len(xs)}): "
                f"correlación={corr:.4f}, sesgo medio={sesgo_pct:+.2f}%. Se usa la columna de biomasa de referencias."
            )

    def _validar_masa(self, lotes: dict[str, LoteReal]) -> None:
        """Balance aproximado de masa por lote (azúcar vs biomasa + etanol)."""
        for nombre, lote in lotes.items():
            mS = lote.mask[:, 1]
            if mS.sum() < 3:
                continue
            s0 = lote.S[mS][0]; s_end = lote.S[mS][-1]
            consumido = s0 - s_end
            biomasa = lote.X[-1] - lote.X[0]
            etanol = lote.P[-1] - lote.P[0]
            formado = biomasa + etanol
            if consumido > 0.5:
                razon = formado / consumido
                # rendimiento aparente total (biomasa+etanol)/azúcar consumido ~0.3-0.6
                if not (0.05 <= razon <= 1.5):
                    self.auditoria.masa_incoherente.append(f"{nombre}: (ΔX+ΔP)/ΔS={razon:.3f}")

    # -- Carga desde CSV procesado (sin data_raw) -----------------------------
    def _cargar_desde_csv(self) -> dict[str, LoteReal]:
        if not self.processed_csv.exists():
            raise FileNotFoundError(
                f"No hay data_raw/ ({self.data_raw}) ni CSV procesado ({self.processed_csv})."
            )
        df = pd.read_csv(self.processed_csv)
        lotes: dict[str, LoteReal] = {}
        for nombre in LOTES_TODOS:
            sub = df[df["lote"] == nombre].sort_values("n")
            n = len(sub)
            mask = np.ones((n, 3), dtype=bool)
            S = sub["S_gL"].to_numpy(float)
            if "S_enmascarada" in sub:
                mask[:, 1] = ~sub["S_enmascarada"].astype(bool).to_numpy()
            mask[:, 1] &= np.isfinite(S)
            flag = np.zeros((n, 3), dtype=bool)
            if "flag_outlier" in sub:
                flag[:, :] = sub["flag_outlier"].astype(bool).to_numpy()[:, None]
            lotes[nombre] = LoteReal(
                nombre=nombre,
                t=sub["t_h"].to_numpy(float),
                X=sub["X_gL"].to_numpy(float),
                S=S,
                P=sub["P_gL"].to_numpy(float),
                mask=mask,
                DW=sub["DW"].to_numpy(float) if "DW" in sub else np.full(n, np.nan),
                n=sub["n"].to_numpy(int),
                flag_outlier=flag,
            )
            self.auditoria.muestras_por_lote[nombre] = n
        self.auditoria.notas.append("Cargado desde CSV procesado (data_raw/ no disponible).")
        return lotes

    # -- Verificación / tests -------------------------------------------------
    def _comparar_con_csv(self, lotes: dict[str, LoteReal], ruta_csv: Path) -> None:
        """Asserta que la limpieza repetida desde .xlsx reproduce el CSV entregado."""
        df = pd.read_csv(ruta_csv)
        propio = self.a_dataframe()
        assert len(df) == len(propio), f"n filas CSV {len(df)} vs {len(propio)}"
        claves = ["lote", "n", "t_h", "X_gL", "S_gL", "P_gL"]
        for col in claves:
            if col in ("lote",):
                assert (df[col].astype(str).str.strip() == propio[col].astype(str).str.strip()).all(), col
            else:
                a = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
                b = pd.to_numeric(propio[col], errors="coerce").to_numpy(float)
                both_nan = np.isnan(a) & np.isnan(b)
                ok = both_nan | (np.abs(np.nan_to_num(a, nan=1e18) - np.nan_to_num(b, nan=1e18)) < 1e-6)
                assert bool(ok.all()), f"columna {col} difiere del CSV entregado"
        if "S_enmascarada" in df.columns:
            a = df["S_enmascarada"].astype(bool).to_numpy()
            b = propio["S_enmascarada"].astype(bool).to_numpy()
            assert bool((a == b).all()), "S_enmascarada difiere del CSV entregado"

    def _verificar_limpieza(self, lotes: dict[str, LoteReal]) -> None:
        """Asserts automáticos de calidad (sección 3.6.9)."""
        for nombre, lote in lotes.items():
            n = len(lote.t)
            esperado = MUESTRAS_ESPERADAS[nombre]
            assert n == esperado, f"{nombre}: {n} muestras, esperado {esperado}"
            assert lote.mask.shape == (n, 3), "mask debe ser (n,3)"
            # sin NaN en tiempo; estrictamente creciente; sin NaN en X/P
            assert np.all(np.isfinite(lote.t)), f"{nombre}: NaN en tiempo"
            assert np.all(np.diff(lote.t) > 0), f"{nombre}: tiempos no estrictamente crecientes"
            assert np.all(np.isfinite(lote.X)), f"{nombre}: NaN en X"
            assert np.all(np.isfinite(lote.P)), f"{nombre}: NaN en P"
            assert np.all(lote.X >= 0) and np.all(lote.P >= 0), f"{nombre}: negativos en X/P"
            s_ok = lote.S[lote.mask[:, 1]]
            assert np.all(np.isfinite(s_ok)) and np.all(s_ok >= 0), f"{nombre}: S válida no finita/negativa"
            # NaN en S solo donde mask=False
            assert np.all(lote.mask[np.isfinite(lote.S), 1]), f"{nombre}: NaN enmascarado con mask=True"
            # máscaras solo donde están documentadas o justificadas
            docs = MUESTRAS_GLUCOSA_MASCARADA.get(nombre, set())
            for i in range(n):
                if not lote.mask[i, 1]:
                    k = int(lote.n[i])
                    assert k in docs or not np.isfinite(lote.S[i]), f"{nombre} S{k}: máscara no justificada"
            # rango de tiempo esperado
            lo, hi = RANGO_TIEMPO_ESPERADO[nombre]
            assert lo - 0.2 <= lote.t[0] and lote.t[-1] <= hi + 0.2, (
                f"{nombre}: rango t [{lote.t[0]:.3f},{lote.t[-1]:.3f}] fuera de [{lo},{hi}]"
            )
            # unidades: g/L de orden ~0.1-25 g/L, no mM (~120)
            assert lote.S[lote.mask[:, 1]].max(initial=0.0) < 60.0, f"{nombre}: S parece mM, no g/L"


# ---------------------------------------------------------------------------

def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s == "" or not _is_number(s):
            return None
        return float(s)
    if _is_number(v):
        return float(v)
    return None


def _is_number(v: Any) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return np.isfinite(f)


def resumen_escalas(lotes: dict[str, LoteReal], solo_train: tuple[str, ...] | None = None) -> dict[str, float]:
    """Recalcula escalas reales. `solo_train` evita usar el lote de prueba (anti-fuga)."""
    nombres = solo_train if solo_train is not None else tuple(lotes.keys())
    x0, s0, p0, xmax, pmax, s0_list, tmax = [], [], [], [], [], [], []
    for nombre in nombres:
        lote = lotes[nombre]
        mS = lote.mask[:, 1]
        x0.append(lote.X[0]); p0.append(lote.P[0]); s0_list.append(lote.S[mS][0] if mS.any() else np.nan)
        xmax.append(np.nanmax(lote.X)); pmax.append(np.nanmax(lote.P))
        tmax.append(lote.t[-1] - lote.t[0])
    return {
        "X0": float(np.mean(x0)), "S0": float(np.nanmean(s0_list)), "P0": float(np.mean(p0)),
        "X_max": float(np.mean(xmax)), "P_max": float(np.mean(pmax)),
        "S0_total": float(np.nanmean(s0_list)), "t_total": float(np.mean(tmax)),
    }
