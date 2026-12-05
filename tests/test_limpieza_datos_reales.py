"""Tests de limpieza de datos reales (datos_reales.py): reproducir CSV, máscaras, unidades, conteos."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datos_reales import (
    RealDataLoader, MUESTRAS_ESPERADAS, MUESTRAS_GLUCOSA_MASCARADA, LOTES_TODOS,
    MAPEO_LOTE_HOJA, GLUCOSA_MM_A_GL, ETANOL_MM_A_GL,
)

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "fermentaciones_limpias.csv"


def test_conteos_por_lote():
    loader = RealDataLoader(verificar_contra_csv=False)
    lotes = loader.cargar()
    for nom, esp in MUESTRAS_ESPERADAS.items():
        assert len(lotes[nom].t) == esp, nom


def test_mapeo_lote_hoja_verificado():
    assert MAPEO_LOTE_HOJA == {"B1": "MAKL003", "B2": "MAKL004", "FB": "MAKL005", "B3": "MAKL006", "B4": "MAKL007"}


def test_tiempos_crecientes_sin_nan():
    loader = RealDataLoader(verificar_contra_csv=False); lotes = loader.cargar()
    for lote in lotes.values():
        assert np.all(np.isfinite(lote.t))
        assert np.all(np.diff(lote.t) > 0)


def test_mascara_solo_documentada():
    loader = RealDataLoader(verificar_contra_csv=False); lotes = loader.cargar()
    # B2 glucosa NaN en 1,3,6,8,9
    b2 = lotes["B2"]
    masked = {int(b2.n[i]) for i in range(len(b2.t)) if not b2.mask[i, 1]}
    assert masked == MUESTRAS_GLUCOSA_MASCARADA["B2"]
    # NaN en S solo donde mask=False
    for lote in lotes.values():
        assert np.all(lote.mask[np.isfinite(lote.S), 1])


def test_no_negativos():
    loader = RealDataLoader(verificar_contra_csv=False); lotes = loader.cargar()
    for lote in lotes.values():
        assert lote.X.min() >= 0 and lote.P.min() >= 0
        s = lote.S[lote.mask[:, 1]]; assert s.min() >= 0


def test_unidades_gL():
    loader = RealDataLoader(verificar_contra_csv=False); lotes = loader.cargar()
    b1 = lotes["B1"]
    assert b1.S[b1.mask[:, 1]].max() < 60  # g/L no mM
    assert abs(120.78 * GLUCOSA_MM_A_GL - 21.76) < 1e-2
    assert abs(5.21 * ETANOL_MM_A_GL - 0.240025) < 1e-3


def test_reproduce_csv_entregado():
    if not CSV.exists():
        pytest.skip("CSV procesado no presente")
    loader = RealDataLoader(verificar_contra_csv=True, processed_csv=CSV); lotes = loader.cargar()
    df = pd.read_csv(CSV)
    assert len(df) == sum(MUESTRAS_ESPERADAS.values()) == 65
    assert list(df.columns)[:8] == ["lote", "n", "t_h", "X_gL", "S_gL", "P_gL", "DW", "S_enmascarada"]


def test_respaldo_csv_sin_data_raw():
    if not CSV.exists():
        pytest.skip("CSV procesado no presente")
    loader = RealDataLoader(data_raw="/nonexistent", processed_csv=CSV, verificar_contra_csv=False)
    lotes = loader.cargar()
    assert sorted(lotes) == sorted(LOTES_TODOS)
    assert len(lotes["B1"].t) == 12


def test_fb_separado():
    loader = RealDataLoader(verificar_contra_csv=False); lotes = loader.cargar()
    assert "FB" in lotes and "FB" not in ("B1", "B2", "B3", "B4")
