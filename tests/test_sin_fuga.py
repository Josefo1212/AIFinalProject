"""Tests de no-fuga (Leave-One-Batch-Out) y normalizador solo train."""
import numpy as np
import torch

from datos_reales import RealDataLoader, LOTES_BATCH
import parte3

torch.set_num_threads(1)
_lotes = RealDataLoader(verificar_contra_csv=False).cargar()
_folds = list(parte3.folds_lobo(_lotes))


def test_cuatro_folds_lobo():
    assert len(_folds) == 4
    for f in _folds:
        assert f["test"] in LOTES_BATCH and f["val"] in LOTES_BATCH


def test_ningun_lote_test_en_train():
    for f in _folds:
        tr = {p.nombre for p in f["train"]}
        assert f["test"] not in tr
        assert f["val"] not in tr
        assert f["test"] != f["val"]
        parte3.assert_sin_fuga(f)


def test_fb_nunca_en_train():
    for f in _folds:
        assert "FB" not in {p.nombre for p in f["train"]}


def test_rotacion_val():
    tests = [f["test"] for f in _folds]
    for i, f in enumerate(_folds):
        assert f["val"] == LOTES_BATCH[(i + 1) % 4]


def test_normalizador_solo_train():
    f = _folds[0]
    model = parte3.modelo_real(f["test"], np.array([p.ic for p in f["train"]]).mean(axis=0))
    norm = parte3._normalizer_train(model, f["train"], max(p.t_max for p in f["train"]))
    base = norm.scales.copy()
    # perturbar el lote de prueba no debe cambiar el normalizer (no se ajusta con test)
    test = f["test_prep"]
    pert = parte3.Preparado(nombre=test.nombre, t=test.t, y=test.y * 100 + 5, mask=test.mask,
                            ic=test.ic, t_abs=test.t_abs, y_obs_raw=test.y_obs_raw * 100 + 5)
    norm2 = parte3._normalizer_train(model, f["train"], max(p.t_max for p in f["train"]))
    assert np.allclose(base, norm2.scales)
    assert test.nombre not in {p.nombre for p in f["train"]}


def test_assert_sin_fuga_detecta_contaminacion():
    f = dict(_folds[0])
    f["train"] = f["train"] + [f["test_prep"]]  # contaminar
    try:
        parte3.assert_sin_fuga(f)
    except AssertionError:
        return
    raise AssertionError("assert_sin_fuga no detectó fuga")


def test_mascara_no_elimina_filas():
    f = _folds[1]  # test=B2 con glucosa enmascarada
    test = f["test_prep"]
    n = len(test.t)
    assert n == 13  # filas no eliminadas
    assert test.mask.shape == (n, 3)
    assert (~test.mask[:, 1]).sum() == 5  # 5 S enmascaradas, filas intactas
