"""Tests de máscara por variable (N,3) en pérdida + per-variable + multi-lote."""
import numpy as np
import torch

from clases import FermentationModel, Normalizer, NeuralTrainer, MechanisticFitter, TreeBaseline

torch.set_num_threads(1)
model = FermentationModel()


def _norm():
    return Normalizer(model, model.simulate(np.linspace(0, 36, 300)))


def test_rf_per_variable_mask():
    t = np.array([0., 1., 2., 3., 4.]); y = np.array([[2, 100, 0], [2.1, 98, .3], [2.2, 96, .6], [2.3, 94, .9], [2.4, 92, 1.2]], float)
    m = np.ones((5, 3)); m[1, 1] = False; m[2, 1] = False  # S enmascarada en 2 muestras
    rf = TreeBaseline(n_estimators=5).fit(t, y, mask=m)
    pred = rf.predict(t); assert pred.shape == (5, 3); assert np.all(np.isfinite(pred)); assert rf._masked_fit


def test_mecanicista_mascara_y_multi_lote():
    t = np.array([0., 1., 0., 1.]); y = np.array([[2, 100, 0], [2.1, 99, .2], [2, 100, 0], [2.2, 98, .4]], float)
    m = np.ones((4, 3)); m[1, 1] = False
    fit = MechanisticFitter(model, _norm()).fit(t, y, mask=m, batch=np.array([0, 0, 1, 1]), ic=np.array([[2, 100, 0], [2, 100, 0]]))
    assert np.all(np.isfinite(list(fit.fitted_params.values())))


def test_pinn_mascara_nan_no_elimina_fila():
    norm = _norm(); t = np.linspace(0, 36, 12); y = model.simulate(t); y[3, 1] = np.nan  # NaN -> enmascarado
    tr = NeuralTrainer(model, norm, physics=True, epochs=5, seed=0, lbfgs=False, n_collocation=10).fit(t, y)
    assert tr.fitted and tr._mask_data.shape == (12, 3) and tr._mask_data.sum() == 12 * 3 - 1


def test_pinn_multi_lote_ci_por_lote():
    norm = _norm()
    t = np.array([0., 1., 0., 1.]); y = np.array([[2, 100, 0], [2.1, 99, .2], [0.1, 20, 0], [0.2, 19, .3]], float)
    b = np.array([0, 0, 1, 1]); ic = np.array([[2, 100, 0], [0.1, 20, 0]], float)
    norm.scales = np.array([3.0, 100.0, 3.0]); norm.t_max = 1.0
    tr = NeuralTrainer(model, norm, physics=True, epochs=5, seed=0, lbfgs=False, n_collocation=8).fit(t, y, batch=b, ic=ic)
    assert tr.t_ci.shape[0] == 2 and tr.t_col.shape[0] == 16  # 2 lotes × 8 colocación
