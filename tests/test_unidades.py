import numpy as np
from clases import FermentationModel


def test_unidades_glucosa_etanol():

    from datos_reales import GLUCOSA_MM_A_GL, ETANOL_MM_A_GL
    assert GLUCOSA_MM_A_GL == 0.18016
    assert ETANOL_MM_A_GL == 0.04607
    assert abs(120.78 * GLUCOSA_MM_A_GL - 21.76) < 1e-2


def test_balance_de_masa():
    model = FermentationModel()
    t = np.linspace(0.0, model.params["t_total"], 300)
    y = model.simulate(t)
    assert model.check_mass_balance(t, y) < 1e-2


def test_positividad_simulacion():
    model = FermentationModel()
    t = np.linspace(0.0, 36.0, 300)
    y = model.simulate(t)
    assert np.all(y >= 0.0)
    assert np.all(np.isfinite(y))


def test_no_negativos_sintetico():
    from clases import SyntheticDataGenerator
    g = SyntheticDataGenerator(FermentationModel(), seed=0)
    _, y = g.sample(16, noise_level=0.2)
    assert np.all(y >= 0.0)
