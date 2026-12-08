"""Paquete de clases del proyecto: un módulo por clase.

Reexporta la misma interfaz pública que antes ofrecía ``clases.py``, de modo que
``from clases import FermentationModel`` (o cualquier otro nombre) sigue
funcionando sin tocar el resto del proyecto.
"""

from __future__ import annotations

from .dispositivo import resolve_device
from .modelo import FermentationModel
from .normalizador import Normalizer
from .red import FermentationNet
from .entrenador import NeuralTrainer
from .mecanicista import MechanisticFitter
from .arbol import TreeBaseline
from .evaluador import Evaluator
from .particion import MeasurementSplit
from .analisis_errores import ErrorAnalyzer

__all__ = [
    "resolve_device",
    "FermentationModel",
    "Normalizer",
    "FermentationNet",
    "NeuralTrainer",
    "MechanisticFitter",
    "TreeBaseline",
    "Evaluator",
    "MeasurementSplit",
    "ErrorAnalyzer",
]
