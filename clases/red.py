"""Red neuronal de la PINN (MLP con salida opcional Softplus)."""

from __future__ import annotations

import torch


class FermentationNet(torch.nn.Module):

    def __init__(
        self,
        hidden_layers: int = 3,
        width: int = 64,
        positive: bool = True,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers debe ser al menos 1.")
        if width < 1:
            raise ValueError("width debe ser positivo.")

        capas: list[torch.nn.Module] = []
        entrada = 1
        for _ in range(hidden_layers):
            capas.append(torch.nn.Linear(entrada, width))
            capas.append(torch.nn.Tanh())
            entrada = width
        capas.append(torch.nn.Linear(entrada, 3))
        self.backbone = torch.nn.Sequential(*capas)
        self.positive = bool(positive)
        self._init_weights()

    def _init_weights(self) -> None:
        for modulo in self.backbone:
            if isinstance(modulo, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(modulo.weight)
                torch.nn.init.zeros_(modulo.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        salida = self.backbone(t)
        if self.positive:
            return torch.nn.functional.softplus(salida)
        return salida
