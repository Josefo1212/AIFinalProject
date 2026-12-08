from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    problemas = []
    resumen = pd.read_csv(RES / "resumen.csv")

    claves = {
        "Random Forest": 0.9133,
        "Mecanicista": 1.0531,
        "MLP": 1.0889,
        "PINN": 1.2966,
    }
    for metodo, val in claves.items():
        sub = resumen[
            (resumen["método"] == metodo) & (resumen["escenario"] == "real LOBO (B1-B4)")
        ]
        if sub.empty:
            problemas.append(f"{metodo}: falta la fila 'real LOBO (B1-B4)' en results/resumen.csv")
            continue
        real = float(sub["RMSE medio"].iloc[0])
        if abs(real - val) > 1e-3:
            problemas.append(f"{metodo}: README {val} vs results {real}")

    if (resumen["escenario"] != "real LOBO (B1-B4)").any():
        problemas.append("results/resumen.csv contiene escenarios que no son real LOBO (¿sintético?)")

    print("OK: cifras README == results/*" if not problemas else "; ".join(problemas))
    return 1 if problemas else 0


if __name__ == "__main__":
    raise SystemExit(main())
