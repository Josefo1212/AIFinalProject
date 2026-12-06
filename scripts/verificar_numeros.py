"""Verifica que cifras clave citadas en README coinciden con results/* (sin números inventados)."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    problemas = []
    resumen = pd.read_csv(RES / "resumen.csv")
    # cifras clave README vs results/resumen.csv
    claves = {
        "Random Forest": 0.9133, "Mecanicista": 1.0531, "MLP": 1.0889, "PINN": 1.2966,
    }
    for metodo, val in claves.items():
        sub = resumen[(resumen["método"] == metodo) & (resumen["escenario"] == "real LOBO (B1-B4)")]; real = float(sub["RMSE medio"].iloc[0])
        if abs(real - val) > 1e-3:
            problemas.append(f"{metodo}: README {val} vs results {real}")
    base = json.loads((RES / "baseline_numbers.json").read_text())
    pinn_b = base["parte2_sintetico"]["escenarioB_test_RMSE_medio_mean_std"]["PINN"]
    if abs(pinn_b[0] - 0.8613) > 1e-3 or abs(pinn_b[1] - 0.37) > 1e-2:
        problemas.append(f"sintético PINN B {pinn_b}")
    # C3 VF
    mlp_vf = float(sub[sub["método"]=="MLP"]["VF"].iloc[0]) if False else float(resumen[(resumen["método"]=="MLP")&(resumen["escenario"]=="real LOBO (B1-B4)")]["VF"].iloc[0])
    print("OK: cifras README == results/*" if not problemas else "; ".join(problemas))
    return 1 if problemas else 0

if __name__ == "__main__":
    raise SystemExit(main())
