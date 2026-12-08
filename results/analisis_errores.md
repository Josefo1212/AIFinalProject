# Análisis de errores (datos reales)
Mejor modelo por validación: Random Forest

## Ejemplos concretos
| lote   |   t_h | variable   |    real |   predicho |   error | hipótesis causal                                                                                   |
|:-------|------:|:-----------|--------:|-----------:|--------:|:---------------------------------------------------------------------------------------------------|
| B1     | 9     | S          |  2.1727 |     8.7228 |  6.5501 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física) |
| B3     | 8     | S          | 13.8939 |     8.9963 |  4.8977 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física) |
| B3     | 9.917 | S          |  6.7236 |     2.7282 |  3.9953 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física) |
| B1     | 8     | S          |  8.8224 |    12.8006 |  3.9782 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física) |
| B2     | 9     | S          |  8.3666 |     5.6255 |  2.7411 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física) |

## Hipótesis
- salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física)
- lag no modelado al inicio (la primera muestra a t>0; protocolo de CI conocida simplifica)
- Crabtree / consumo de etanol tras agotar glucosa (dP/dt real < modelo; ver §3.5 datos)
- error de medición HPLC / OD→peso seco con sesgo (~+2.9% biomasa; B2 glucosa HPLC error enmascarada)
- extrapolación fuera del rango / zona de transición casi sin datos (1–2 puntos tras agotamiento)
- desajuste de modelo (modelo de lote cerrado; relevante en FB)