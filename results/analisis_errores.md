# Análisis de errores (Parte 3)
Mejor modelo por validación: Random Forest

## Ejemplos concretos
| lote   |   t_h | variable   |   real |   predicho |   error | hipótesis causal                                                                                    |
|:-------|------:|:-----------|-------:|-----------:|--------:|:----------------------------------------------------------------------------------------------------|
| B1     |     9 | S          | 2.1727 |     8.7228 |  6.5501 | salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física)  |
| B1     |     8 | S          | 8.8224 |    12.8006 |  3.9782 | lag no modelado al inicio (la primera muestra a t>0; protocolo de CI conocida simplifica)           |
| B1     |     9 | P          | 7.2344 |     4.5416 |  2.6928 | Crabtree / consumo de etanol tras agotar glucosa (dP/dt real < modelo; ver §3.5 datos)              |
| B1     |     8 | P          | 4.7424 |     3.0885 |  1.654  | error de medición HPLC / OD→peso seco con sesgo (~+2.9% biomasa; B2 glucosa HPLC error enmascarada) |
| B1     |     9 | X          | 2.6018 |     1.7995 |  0.8023 | extrapolación fuera del rango / zona de transición casi sin datos (1–2 puntos tras agotamiento)     |

## Hipótesis
- salto del Monod en el agotamiento de glucosa (transición abrupta no modelada por redes sin física)
- lag no modelado al inicio (la primera muestra a t>0; protocolo de CI conocida simplifica)
- Crabtree / consumo de etanol tras agotar glucosa (dP/dt real < modelo; ver §3.5 datos)
- error de medición HPLC / OD→peso seco con sesgo (~+2.9% biomasa; B2 glucosa HPLC error enmascarada)
- extrapolación fuera del rango / zona de transición casi sin datos (1–2 puntos tras agotamiento)
- desajuste de modelo (modelo de lote cerrado; relevante en FB)