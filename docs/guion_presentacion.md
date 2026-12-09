# Guion de presentación — 12 min + 3 min de preguntas

**Proyecto final IA · PINN para producción de bioetanol (fermentación alcohólica) · ~10–12 láminas**
Estructura sugerida; `[Nombre]` para repartir; figuras referenciadas en `figuras/`. Todas las cifras salen de
`results/*` (no tipear a mano). Estilo: español neutro, técnico-didáctico, honesto.

**Tiempos:** problema 1.5 min · datos 1.5 · métodos + arquitectura 3 · resultados 3.5 · análisis de errores 1.5 ·
conclusiones 1 · (preguntas 3).

---

## Láminas

### Lámina 1 — Portada (0.3 min) · `[Nombre]`
- **Mensaje:** "Reconstruir curvas de producción de bioetanol con pocos datos; ¿la física ayuda? PINN vs
  mecanicista vs MLP vs RF; datos reales TU Delft; sin fuga; honesto."
- Título, integrantes `[Nombre]`, materia, profesor, fecha. Figura opcional `figuras/00b_datos_limpios.png`.

### Lámina 2 — Problema (1.2 min)
- **Mensaje:** "Medir todo en un biorreactor es caro; con 3–12 puntos por lote, ¿se reconstruye X, S, P? ¿No
  negativos? ¿Respeta la EDO? ¿Generaliza a un lote nuevo (LOBO)? ¿Qué parámetros son identificables?"
- X/S/P; bioetanol por fermentación alcohólica; agotamiento de azúcar ~11–12 h. Criterios C1–C4.
- Figura `figuras/00b_datos_limpios.png`.

### Lámina 3 — Datos (1.5 min)
- **Mensaje:** "Datos reales TU Delft, 65 muestras, 4 batch + FB; limpieza repetida desde `.xlsx`; mM→g/L;
  tiempos; máscara B2; FB aparte; biomasa vs peso seco 0.996."
- Tabla real; mapeo lote↔hoja; DOI `10.4121/4fbcf35e-1954-48a4-a2a3-693e19c753e7`; `results/reporte_limpieza.md`.
- Figuras `figuras/00a_datos_crudos.png`, `figuras/00b_datos_limpios.png`, `figuras/00c_outliers.png`, `00d`.

### Lámina 4 — Modelo físico (1 min)
- **Mensaje:** "Monod–Luedeking–Piret + muerte; `μ(S)`, `r_g`, balances; LSODA; kd fijo; balance ~1e-6."
- 4 ecuaciones; `figuras/00b_datos_limpios.png`. Limitaciones.

### Lámina 5 — Métodos: los 4 (1 min)
- **Mensaje:** "Misma interfaz fit/predict. Mecanicista (least_squares); RF; MLP; PINN; + PINN inversa."
- Tabla intuición/pérdida/hiperparámetros. `kd` fijo; log-parámetros. Real rescalado (μmax 0.3, S0 21…).

### Lámina 6 — PINN: arquitectura y pérdida (1 min)
- **Mensaje:** "t→red→X,S,P; autograd; `L=L_datos(máscara)+L_CI+λ·L_fisica`; Softplus; colocación; λ; L-BFGS;
  parada temprana; PINN inversa θ=log k."
- **Figura `figuras/04_arquitectura_pinn.png`.**

### Lámina 7 — Protocolo sin fuga (1 min)
- **Mensaje:** "**LOBO** real; val 2.º lote; normalizer train; FB excluido; **CI conocida**; máscara; prueba una
  vez; test anti-fuga; multi-semilla."
- `figuras/05_protocolo_lobo.png`.

### Lámina 8 — Resultados datos reales LOBO (1.5 min)
- **Mensaje honesto:** "RF 0.913; mecanicista 1.053; MLP 1.089; **PINN 1.297**; LOBO = réplicas parecidas;
  transición sin datos."
- Tabla `results/resumen.csv`. `figuras/13_lobo_predicciones.png`, `14`.

### Lámina 9 — Criterios C1–C4 (1 min)
- **Mensaje:** "**C1 ❌**: la PINN no gana en RMSE; **C2/C3/C4 ✅**: 0 % negativos, menor violación física y
  parámetros plausibles (Ks no identificable)."
- `results/criterios_exito.csv`.

### Lámina 10 — Experimentos secundarios (1.5 min)
- **Mensaje:** "Escasez; extrapolación; **λ** por val; **PINN inversa** + identificabilidad; **FB**; ablación."
- `15_escasez`, `18_lambda`, `20_inversa_real`, `19_corr_jacobiano`, `19b`, `21`, `ablacion.csv`.
  λ→0 mejor val; Softplus clave.

### Lámina 11 — Análisis de errores (1.5 min)
- **Mensaje:** "Mejor por val; error vs t; antes/después agotamiento; 3–5 ejemplos + hipótesis + contraste."
- `figuras/22_error_temporal_real.png`. Hipótesis (Monod salto, lag, Crabtree, HPLC,
  OD→DW, extrapolación, desajuste FB, B2). `results/analisis_errores.md`.

### Lámina 12 — Conclusiones honestas (1 min)
- **Mensaje:** "Qué funcionó; qué no (C1, Ks); limitaciones; reproducible; ~20 h."
- Ver README §8; `results/`. `pytest`; `Restart & Run All`. Commits locales; datos no en git.

---

## 10 posibles preguntas del profesor (respuesta corta)

1. **¿Por qué PINN y no solo MLP?** PINN añade `λ·L_fisica` + CI + Softplus + kd fijo; menos varianza, no
   negativos, obedece EDO, extrapola, aprende parámetros. En real **no siempre gana en RMSE** (honesto).
   `λ=0` ⇒ MLP.
2. **¿Cómo evitaron la fuga?** LOBO por lote; val 2.º lote; normalizer solo train; hiperparámetros solo val +
   multi-semilla; prueba una vez; FB fuera; test anti-fuga (`assert_sin_fuga`, `tests/`).
3. **¿Qué pasa si λ=0?** = MLP (sin física); `18_lambda`; en real λ→0 da mejor val; λ enorme degrada.
4. **¿Por qué kd fijo?** Con pocos datos `kd` no es identificable y se confunde con crecimiento; kd=0.005; lo
   mismo Mecanicista/PINN inversa.
5. **¿Por qué FB aparte?** Fed-batch con alimentación + hueco 0.08→11 h + escalas mayores; modelo de lote cerrado
   no aplica; **FB nunca en train**; solo experimento de desajuste `21`.
6. **¿Qué significa que un parámetro no sea identificable?** Muchos valores dan igual ajuste; perfil de costo
   plano; correlación Jacobiano alta; dispersión entre lotes/semillas; el estimado **no es verdad**. Aquí **Ks**;
   `kd`; correlación `μmax`–`Yxs`.
7. **¿Por qué RMSE de validación es ruidoso?** Pocos puntos (4 / lote); varianza entre semillas/folds;
   **multi-semilla**; media ± σ; LOBO mide réplicas parecidas.
8. **¿Qué limitaciones tiene el modelo de Monod aquí?** Sin lag, Crabtree, consumo etanol, alimentación,
   mantenimiento; `kd` constante; CI conocida; forma funcional; parámetros por cepa/condición; zona transición
   sin datos; **C1 no se cumple**; modelo simplificado.
9. **¿Cómo preprocesaron datos reales?** `.strip()`; mapeo `Sk↔#=k`; tiempos; mM→g/L; máscara B2 (HPLC) +
   verificación hoja cruda; no negativos; outliers marcados no borrados; biomasa OD→g/L + DW 0.996/+2.9%; FB;
   `RealDataLoader` reproduce CSV + asserts; `results/reporte_limpieza`.
10. **¿Reproducible?** `requirements.txt`; semillas; `torch.set_num_threads(1)`; CPU/CUDA; `Restart&RunAll` /
    `nbconvert --execute`; `MODO_RAPIDO`; `pytest`; `results/*`; datos `data_raw/`+CSV; no push; tiempos.
    Dataset: `doi:10.4121/4fbcf35e-1954-48a4-a2a3-693e19c753e7`.
