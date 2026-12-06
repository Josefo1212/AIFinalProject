# PINN para reconstruir fermentaciones alcohólicas con pocos datos

**Proyecto final de IA · Prof. Tomás Santana · Noviembre 2026**
[Python](https://www.python.org/) · [PyTorch](https://pytorch.org/) · NumPy · SciPy · scikit-learn · Matplotlib

> **Nota honesta.** En **sintético** (verdad conocida) la PINN supera al MLP y a Random Forest, no produce
> negativos y obedece la EDO; **en datos reales (LOBO, TU Delft) los resultados son honestos y no siempre la PINN
> gana** (ver §6). Ninguna cifra se tipea a mano: todas salen de `results/*` generadas por el código
> (`scripts/generar_readme_tablas.py`); ver tablas en `results/readme_tablas.md`.

---

## 1. Título + resumen

Se comparan **cuatro métodos** con la misma interfaz `fit/predict` para reconstruir las curvas de **biomasa X**,
**azúcar S** y **etanol P** (g/L vs h) de una fermentación alcohólica con **pocas mediciones**: ajuste
**mecanicista** (`scipy.optimize.least_squares` sobre el modelo Monod–Luedeking–Piret), **Random Forest**, **MLP**
y **PINN** (red neuronal informada por la física; Raissi et al. 2019), más **PINN inversa** para estimar las
constantes cinéticas. Se evalúa en **sintético** (verdad conocida; Partes 1–2) y en **datos reales de levadura**
(TU Delft; Parte 3, **Leave-One-Batch-Out** sin fuga).

**Resultado principal.**
- *Sintético (5 % ruido, prueba única, media ± σ 5 semillas):* **PINN 0.861 ± 0.37 g/L** vs MLP 2.893 ± 1.10,
  mecanicista 0.868 ± 0.27, Random Forest 3.992 ± 0.13; **0 % negativos**; **violación física ~0.14 vs ~2.73**;
  `results/baseline_numbers.json`.
- *Datos reales (LOBO B1–B4, `results/resumen.csv`):* **Random Forest 0.913 ± 0.33**, mecanicista 1.053 ± 0.38,
  MLP 1.089 ± 0.30, **PINN 1.297 ± 0.32 g/L**. Aquí la PINN **no** gana al MLP en RMSE (criterio C1 ❌) pero sí
  en **positividad** (0 % vs 2.95 %) y **violación física** (0.187 vs 1.19); ver veredicto §6.

## 2. Problema y pregunta

¿Qué método reconstruye mejor X, S, P con **pocos datos**? ¿Una **PINN** (red + **obedecer las ecuaciones
diferenciales**) gana a un MLP puro, a Random Forest y a un ajuste mecanicista? En sintético se mide todo; en
real, ¿qué tan bien **generaliza a lotes no vistos** (LOBO)? ¿Qué **constantes cinéticas** son **identificables**?

**Pregunta operativa.** Con 3/5/8/12 mediciones por lote, ¿se puede reconstruir la curva completa con error
aceptable, sin producir concentraciones negativas y respetando los balances?

### Criterios de éxito (definidos ANTES; veredicto ✅/❌ al final)

| Criterio | Veredicto | Número |
|---|:--:|---|
| **C1** PINN RMSE medio de prueba ≤ MLP en LOBO (física no daña) | ❌ | PINN 1.297 vs MLP 1.089 (`results/criterios_exito.csv`) |
| **C2** PINN 0 % negativos (Softplus) vs MLP >0 % | ✅ | PINN 0.00 % vs MLP 2.95 % |
| **C3** violación física PINN < MLP (parámetros estimados) | ✅ | PINN 0.187 vs MLP 1.19 g/(L·h) |
| **C4** PINN inversa: parámetros en rangos biológicos + error rel. reportado | ✅ | 59/72 = 0.82 (`results/parametros_inversos.csv`); **K_s no identificable** |

Un resultado negativo bien analizado es válido; **C1 no se cumple en datos reales** y se explica.

## 3. Datos

| Dataset | Origen | # lotes | # muestras | Variables | Unidades | Verdad conocida |
|---|---|---:|---:|---|---|---|
| **Sintético** | `FermentationModel` (Monod–Luedeking–Piret) de este repo | 1+ | 3/5/8/12/16 | X, S, P | g/L; h | **Sí** (μmax=0.1, Ks=1, Yxs=0.12, Yps=0.45, α=0.2, β=0.2, kd=0.005; X0=2,S0=100,P0=0; 36 h; ruido 0/5 %) |
| **Real TU Delft** | Tesis Klaverdijk, Ottens, Klijn (TU Delft) | **4 batch + 1 fed-batch** | **65** (B1=12,B2=13,B3=13,B4=13,FB=14) | X (OD660→g/L; contraste peso seco DW), S (glucosa HPLC), P (etanol HPLC) | g/L; h | **No** (referencia mecanicista para diagnóstico) |

### Enlace de descarga del dataset real

**TODO: URL** — *falta el enlace exacto; no se inventa.* Archivo *"Data accompanying the PhD dissertation: Rapid
Calibration of Raman Spectroscopy Models for Bioreactor Monitoring"*, autores **M. Klaverdijk, M. Ottens,
M.E. Klijn, Delft University of Technology** (correspondencia M.E. Klijn). ~25 MB; contiene `README General.txt`,
`Fermentation Overview.xlsx`, `Chapter 2–5.zip`. **Se usa solo Chapter 2**; los espectros Raman y capítulos 3–5
**no** se cargan. **(Aportar URL/DOI exacto.)**

**Dónde poner los datos.** Descomprimir en **`data_raw/`** (raíz; **no se sube a git**; ver `.gitignore`).
Se usan `data_raw/Chapter2/Chapter 2/{Base,Validation,Test} dataset/*_references.xlsx` y
`data_raw/Fermentation Overview.xlsx` (`openpyxl ... data_only=True`). **Si `data_raw/` no existe**, el loader
**cae a `data/processed/fermentaciones_limpias.csv`** (65 filas, sí se sube).

> **Nota.** Este repo produce el CSV procesado desde los `.xlsx`; la limpieza repetida reproduce el mismo
> contenido (roundtrip verificado, `RealDataLoader(verificar_contra_csv=True)`, `tests/`). Si además se provee un
> CSV entregado, se compara y debe coincidir (1e-9); si difiere, se explica. En esta copia no venía CSV entregado. **Cita:** Klaverdijk, Ottens &
Klijn, TU Delft, *Rapid Calibration of Raman Spectroscopy Models for Bioreactor Monitoring*; ver §10.

### Preprocesado (limpieza repetida desde los `.xlsx`; `datos_reales.py::RealDataLoader`; detalle §notebook §2.2 + `results/reporte_limpieza.{md,json}`)

1. **Carga/auditoría:** forma, tipos, nulos por columna/lote, duplicados, espacios (`.strip()` en `Sample`),
   filas vacías, texto sobrante (`: HPLC error` en columnas extra); conteos 12/13/13/13/14. Nada incrustado se
   interpreta como instrucción.
2. **Unión de tiempos:** `Process time [h]` (clave `Sk ↔ #=k`; respaldo `(timestamp−inoculación)·24`, celda C1);
   estrictamente creciente; sin NaN; rango por lote. Mapeo **B1→MAKL003, B2→MAKL004, FB→MAKL005, B3→MAKL006,
   B4→MAKL007** (verificado G/E==refs, dif. máx. 0.0; B1 extra 25.2 h no usado; B2 extra #14 no usado; FB hueco
   0.08→11 h).
3. **Unidades:** glucosa mM→g/L ×0.18016; etanol mM→g/L ×0.04607; biomasa ya g/L; test 120.78 mM→21.76 g/L.
4. **Outliers/missings:** errores **documentados** (B2 glucosa muestras 1,3,6,8,9 → **máscara**; verificado que
   MAKL004 crudo trae valores falsos, p. ej. 162 mM, que las refs enmascaran; **no se usa la hoja para G/E**)
   vs. candidatos **no documentados** (glucosa que sube en batch; saltos > k·MAD; biomasa/etanol fuera de lo
   plausible) → **marcados `flag_outlier`, no eliminados**. **No negativos** (recorte ~0 registrado). **Consumo
   de etanol tras agotar glucosa** = señal real, no error.
5. **Consistencia física:** no negativos; balance aproximado por lote `(ΔX+ΔP)/ΔS` ~0.47; **rendimientos
   aparentes ~Yxs 0.14, Yps ~0.34** (requisito ~0.15/0.37; **solo** valores iniciales/rangos, no verdad).
6. **Biomasa vs peso seco:** corr **0.996**, sesgo **+2.9 %** (muestras ≥7, lotes batch); **se usa biomasa de
   referencias**. (Figura `00d`.)
7. **FB separado;** registro hueco.
8. **Salidas:** `data/processed/fermentaciones_limpias.csv` (`lote,n,t_h,X_gL,S_gL,P_gL,DW,S_enmascarada,flag_outlier`),
   `results/reporte_limpieza.{md,json}`, figuras `figuras/00a*,00b*,00c*`.
9. **Tests automáticos** (`tests/`, `pytest`): conteos, tiempos, unidades, máscara solo documentada, no negativos,
   reproducir CSV, respaldo sin `data_raw`, **no-fuga**.

![Datos reales crudos](figuras/00a_datos_crudos.png)
*00a — antes: referencias + máscaras (y valores falsos en MAKL004).*
![Datos reales limpios](figuras/00b_datos_limpios.png)
*00b — después: g/L, tiempos unidos.*
![Outliers](figuras/00c_outliers.png)
*00c — enmascarados (rojo) + outliers marcados; nada eliminado.*
![Biomasa vs DW](figuras/00d_biomasa_vs_DW.png)
*00d — biomasa OD660→g/L vs peso seco DW.*

## 4. Métodos

**Modelo físico (unidades g/L, h; `FermentationModel`).**
`μ(S)=μmax·S/(Ks+S)`; `r_g=μ·X`; `dX/dt=r_g−kd·X`; `dP/dt=α·r_g+β·X·S/(Ks+S)`; `dS/dt=−r_g/Yxs−(1/Yps)·dP/dt`.
Integrado con **LSODA** (1e-8/1e-10); balance de masa ~1e-6; no negativos. `kd` **fijo**. Nominales sintéticos
0.1/1/0.12/0.45/0.2/0.2/0.005. **Datos reales:** μmax nominal 0.3 (rango 0.2–0.8), X0≈0.14, S0≈21, P0≈0–0.3,
t_total≈12.5, kd 0.005; aparentes Yxs~0.15/Yps~0.37 **solo** inicios/rangos. **Modelo simplificado:** sin lag,
sin Crabtree, sin consumo de etanol, sin alimentación/fed-batch.

| Método | Intuición | Pérdida clave | Hiperparámetros | Qué esperamos |
|---|---|---|---|---|
| **Mecanicista** | ajusta θ de las EDO | `Σ‖(ŷ_sim(θ)−y)/escala‖²` | — (kd fijo) | imbatible si modelo bien especificado; sensible a forma/CI |
| **Random Forest** | bosque `t→(X,S,P)` | MSE por árbol | n_estimators, max_depth, seed; **por variable** con máscara | sólido interpolación ruidosa; **no extrapola**; escalonado |
| **MLP** | red `t→(X,S,P)` | `L_datos+L_CI` | capas/ancho, lr, épocas(val), L-BFGS | flexible; **puede negativos**; poca física |
| **PINN** | MLP + física + CI + Softplus | `L_datos+L_CI+λ·L_fisica` | **λ**, arquitectura, n_collocation, épocas, L-BFGS | menos varianza, extrapola, obedece EDO, no negativos |
| **PINN inversa** | además **θ=log k** entrenable | idem + θ aprendida | λ, perturbación inicial | identificabilidad; **Ks difícil**; no presentar como verdad |

**Pérdida total:** `L = L_datos(máscara (n,3)) + L_CI + λ·L_fisica`, escala normalizada; derivadas por **autograd**;
colocación; λ warmup; parada temprana **val**; pulido **L-BFGS** conservado si mejora val; `positive_output`
Softplus. **λ=0** = MLP.

![Arquitectura PINN](figuras/04_arquitectura_pinn.png)
*Arquitectura: t→red→X,S,P; autograd; datos + λ·física + CI; θ entrenable (PINN inversa).*
![Curvas entrenamiento](figuras/09_entrenamiento_pinn.png)
*Pérdidas (datos/CI/física) + validación; mejor época; parada temprana (sintético).*

## 5. Protocolo de evaluación (sin fuga)

**Sintético (Parte 2):** un lote; `train,val,train,test`; t=0 train; hiperparámetros con **3 semillas val
(100–102)**; prueba **una vez**; semillas finales 0–4. *Lección:* **1 semilla de val es inestable** (elegir λ
falló; corregido a 3).

**Datos reales (Parte 3, `parte3.py`): Leave-One-Batch-Out** sobre B1–B4. Fold i: test=Bi, **val=B(i+1)**,
train=resto. **FB excluido.** **Prohibido:** mezclar lote train/test; normalizar con test; elegir hiperparámetros
mirando test. **Normalizer solo train.** λ/arquitectura/épocas con **val + múltiples semillas**. **CI:** no hay
t=0 → protocolo declarado **"se conoce el estado inicial"** (lote aporta su 1.ª muestra; `t'=t−t_primera`; variable
enmascarada→1.er valor válido; aplicado a todos; lote de prueba no aporta nada más que su CI). **Máscara (n,3).**
**Test anti-fuga** `parte3.assert_sin_fuga` + `tests/test_sin_fuga.py`.

**Métricas (g/L):** RMSE/MAE por X,S,P + media; **RMSE normalizado por rango**; **VF** con **parámetros
estimados**; **%negativos**; error relativo de parámetros vs **referencia mecanicista** (no verdad). Media ±
desviación entre folds y semillas.

![Protocolo LOBO](figuras/05_protocolo_lobo.png)
*LOBO + flujo sin fuga.*

## 6. Resultados

**Sintético (Partes 1–2).** Partes condensadas en notebook §6; `results/baseline_numbers.json`. Escenario A
PINN 0.082 vs MLP 1.709 vs RF 3.961; mecanicista 0.000. Escenario B PINN 0.861 ± 0.37 vs MLP 2.893 ± 1.10
(mecanicista 0.868, RF 3.992); VF PINN 0.140 vs MLP 2.726; 0 % neg; ratio test/val PINN 0.73. `kd` fijo.
![Escenario A](figuras/06_escenario_A.png)
![Escenario B](figuras/07_escenario_B.png)
![Positividad](figuras/08_positividad.png)
![Residuos físicos](figuras/12_residuos_fisicos.png)

**Datos reales (Parte 3, LOBO; `results/resumen.csv`, `results/lobo_por_fold.csv`; tablas `results/readme_tablas.md`).**

| Método | RMSE medio | RMSE std | MAE medio | RMSE_norm | VF | %neg |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.9133** | 0.3343 | 0.6123 | 0.0883 | — | 0.00 |
| Mecanicista | 1.0531 | 0.3794 | 0.7276 | 0.0981 | 0.0033 | 0.00 |
| MLP | 1.0889 | 0.3028 | 0.8026 | 0.1043 | 1.1863 | 2.95 |
| PINN | 1.2966 | 0.3211 | 0.9334 | 0.1446 | 0.1872 | 0.00 |

*Lectura honesta.* LOBO mide generalización entre **réplicas muy parecidas** (4 lotes ~21 g/L), no a condiciones
nuevas. RF mejor RMSE; PINN no gana C1 pero sí C2/C3; zona de transición tras agotamiento casi sin datos; señal
de consumo de etanol no modelada. **Criterios:** C1 ❌, C2 ✅, C3 ✅, C4 ✅ (`results/criterios_exito.csv`).

![LOBO predicciones](figuras/13_lobo_predicciones.png)
*Rejilla 3×N + puntos + curvas.*
![LOBO RMSE](figuras/14_lobo_rmse.png)
*Barras RMSE por método/lote.*

**Experimentos (Parte 3 §7; `results/`.***cada uno con figura + interpretación**):*
- **Escasez** (3/5/8/12 pts): `15_escasez.png`, `escasez.csv`. PINN no deja claramente de ganar; RF mejora con n.
- **Ruido** sintético 0/2/5/10/20 %: `16_ruido.png`, `ruido.csv`.
- **Extrapolación** (t≤12→36 sintético; cola real): `17_extrapolacion.png`, `extrapolacion_real.csv`. RF falla.
- **λ** barrido 0…100 + λ=0: `18_lambda.png`, `lambda.csv`. **λ elegido por validación.**
- **PINN inversa:** `20_inversa_real.png`, `19_corr_jacobiano.png`, `19b_perfil_costo.png`, `parametros_inversos.csv`.
  **Ks no identificable** (perfil plano; S no limitante); μmax–Yxs correlacionados; `kd` fijo.
- **Fed-batch FB:** `21_fedbatch.png`, `fedbatch.csv`. Falla honesto (alimentación/hueco; lote cerrado).
- **Ablación:** `ablacion.csv`. **Softplus clave** (sin → negativos + peor); L-BFGS leve.
![Escasez](figuras/15_escasez.png)
![λ](figuras/18_lambda.png)
![PINN inversa](figuras/20_inversa_real.png)
![Identificabilidad](figuras/19b_perfil_costo.png)
![Fed-batch](figuras/21_fedbatch.png)

## 7. Análisis de errores

Mejor modelo **por RMSE de validación** (no test). Error abs vs tiempo por variable/lote (marcando agotamiento);
antes/después; **3–5 ejemplos concretos** (lote, t, variable, real vs predicho) con **hipótesis causal** +
contraste; modelos "malos". `results/analisis_errores.md`. `results/baseline_numbers.json`.
![Error temporal real](figuras/22_error_temporal_real.png)
![Error parte 2](figuras/11_error_parte2.png)

**Hipótesis** (ejemplos): salto Monod en agotamiento; lag no modelado; Crabtree/consumo etanol; error HPLC/OD→DW
(+2.9 %); OD→peso seco; extrapolación fuera de rango / transición sin datos; desajuste (FB); B2 glucosa HPLC.
*(Sintético Parte 1: error numérico máx ~1e-6 justo antes del agotamiento ~15.9 h; transición ~16.5 h.)*

## 8. Conclusiones honestas

- **Funcionó:** mecanicista imbatible con modelo bien especificado; PINN > MLP/RF en sintético; no negativos;
  VF menor; PINN inversa recupera lo identificable; limpieza reproducible; protocolo sin fuga + tests.
- **No funcionó / honesto:** **C1 ❌ en datos reales** (PINN no gana RMSE a MLP/RF; λ→0 mejor val); **Ks no
  identificable**; `kd` fijo; `α,β` correlacionados; **fed-batch** no aplica; LOBO ≠ condiciones nuevas; pocos
  puntos; honesto si C1/C4 no se cumplen.
- **Limitaciones:** pocos lotes (4); 12–13 pts; modelo simplificado (sin lag/Crabtree/consumo etanol/alimentación;
  kd fijo); CI conocida simplifica; métricas sensibles; una cepa/condición; media ± dispersión.
- **Trabajo futuro:** **espectros Raman** densos; modelo extendido; **incertidumbre** bayesiana/ensambles; más
  lotes/condiciones; estimar kd; CV anidada; mejor muestreo en transición.

## 9. Reproducción

```bash
python -m venv .venv && source .venv/bin/activate     # Python >= 3.11 (probado 3.14)
pip install -r requirements.txt
# (opcional) descomprimir dataset real TU Delft en  data_raw/   (NO se sube; ver §3; sin él usa CSV procesado)
jupyter nbconvert --to notebook --execute proyecto_pinn_fermentacion.ipynb --inplace --ExecutePreprocessor.timeout=1200
# o "Restart & Run All".  MODO_RAPIDO=True reduce épocas/semillas (números README = modo completo).
python scripts/generar_readme_tablas.py        # tablas markdown desde results/*
python scripts/verificar_imagenes.py           # comprobar imágenes embebidas
pytest -q                                       # tests (no-fuga, unidades, balance, positividad, limpieza)
```

**Semillas** `SEED=42` + `torch.set_num_threads(1)` + determinismo; CPU o CUDA (`torch.cuda.is_available()`); **no
requiere GPU**. **Tiempo:** `results/tiempos.json` (~15–20 min CPU full; `MODO_RAPIDO` más rápido). **Figuras**
`figuras/` (PNG numeradas, dpi=150; `scripts/verificar_imagenes.py`). **Resultados** `results/`. **Versiones**
`results/versiones.json` + `requirements.txt`. Nada de `data_raw/` ni >5 MB en git (`.gitignore`); commits
locales; **no push**.

## 10. Estructura del repo + créditos y referencias

```
AIFinalProject/
├── README.md                      # informe (este archivo)
├── requirements.txt  .gitignore
├── clases.py                      # núcleo (FermentationModel, NeuralTrainer, MechanisticFitter, TreeBaseline, ...)
├── datos_reales.py                # RealDataLoader + limpieza TU Delft (3.1-3.3, 3.6) + asserts
├── parte3.py                      # Parte 3: LOBO, máscara, multi-lote, experimentos, inversa, identificabilidad
├── visualizacion.py               # graficado reutilizable, paleta fija, guardar_figura
├── proyecto_pinn_fermentacion.ipynb  # notebook narrativo (outputs guardados)
├── data/processed/fermentaciones_limpias.csv   # CSV pequeño limpio (sí se sube; 65 filas)
├── data_raw/                      # dataset original TU Delft (NO se sube; ver §3)
├── figuras/                       # PNG numerados (31), dpi=150, usados aquí
├── results/                       # resumen.csv, parametros_inversos.csv, baseline_numbers.json, reporte_limpieza.*, ...
├── tests/                         # pytest: no-fuga, unidades, balance, positividad, limpieza, máscara
├── scripts/                       # generar_readme_tablas.py, verificar_imagenes.py
└── docs/guion_presentacion.md     # guion 12 min + 3 min preguntas
```

**Créditos / referencias.**
- Datos reales: **Klaverdijk, Ottens & Klijn**, *Rapid Calibration of Raman Spectroscopy Models for Bioreactor
  Monitoring*, **Delft University of Technology**; repositorio *"Data accompanying the PhD dissertation…"*;
  **enlace pendiente `TODO: URL`** (no inventado; pedir DOI/URL). Biomasa calibrada OD660→g/L, contraste peso
  seco; error HPLC documentado B2.
- **Raissi, Perdikaris & Karniadakis (2019)**, *Physics-Informed Neural Networks*, J. Comput. Phys.
- **Monod (1949)**; **Luedeking & Piret (1959)** (cinética de etanol); muerte celular `kd`.
- scikit-learn Random Forest; SciPy `least_squares`/`solve_ivp`; PyTorch autograd/L-BFGS.

*(Ver `docs/guion_presentacion.md`; Partes 1–3 + análisis de errores + criterios; ~20 h/persona.)*
