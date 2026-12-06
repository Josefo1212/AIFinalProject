<!-- Tablas autogeneradas desde results/* por scripts/generar_readme_tablas.py; no editar a mano. -->

## Tabla resumen final (results/resumen.csv)

| método        | escenario                     |   n |   RMSE medio |   RMSE std |   MAE medio | RMSE_norm   | VF     |   %neg |
|:--------------|:------------------------------|----:|-------------:|-----------:|------------:|:------------|:-------|-------:|
| Random Forest | real LOBO (B1-B4)             |  12 |       0.9133 |     0.3343 |      0.6123 | 0.0883      | —      | 0      |
| Mecanicista   | real LOBO (B1-B4)             |  12 |       1.0531 |     0.3794 |      0.7276 | 0.0981      | 0.0033 | 0      |
| MLP           | real LOBO (B1-B4)             |  12 |       1.0889 |     0.3028 |      0.8026 | 0.1043      | 1.1863 | 2.9537 |
| PINN          | real LOBO (B1-B4)             |  12 |       1.2966 |     0.3211 |      0.9334 | 0.1446      | 0.1872 | 0      |
| Mecanicista   | sintético A (limpio)          |   4 |       0      |     0      |      0      | —           | —      | 0      |
| PINN          | sintético A (limpio)          |   4 |       0.0817 |     0      |      0.0688 | —           | 0.0789 | 0      |
| MLP           | sintético A (limpio)          |   4 |       1.7086 |     0      |      1.1882 | —           | 2.3145 | 8.3333 |
| Random Forest | sintético A (limpio)          |   4 |       3.9605 |     0      |      2.4611 | —           | —      | 0      |
| PINN          | sintético B (5% ruido, 5 sem) |   5 |       0.8613 |     0.3747 |      0.5468 | —           | 0.1404 | 0      |
| Mecanicista   | sintético B (5% ruido, 5 sem) |   5 |       0.8677 |     0.2654 |      0.5643 | —           | —      | 0      |
| MLP           | sintético B (5% ruido, 5 sem) |   5 |       2.8929 |     1.1496 |      2.3806 | —           | 2.7258 | 8.3333 |
| Random Forest | sintético B (5% ruido, 5 sem) |   5 |       3.9923 |     0.1324 |      2.4729 | —           | —      | 0      |

## LOBO por método (media entre folds × semillas)

| Método        |   RMSE X |   RMSE S |   RMSE P |   RMSE medio |   MAE medio |   RMSE_norm medio | Violación física   |   % negativos |
|:--------------|---------:|---------:|---------:|-------------:|------------:|------------------:|:-------------------|--------------:|
| MLP           |   0.3025 |   2.0948 |   0.8695 |       1.0889 |      0.8026 |            0.1043 | 1.1863             |        2.9537 |
| Mecanicista   |   0.286  |   2.101  |   0.7721 |       1.0531 |      0.7276 |            0.0981 | 0.0033             |        0      |
| PINN          |   0.3198 |   1.6866 |   1.8833 |       1.2966 |      0.9334 |            0.1446 | 0.1872             |        0      |
| Random Forest |   0.2526 |   1.7179 |   0.7695 |       0.9133 |      0.6123 |            0.0883 | —                  |        0      |

## PINN inversa — parámetros por lote (media, dispersión)

| lote   |   mu_max_mean |   mu_max_std |   K_s_mean |   K_s_std |   Y_xs_mean |   Y_xs_std |   Y_ps_mean |   Y_ps_std |   alpha_mean |   alpha_std |   beta_mean |   beta_std |
|:-------|--------------:|-------------:|-----------:|----------:|------------:|-----------:|------------:|-----------:|-------------:|------------:|------------:|-----------:|
| B1     |        0.5105 |       0.0103 |     2.7561 |    0.2024 |      0.275  |     0.0538 |      0.7646 |     0.1646 |       0.5777 |      0.0225 |      0.9973 |     0.0262 |
| B2     |        0.4427 |       0.01   |     2.3591 |    0.254  |      0.2709 |     0.055  |      0.7348 |     0.1654 |       0.4998 |      0.0249 |      0.8719 |     0.0282 |
| B3     |        0.4327 |       0.0181 |     2.492  |    0.3933 |      0.2778 |     0.0565 |      0.7728 |     0.1808 |       0.51   |      0.0185 |      0.8451 |     0.0382 |
| B4     |        0.4851 |       0.0133 |     2.6055 |    0.2946 |      0.281  |     0.0546 |      0.7661 |     0.1797 |       0.4928 |      0.0221 |      0.8963 |     0.0301 |

## Criterios de éxito (✅/❌)

| criterio                                            | número                         | ✅/❌   |
|:----------------------------------------------------|:-------------------------------|:--------|
| C1 física no daña (RMSE PINN ≤ MLP, LOBO)           | RMSE PINN=1.2966 vs MLP=1.0889 | ❌      |
| C2 positividad (PINN 0% neg; < MLP)                 | PINN=0.00% vs MLP=2.95%        | ✅      |
| C3 VF PINN < VF MLP (params estimados)              | PINN=0.1872 vs MLP=1.186       | ✅      |
| C4 params en rango plausible + error rel. reportado | 59/72=0.82                     | ✅      |
