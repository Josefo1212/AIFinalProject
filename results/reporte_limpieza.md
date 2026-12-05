# Reporte de limpieza — datos reales TU Delft (Klaverdijk et al.)

- Filas crudas por archivo: {'Base_dataset_references.xlsx': 50, 'Test_dataset_references.xlsx': 50, 'Validation_dataset_references.xlsx': 50}
- Filas vacías descartadas: 82
- Duplicados descartados: 0
- Nombres de muestra con espacios (`.strip()`): 45
- Texto sobrante ignorado (p. ej. ': HPLC error'): [': HPLC error']
- Muestras por lote: {'B1': 12, 'B2': 13, 'B3': 13, 'B4': 13, 'FB': 14} (esperado {'B1': 12, 'B2': 13, 'B3': 13, 'B4': 13, 'FB': 14})
- Nulos por columna en referencias: {'Glucose [mM]': 5}
- Nulos por lote en referencias: {'B2': 5}
- Valores enmascarados documentados: ['B2 S1 S_gL', 'B2 S3 S_gL', 'B2 S6 S_gL', 'B2 S8 S_gL', 'B2 S9 S_gL']
- Valores enmascarados no documentados: []
- Candidatos a outlier marcados (NO eliminados): []
- Valores negativos recortados a 0 (ruido ~0): 0
- Unidades convertidas mM->g/L (G ×0.18016, E ×0.04607): 125
- Tiempos recalculados desde timestamp-inoculación: 0
- Valores falsos en hoja cruda enmascarados por referencias: ['MAKL004 #1 G=5.22 mM (enmascarado por referencia)', 'MAKL004 #3 G=162 mM (enmascarado por referencia)', 'MAKL004 #6 G=117 mM (enmascarado por referencia)', 'MAKL004 #8 G=103 mM (enmascarado por referencia)', 'MAKL004 #9 G=86.5 mM (enmascarado por referencia)']
- Lotes con posible incoherencia de masa: []

Notas:
- B1: outliers marcados por reglas simples; ninguno eliminado. Caídas de etanol tras agotamiento de glucosa se tratan como señal real, no error.
- B2: outliers marcados por reglas simples; ninguno eliminado. Caídas de etanol tras agotamiento de glucosa se tratan como señal real, no error.
- B3: outliers marcados por reglas simples; ninguno eliminado. Caídas de etanol tras agotamiento de glucosa se tratan como señal real, no error.
- B4: outliers marcados por reglas simples; ninguno eliminado. Caídas de etanol tras agotamiento de glucosa se tratan como señal real, no error.
- Biomasa OD660->g/L vs peso seco DW (muestras>=7, n=27): correlación=0.9963, sesgo medio=+2.90%. Se usa la columna de biomasa de referencias.
