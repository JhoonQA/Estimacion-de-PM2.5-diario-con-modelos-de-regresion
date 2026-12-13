# Proyecto OEFA · Calidad del aire

Código del pipeline KDD para estimar la concentración diaria de PM2.5 en las estaciones de vigilancia del OEFA. Incluye la preparación de datos, el entrenamiento y la validación de seis regresores, y las figuras de comparación y diagnóstico. No incluye datos, resultados ni artefactos.

## Datos

- Fuente: OEFA, *Vigilancia y Seguimiento ambiental en la calidad del aire*, Plataforma Nacional de Datos Abiertos del Perú (ODC-BY).
- URL de descarga y hash SHA-256: `src/config.py` (`RAW_URL`, `RAW_SHA256`).
- Variable objetivo: `pm25_ug_m3`.
- Predictores: PM10, meteorología, calendario y estación (15 numéricas + 1 categórica; 26 columnas tras one-hot).
- Dataset modelado: 1,849 días-estación, 11 estaciones, 2020-01-23 a 2022-12-31.

Para ejecutar, descargue el CSV original (2.88 M filas, 1.3 GB) y guárdelo como `datos/oefa_calidad_aire_original.csv`, o defina la variable de entorno `OEFA_RAW` con su ruta. Si ya existe `datos/dataset_modelado_oefa.csv`, el pipeline lo reutiliza.

## Estructura

```text
Proyecto_OEFA_Calidad_Aire/
├── main.py
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── config.py
    ├── preparacion.py
    ├── modelos.py
    ├── evaluacion.py
    └── graficos.py
```

## Requisitos y ejecución

- Python 3.12.
- `pip install -r requirements.txt`.

```bash
python main.py --todo          # datos, modelos y figuras
python main.py --solo-datos    # solo construye el dataset
python main.py --solo-modelos  # solo entrena y evalúa
python main.py --solo-figuras  # solo regenera las figuras
python main.py --reconstruir   # vuelve a leer el CSV original
python main.py --reentrenar    # recalcula modelos y métricas
python main.py --raw RUTA      # ruta alternativa del CSV original
```

Los archivos generados se guardan en `datos/` (dataset y diccionario) y `resultados/` (métricas, predicciones, importancia y figuras).

## Figuras de comparación

- `comparacion_cv.png`: RMSE y R² con validación cruzada 5-fold.
- `comparacion_holdout.png`: CV frente a holdout 80/20.
- `real_vs_predicho.png`: dispersión observado frente a predicho del mejor modelo.
- `residuales.png`: distribución de residuales y residual frente a la predicción.
- `importancia_variables.png`: importancia por permutación.
- `costo_computacional.png`: tiempos medios de entrenamiento y predicción.

## Resultados (validación cruzada 5-fold)

| Modelo | RMSE (µg/m³) | R² |
|---|---:|---:|
| ANNR | 2.880 | 0.904 |
| SVMR | 3.078 | 0.890 |
| RFR | 3.085 | 0.890 |
| Regresión Lineal | 3.378 | 0.868 |
| KNNR | 3.848 | 0.828 |
| DTR | 4.097 | 0.805 |

La línea base por estación obtiene RMSE 5.855 y R² 0.603. El mejor modelo reduce el RMSE en 50.8%. En el holdout 80/20, SVMR obtiene RMSE 2.592 y R² 0.920.
