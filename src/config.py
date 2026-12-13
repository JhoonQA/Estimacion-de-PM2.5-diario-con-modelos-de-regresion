"""Configuración del pipeline de estimación de PM2.5."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datos"
RESULTS_DIR = ROOT / "resultados"
FIG_DIR = RESULTS_DIR / "figuras"

for _p in (DATA_DIR, RESULTS_DIR, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Entrada
_raw_env = os.environ.get("OEFA_RAW", "").strip()
RAW_CANDIDATES = [Path(_raw_env)] if _raw_env else []
RAW_CANDIDATES.append(DATA_DIR / "oefa_calidad_aire_original.csv")

DATASET_PATH = DATA_DIR / "dataset_modelado_oefa.csv"
DICT_PATH = DATA_DIR / "diccionario_datos.csv"
AUDIT_PATH = RESULTS_DIR / "resumen_kdd.json"
STATION_PATH = RESULTS_DIR / "estaciones_resumen.csv"

# Resultados
METRICS_PATH = RESULTS_DIR / "metricas_modelos.csv"
PRED_PATH = RESULTS_DIR / "predicciones_oof.csv"
IMPORTANCE_PATH = RESULTS_DIR / "importancia_variables.csv"
HOLDOUT_PATH = RESULTS_DIR / "holdout_metricas.csv"
REPEAT_PATH = RESULTS_DIR / "holdout_repetido.csv"
SUMMARY_PATH = RESULTS_DIR / "resumen_resultados.json"

RESULTADOS_REQUERIDOS = (
    METRICS_PATH,
    PRED_PATH,
    IMPORTANCE_PATH,
    HOLDOUT_PATH,
    REPEAT_PATH,
    SUMMARY_PATH,
)

# Reproducibilidad
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_JOBS = -1

# Variable objetivo y predictores
TARGET = "pm25_ug_m3"
FEATURES_NUM = [
    "pm10_ug_m3",
    "temperatura_media_c",
    "temperatura_rango_c",
    "humedad_media_pct",
    "viento_medio_ms",
    "viento_max_ms",
    "direccion_sin",
    "direccion_cos",
    "presion_hpa",
    "precipitacion_log_mm",
    "mes_sin",
    "mes_cos",
    "dia_anio_sin",
    "dia_anio_cos",
    "fin_semana",
]
FEATURES_CAT = ["estacion"]
FEATURES = FEATURES_NUM + FEATURES_CAT

# Nombres y etiquetas
MODELOS_CORTOS = {
    "Regresión Lineal": "Lineal",
    "KNNR": "KNNR",
    "DTR": "DTR",
    "RFR": "RFR",
    "SVMR": "SVMR",
    "ANNR": "ANNR",
}
LABELS = {
    "pm25_ug_m3": "PM2.5 (µg/m³)",
    "pm10_ug_m3": "PM10 (µg/m³)",
    "temperatura_media_c": "Temperatura media (°C)",
    "temperatura_rango_c": "Rango térmico (°C)",
    "humedad_media_pct": "Humedad relativa (%)",
    "viento_medio_ms": "Viento medio (m/s)",
    "viento_max_ms": "Viento máximo (m/s)",
    "direccion_sin": "Dirección del viento (sen)",
    "direccion_cos": "Dirección del viento (cos)",
    "presion_hpa": "Presión (hPa)",
    "precipitacion_log_mm": "log(1 + precipitación)",
    "mes_sin": "Estacionalidad mensual (sen)",
    "mes_cos": "Estacionalidad mensual (cos)",
    "dia_anio_sin": "Estacionalidad diaria (sen)",
    "dia_anio_cos": "Estacionalidad diaria (cos)",
    "fin_semana": "Fin de semana",
    "estacion": "Estación",
}

# Paleta para figuras
COLORS = {
    "navy": "#1F2A44",
    "teal": "#2A7F7F",
    "orange": "#C55A11",
    "gray": "#7F7F7F",
    "red": "#A63A3A",
}
MODEL_COLORS = {
    "Regresión Lineal": "#1F2A44",
    "KNNR": "#2E5EAA",
    "DTR": "#4E7A3A",
    "RFR": "#2A7F7F",
    "SVMR": "#C55A11",
    "ANNR": "#A63A3A",
}

# Hiperparámetros
HYPERPARAMS = {
    "Regresión Lineal": {},
    "KNNR": {"n_neighbors": 7, "weights": "distance", "p": 1},
    "DTR": {"max_depth": 6, "min_samples_leaf": 2, "min_samples_split": 2},
    "RFR": {
        "n_estimators": 300,
        "max_depth": 20,
        "min_samples_leaf": 1,
        "max_features": 0.5,
    },
    "SVMR": {"kernel": "rbf", "C": 100, "epsilon": 0.05, "gamma": 0.01},
    "ANNR": {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.001,
        "learning_rate_init": 0.005,
        "max_iter": 2500,
        "early_stopping": True,
        "n_iter_no_change": 25,
        "validation_fraction": 0.15,
    },
}

# Trazabilidad
FUENTE = (
    "OEFA. Vigilancia y Seguimiento ambiental en la calidad del aire. "
    "Plataforma Nacional de Datos Abiertos del Perú."
)
RAW_SHA256 = "1f09a8064ee0aed0b3a9a0a90b96f63ce226b45a969dace49f73e45134f26d92"
RAW_BYTES = 1317949839
RAW_URL = (
    "https://www.datosabiertos.gob.pe/dataset/"
    "vigilancia-y-seguimiento-ambiental-en-la-calidad-del-aire-"
    "organismo-de-evaluaci%C3%B3n-y"
)
