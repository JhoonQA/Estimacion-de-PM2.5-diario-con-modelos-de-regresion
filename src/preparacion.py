"""KDD: selección, limpieza, transformación y consolidación del dataset OEFA.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

# Columnas del recurso original que participan en el modelado.
RAW_COLS = [
    "NOMBRE_PUNTO",
    "DEPARTAMENTO",
    "PROVINCIA",
    "DISTRITO",
    "ALTITUD",
    "ESTE",
    "NORTE",
    "FECHA_INICIO",
    "HORA_INICIO",
    "TIPO_ANALISIS",
    "PERIODO",
    "UNIDAD_MEDIDA",
    "TEMPERATURA",
    "HUMEDAD_RELATIVA",
    "VELOCIDAD_VIENTO",
    "DIRECCION_VIENTO",
    "PRESION_BAROMETRICA",
    "PRECIPITACION",
    "PM10",
    "PM2.5",
]

NUM_COLS = [
    "TEMPERATURA",
    "HUMEDAD_RELATIVA",
    "VELOCIDAD_VIENTO",
    "DIRECCION_VIENTO",
    "PRESION_BAROMETRICA",
    "PRECIPITACION",
    "PM10",
    "PM2.5",
]

# Rangos físicos usados como filtro de calidad. No eliminan episodios altos
# reales; solo valores incompatibles con una medición ambiental.
RANGOS = {
    "TEMPERATURA": (-40.0, 50.0),
    "HUMEDAD_RELATIVA": (0.0, 100.0),
    "VELOCIDAD_VIENTO": (0.0, 30.0),
    "DIRECCION_VIENTO": (0.0, 360.0),
    "PRECIPITACION": (0.0, 200.0),
    "presion_hpa": (500.0, 1100.0),
}

MET_DAILY = [
    "temperatura_media_c",
    "temperatura_min_c",
    "temperatura_max_c",
    "temperatura_rango_c",
    "humedad_media_pct",
    "humedad_min_pct",
    "humedad_max_pct",
    "viento_medio_ms",
    "viento_max_ms",
    "direccion_sin",
    "direccion_cos",
    "presion_hpa",
    "precipitacion_total_mm",
    "precipitacion_max_mm",
]


def _a_numero(serie: pd.Series) -> pd.Series:
    """Convierte texto con '-', 'NA' y coma decimal a numérico."""
    s = serie.astype("string").str.strip()
    s = s.mask(s.isin(["-", "NA", "NaN", "", "None"]))
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def localizar_crudo(ruta: str | Path | None = None) -> Path:
    """Devuelve la ruta del CSV original o lanza un error explicativo."""
    if ruta is not None:
        p = Path(ruta)
        if p.exists():
            return p
        raise FileNotFoundError(f"No existe el archivo indicado: {p}")
    for p in cfg.RAW_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(
        "No se encontró el CSV original de OEFA. Colóquelo en datos/ "
        "o defina la variable de entorno OEFA_RAW."
    )


def leer_crudo(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV original y normaliza fechas y valores numéricos."""
    df = pd.read_csv(
        ruta,
        sep=";",
        encoding="utf-8-sig",
        usecols=RAW_COLS,
        dtype=str,
        low_memory=False,
    )
    df["fecha"] = pd.to_datetime(
        df["FECHA_INICIO"].astype("string").str.strip(),
        errors="coerce",
        format="%Y-%m-%d",
    )
    for c in NUM_COLS:
        df[c] = _a_numero(df[c])
    return df


def _agregar_pm(df: pd.DataFrame, columna: str, nombre: str) -> pd.DataFrame:
    """Agrega una medición de material particulado a escala diaria."""
    d = df[
        df[columna].notna()
        & df["PERIODO"].fillna("").str.lower().str.contains("1 hora", regex=False)
    ].copy()
    d.loc[(d[columna] < 0) | (d[columna] > 1000), columna] = np.nan
    d = d.dropna(subset=[columna])
    g = (
        d.groupby(["NOMBRE_PUNTO", "fecha"])[columna]
        .agg(["mean", "max", "size"])
        .reset_index()
        .rename(
            columns={
                "mean": nombre,
                "max": f"{nombre}_max",
                "size": f"{nombre}_n",
            }
        )
    )
    return g


def _agregar_meteo(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables meteorológicas a escala diaria."""
    met = df[df["TIPO_ANALISIS"].fillna("").str.contains("Meteor", na=False)].copy()
    met["presion_hpa"] = np.where(
        met["UNIDAD_MEDIDA"].fillna("").str.strip().str.lower() == "mmhg",
        met["PRESION_BAROMETRICA"] * 1.33322,
        met["PRESION_BAROMETRICA"],
    )
    for c, (lo, hi) in RANGOS.items():
        met.loc[(met[c] < lo) | (met[c] > hi), c] = np.nan
    met["direccion_sin"] = np.sin(np.deg2rad(met["DIRECCION_VIENTO"]))
    met["direccion_cos"] = np.cos(np.deg2rad(met["DIRECCION_VIENTO"]))

    g = met.groupby(["NOMBRE_PUNTO", "fecha"]).agg(
        temperatura_media_c=("TEMPERATURA", "mean"),
        temperatura_min_c=("TEMPERATURA", "min"),
        temperatura_max_c=("TEMPERATURA", "max"),
        humedad_media_pct=("HUMEDAD_RELATIVA", "mean"),
        humedad_min_pct=("HUMEDAD_RELATIVA", "min"),
        humedad_max_pct=("HUMEDAD_RELATIVA", "max"),
        viento_medio_ms=("VELOCIDAD_VIENTO", "mean"),
        viento_max_ms=("VELOCIDAD_VIENTO", "max"),
        direccion_sin=("direccion_sin", "mean"),
        direccion_cos=("direccion_cos", "mean"),
        presion_hpa=("presion_hpa", "mean"),
        precipitacion_total_mm=("PRECIPITACION", "sum"),
        precipitacion_max_mm=("PRECIPITACION", "max"),
        met_n=("TEMPERATURA", "count"),
    )
    g = g.reset_index()
    g["temperatura_rango_c"] = g["temperatura_max_c"] - g["temperatura_min_c"]

    # Días con temperatura, humedad y viento máximos iguales a cero: el
    # export registra un centinela de inicialización, no una medición real.
    centinela = (
        (g["temperatura_max_c"] == 0)
        & (g["humedad_max_pct"] == 0)
        & (g["viento_max_ms"] == 0)
    )
    g.loc[centinela, MET_DAILY] = np.nan
    return g, int(centinela.sum())


def _metadatos(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("NOMBRE_PUNTO")
        .agg(
            departamento=("DEPARTAMENTO", "first"),
            provincia=("PROVINCIA", "first"),
            distrito=("DISTRITO", "first"),
            altitud_m=("ALTITUD", "first"),
            este_utm=("ESTE", "first"),
            norte_utm=("NORTE", "first"),
        )
        .reset_index()
    )


def construir_dataset(
    ruta_cruda: str | Path | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Ejecuta el KDD completo y devuelve dataset, auditoría y tabla de estaciones."""
    ruta = localizar_crudo(ruta_cruda)
    df = leer_crudo(ruta)
    audit: dict = {
        "archivo": ruta.name,
        "filas_crudas": int(len(df)),
        "columnas_crudas": 36,
        "fechas_invalidas": int(df["fecha"].isna().sum()),
        "estaciones_crudas": int(df["NOMBRE_PUNTO"].nunique()),
        "periodo_crudo": [
            str(df["fecha"].min().date()),
            str(df["fecha"].max().date()),
        ],
    }
    df = df.dropna(subset=["fecha"]).copy()

    # Una fila por estación, fecha, hora, unidad y vector de mediciones.
    llave = [
        "NOMBRE_PUNTO",
        "fecha",
        "HORA_INICIO",
        "UNIDAD_MEDIDA",
        "TEMPERATURA",
        "HUMEDAD_RELATIVA",
        "VELOCIDAD_VIENTO",
        "DIRECCION_VIENTO",
        "PRESION_BAROMETRICA",
        "PRECIPITACION",
        "PM10",
        "PM2.5",
    ]
    duplicados = int(df.duplicated(subset=llave).sum())
    df = df.drop_duplicates(subset=llave).copy()
    audit["duplicados_medicion"] = duplicados
    audit["filas_tras_dedup"] = int(len(df))

    pm25 = _agregar_pm(df, "PM2.5", "pm25_ug_m3")
    pm10 = _agregar_pm(df, "PM10", "pm10_ug_m3")
    met, centinelas = _agregar_meteo(df)
    meta = _metadatos(df)

    audit["pm25_filas_validas"] = int(df["PM2.5"].notna().sum())
    audit["pm25_dias_estacion"] = int(len(pm25))
    audit["pm10_dias_estacion"] = int(len(pm10))
    audit["met_dias_estacion"] = int(len(met))
    audit["met_dias_centinela"] = centinelas

    m = (
        pm25.merge(pm10, on=["NOMBRE_PUNTO", "fecha"], how="left")
        .merge(met, on=["NOMBRE_PUNTO", "fecha"], how="inner")
        .merge(meta, on="NOMBRE_PUNTO", how="left")
    )
    audit["fusion_inicial"] = int(len(m))
    estaciones_con_met = set(
        m.dropna(
            subset=["temperatura_media_c", "humedad_media_pct", "viento_medio_ms"]
        )["NOMBRE_PUNTO"].unique()
    )

    est = meta.copy()
    est = est.merge(
        pm25.groupby("NOMBRE_PUNTO")
        .agg(
            dias_pm25=("pm25_ug_m3", "size"),
            pm25_medio=("pm25_ug_m3", "mean"),
            fraccion_cero=("pm25_ug_m3", lambda s: float((s == 0).mean())),
        )
        .reset_index(),
        on="NOMBRE_PUNTO",
        how="left",
    )
    est = est.merge(
        met.groupby("NOMBRE_PUNTO")
        .agg(
            temp_validos=("temperatura_media_c", "count"),
            met_dias=("fecha", "size"),
        )
        .reset_index(),
        on="NOMBRE_PUNTO",
        how="left",
    )
    est = est.merge(
        df.groupby("NOMBRE_PUNTO").size().rename("filas_crudas").reset_index(),
        on="NOMBRE_PUNTO",
        how="left",
    )

    # Estaciones con PM2.5 casi siempre en cero: fallo instrumental, no aire limpio.
    cero = m.groupby("NOMBRE_PUNTO")["pm25_ug_m3"].apply(
        lambda s: float((s == 0).mean())
    )
    malas = set(cero[cero > 0.80].index)
    m = m[~m["NOMBRE_PUNTO"].isin(malas)].copy()
    audit["estaciones_excluidas_cero"] = sorted(malas)
    audit["filas_tras_cero"] = int(len(m))

    # Mínimo de seis observaciones horarias para una media diaria estable.
    m = m[m["pm25_ug_m3_n"] >= 6].copy()
    audit["filas_tras_horas"] = int(len(m))

    # La meteorología y PM10 deben estar disponibles para el mismo día.
    m = m.dropna(
        subset=["temperatura_media_c", "humedad_media_pct", "viento_medio_ms", "pm10_ug_m3"]
    ).copy()
    audit["filas_tras_met"] = int(len(m))

    # Estaciones con historia mínima para estimar un efecto propio.
    conteo = m.groupby("NOMBRE_PUNTO").size()
    conservar = set(conteo[conteo >= 10].index)
    m = m[m["NOMBRE_PUNTO"].isin(conservar)].copy()
    audit["estaciones_excluidas_pocos_dias"] = sorted(
        set(conteo.index) - conservar
    )
    audit["filas_finales"] = int(len(m))
    audit["estaciones_finales"] = int(m["NOMBRE_PUNTO"].nunique())

    # Variables de calendario y transformaciones monótonas.
    m["anio"] = m["fecha"].dt.year
    m["mes"] = m["fecha"].dt.month
    m["dia_semana"] = m["fecha"].dt.day_of_week
    m["mes_sin"] = np.sin(2 * np.pi * m["mes"] / 12)
    m["mes_cos"] = np.cos(2 * np.pi * m["mes"] / 12)
    dia = m["fecha"].dt.day_of_year
    m["dia_anio_sin"] = np.sin(2 * np.pi * dia / 365.25)
    m["dia_anio_cos"] = np.cos(2 * np.pi * dia / 365.25)
    m["precipitacion_log_mm"] = np.log1p(m["precipitacion_total_mm"].clip(lower=0))
    m["fin_semana"] = (m["dia_semana"] >= 5).astype(int)

    m = m.rename(columns={"NOMBRE_PUNTO": "estacion"})
    orden = [
        "estacion",
        "fecha",
        "anio",
        "mes",
        "dia_semana",
        "pm25_ug_m3",
        "pm25_ug_m3_max",
        "pm25_ug_m3_n",
        "pm10_ug_m3",
        "pm10_ug_m3_max",
        "pm10_ug_m3_n",
        "temperatura_media_c",
        "temperatura_min_c",
        "temperatura_max_c",
        "temperatura_rango_c",
        "humedad_media_pct",
        "humedad_min_pct",
        "humedad_max_pct",
        "viento_medio_ms",
        "viento_max_ms",
        "direccion_sin",
        "direccion_cos",
        "presion_hpa",
        "precipitacion_total_mm",
        "precipitacion_max_mm",
        "precipitacion_log_mm",
        "mes_sin",
        "mes_cos",
        "dia_anio_sin",
        "dia_anio_cos",
        "fin_semana",
        "departamento",
        "provincia",
        "distrito",
        "altitud_m",
        "este_utm",
        "norte_utm",
    ]
    m = m[[c for c in orden if c in m.columns]]
    m = m.sort_values(["estacion", "fecha"]).reset_index(drop=True)

    # Tabla de auditoría por estación, con el motivo de inclusión/exclusión.
    est = est.rename(columns={"NOMBRE_PUNTO": "estacion"})
    est = est.merge(
        m.groupby("estacion")
        .agg(
            dias_finales=("pm25_ug_m3", "size"),
            pm25_final=("pm25_ug_m3", "mean"),
            pm10_final=("pm10_ug_m3", "mean"),
        )
        .reset_index(),
        on="estacion",
        how="left",
    )

    incluidas = set(m["estacion"].unique())
    excluidas_cero = set(audit["estaciones_excluidas_cero"])
    excluidas_dias = set(audit["estaciones_excluidas_pocos_dias"])
    con_pm25 = set(est.loc[est["dias_pm25"].fillna(0) > 0, "estacion"])

    def motivo(nombre: str) -> str:
        if nombre not in con_pm25:
            return "Sin registros de PM2.5"
        if nombre in excluidas_cero:
            return "PM2.5 con >80% ceros"
        if nombre not in estaciones_con_met:
            return "Sin meteorología válida"
        if nombre in excluidas_dias:
            return "<10 días válidos"
        if nombre in incluidas:
            return "Incluida"
        return "Sin días con PM10 y meteorología"

    est["motivo"] = est["estacion"].map(motivo)
    est = est.sort_values(["motivo", "estacion"]).reset_index(drop=True)

    audit["perfil"] = perfil_eda(m)
    audit["perfil"]["nulos_pct"] = {
        c: round(float(m[c].isna().mean() * 100), 2) for c in m.columns
    }
    return m, audit, est


def perfil_eda(df: pd.DataFrame) -> dict:
    """Resumen numérico del dataset modelado."""
    y = df[cfg.TARGET]
    corr = df[
        [
            cfg.TARGET,
            "pm10_ug_m3",
            "humedad_media_pct",
            "temperatura_media_c",
            "presion_hpa",
        ]
    ].corr(numeric_only=True)
    return {
        "n": int(len(df)),
        "estaciones": int(df["estacion"].nunique()),
        "fecha_min": str(df["fecha"].min().date()),
        "fecha_max": str(df["fecha"].max().date()),
        "target_media": round(float(y.mean()), 3),
        "target_mediana": round(float(y.median()), 3),
        "target_sd": round(float(y.std(ddof=1)), 3),
        "target_min": round(float(y.min()), 3),
        "target_max": round(float(y.max()), 3),
        "pm10_media": round(float(df["pm10_ug_m3"].mean()), 3),
        "pm10_sd": round(float(df["pm10_ug_m3"].std(ddof=1)), 3),
        "corr_pm10": round(float(corr.loc[cfg.TARGET, "pm10_ug_m3"]), 3),
        "corr_humedad": round(float(corr.loc[cfg.TARGET, "humedad_media_pct"]), 3),
        "corr_temperatura": round(float(corr.loc[cfg.TARGET, "temperatura_media_c"]), 3),
        "corr_presion": round(float(corr.loc[cfg.TARGET, "presion_hpa"]), 3),
    }


def guardar_dataset(df: pd.DataFrame, ruta: str | Path | None = None) -> Path:
    ruta = Path(ruta) if ruta is not None else cfg.DATASET_PATH
    df.to_csv(ruta, index=False, encoding="utf-8-sig", sep=";", decimal=".")
    return ruta


def cargar_dataset(ruta: str | Path | None = None) -> pd.DataFrame:
    ruta = Path(ruta) if ruta is not None else cfg.DATASET_PATH
    df = pd.read_csv(ruta, sep=";", encoding="utf-8-sig", decimal=".")
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    return df


def guardar_auditoria(audit: dict, est: pd.DataFrame) -> None:
    with open(cfg.AUDIT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    est.to_csv(cfg.STATION_PATH, index=False, encoding="utf-8-sig", sep=";")


def generar_diccionario(df: pd.DataFrame) -> pd.DataFrame:
    """Diccionario de la tabla final, con rol y unidad de cada columna."""
    definiciones = {
        "estacion": ("Código de la estación de monitoreo", "-", "ID"),
        "fecha": ("Fecha del registro diario", "AAAA-MM-DD", "ID"),
        "anio": ("Año del registro", "año", "EDA"),
        "mes": ("Mes del registro (1-12)", "mes", "EDA"),
        "dia_semana": ("Día de la semana (0=lunes)", "día", "EDA"),
        "pm25_ug_m3": ("Media diaria de PM2.5", "µg/m³", "Y"),
        "pm25_ug_m3_max": ("Máximo horario de PM2.5 del día", "µg/m³", "calidad"),
        "pm25_ug_m3_n": ("Número de horas válidas de PM2.5", "horas", "calidad"),
        "pm10_ug_m3": ("Media diaria de PM10", "µg/m³", "X"),
        "pm10_ug_m3_max": ("Máximo horario de PM10 del día", "µg/m³", "calidad"),
        "pm10_ug_m3_n": ("Número de horas válidas de PM10", "horas", "calidad"),
        "temperatura_media_c": ("Temperatura media diaria", "°C", "X"),
        "temperatura_min_c": ("Temperatura mínima diaria", "°C", "EDA"),
        "temperatura_max_c": ("Temperatura máxima diaria", "°C", "EDA"),
        "temperatura_rango_c": ("Máximo menos mínimo de temperatura", "°C", "X"),
        "humedad_media_pct": ("Humedad relativa media", "%", "X"),
        "humedad_min_pct": ("Humedad relativa mínima", "%", "EDA"),
        "humedad_max_pct": ("Humedad relativa máxima", "%", "EDA"),
        "viento_medio_ms": ("Velocidad media del viento", "m/s", "X"),
        "viento_max_ms": ("Velocidad máxima del viento", "m/s", "X"),
        "direccion_sin": ("Seno de la dirección media del viento", "-", "X"),
        "direccion_cos": ("Coseno de la dirección media del viento", "-", "X"),
        "presion_hpa": ("Presión barométrica media (convertida a hPa)", "hPa", "X"),
        "precipitacion_total_mm": ("Precipitación acumulada diaria", "mm", "EDA"),
        "precipitacion_max_mm": ("Precipitación horaria máxima", "mm", "EDA"),
        "precipitacion_log_mm": ("log(1 + precipitación acumulada)", "log(mm)", "X"),
        "mes_sin": ("Seno de la estacionalidad mensual", "-", "X"),
        "mes_cos": ("Coseno de la estacionalidad mensual", "-", "X"),
        "dia_anio_sin": ("Seno de la estacionalidad diaria", "-", "X"),
        "dia_anio_cos": ("Coseno de la estacionalidad diaria", "-", "X"),
        "fin_semana": ("Indicador de sábado o domingo", "0/1", "X"),
        "departamento": ("Departamento de la estación", "-", "metadata"),
        "provincia": ("Provincia de la estación", "-", "metadata"),
        "distrito": ("Distrito de la estación", "-", "metadata"),
        "altitud_m": ("Altitud de la estación", "m", "metadata"),
        "este_utm": ("Coordenada UTM Este", "m", "metadata"),
        "norte_utm": ("Coordenada UTM Norte", "m", "metadata"),
    }
    filas = []
    for c in df.columns:
        desc, unidad, rol = definiciones.get(c, ("Sin definición", "-", "-"))
        filas.append({"columna": c, "descripcion": desc, "unidad": unidad, "rol": rol})
    return pd.DataFrame(filas)
