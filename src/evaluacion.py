"""Entrenamiento, validación cruzada, métricas y comparación de modelos."""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config as cfg
from .modelos import construir_modelos

warnings.filterwarnings("ignore", category=UserWarning)


def metricas(y_true, y_pred) -> dict:
    """MSE, RMSE, MAE y R² en las unidades originales."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _splits_estratificados(df: pd.DataFrame, n_splits: int = cfg.CV_FOLDS):
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=cfg.RANDOM_STATE
    )
    return list(skf.split(df[cfg.FEATURES], df["estacion"]))


def validacion_cruzada(
    df: pd.DataFrame, splits: list | None = None, modelos: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluación 5-fold estratificada por estación con predicciones out-of-fold."""
    splits = splits or _splits_estratificados(df)
    modelos = modelos or construir_modelos()
    X = df[cfg.FEATURES]
    y = df[cfg.TARGET]

    filas = []
    pred_df = df[["fecha", "estacion", cfg.TARGET]].copy()
    pred_df = pred_df.rename(columns={cfg.TARGET: "y"})

    for nombre, modelo in modelos.items():
        oof = np.full(len(df), np.nan)
        fit_t, pred_t = [], []
        rmse_f, mae_f, r2_f = [], [], []
        for tr, te in splits:
            m = clone(modelo)
            t0 = time.perf_counter()
            m.fit(X.iloc[tr], y.iloc[tr])
            fit_t.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            pred = m.predict(X.iloc[te])
            pred_t.append(time.perf_counter() - t0)
            oof[te] = pred
            rmse_f.append(float(np.sqrt(mean_squared_error(y.iloc[te], pred))))
            mae_f.append(float(mean_absolute_error(y.iloc[te], pred)))
            r2_f.append(float(r2_score(y.iloc[te], pred)))
        pred_df[nombre] = oof
        met = metricas(y, oof)
        filas.append(
            {
                "modelo": nombre,
                **met,
                "RMSE_std": float(np.std(rmse_f, ddof=1)),
                "MAE_std": float(np.std(mae_f, ddof=1)),
                "R2_std": float(np.std(r2_f, ddof=1)),
                "tiempo_entrenamiento_s": float(np.mean(fit_t)),
                "tiempo_prediccion_s": float(np.mean(pred_t)),
                "n_folds": len(splits),
            }
        )

    metricas_df = pd.DataFrame(filas).sort_values("RMSE").reset_index(drop=True)
    return metricas_df, pred_df


def baseline_estacion(df: pd.DataFrame, splits: list | None = None) -> dict:
    """Línea base: media histórica de PM2.5 de cada estación."""
    splits = splits or _splits_estratificados(df)
    y = df[cfg.TARGET].to_numpy()
    oof = np.full(len(df), np.nan)
    for tr, te in splits:
        medias = df.iloc[tr].groupby("estacion")[cfg.TARGET].mean()
        global_ = df.iloc[tr][cfg.TARGET].mean()
        oof[te] = df.iloc[te]["estacion"].map(medias).fillna(global_).to_numpy()
    return metricas(y, oof)


def evaluar_holdout(
    df: pd.DataFrame, modelo, test_size: float = cfg.TEST_SIZE
) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    """Ajusta un modelo en 80/20 y devuelve modelo, train y test."""
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=cfg.RANDOM_STATE,
        stratify=df["estacion"],
    )
    m = clone(modelo)
    m.fit(train[cfg.FEATURES], train[cfg.TARGET])
    return m, train, test


def holdout_repetido(
    df: pd.DataFrame, modelos: dict | None = None, n_repeticiones: int = 10
) -> pd.DataFrame:
    """Diez particiones 80/20 estratificadas para medir estabilidad."""
    modelos = modelos or construir_modelos()
    filas = []
    for nombre, modelo in modelos.items():
        rmses, maes, r2s = [], [], []
        for seed in range(n_repeticiones):
            train, test = train_test_split(
                df,
                test_size=cfg.TEST_SIZE,
                random_state=cfg.RANDOM_STATE + seed,
                stratify=df["estacion"],
            )
            m = clone(modelo)
            m.fit(train[cfg.FEATURES], train[cfg.TARGET])
            pred = m.predict(test[cfg.FEATURES])
            rmses.append(
                float(np.sqrt(mean_squared_error(test[cfg.TARGET], pred)))
            )
            maes.append(float(mean_absolute_error(test[cfg.TARGET], pred)))
            r2s.append(float(r2_score(test[cfg.TARGET], pred)))
        filas.append(
            {
                "modelo": nombre,
                "RMSE_medio": float(np.mean(rmses)),
                "RMSE_sd": float(np.std(rmses, ddof=1)),
                "MAE_medio": float(np.mean(maes)),
                "MAE_sd": float(np.std(maes, ddof=1)),
                "R2_medio": float(np.mean(r2s)),
                "R2_sd": float(np.std(r2s, ddof=1)),
                "repeticiones": n_repeticiones,
            }
        )
    return pd.DataFrame(filas).sort_values("RMSE_medio").reset_index(drop=True)


def evaluar_holdout_todos(
    df: pd.DataFrame, modelos: dict | None = None
) -> pd.DataFrame:
    """Métricas train/test de una partición 80/20 fija (semilla 42)."""
    modelos = modelos or construir_modelos()
    train, test = train_test_split(
        df,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=df["estacion"],
    )
    filas = []
    for nombre, modelo in modelos.items():
        m = clone(modelo)
        m.fit(train[cfg.FEATURES], train[cfg.TARGET])
        ptr = m.predict(train[cfg.FEATURES])
        pte = m.predict(test[cfg.FEATURES])
        filas.append(
            {
                "modelo": nombre,
                "RMSE_train": float(
                    np.sqrt(mean_squared_error(train[cfg.TARGET], ptr))
                ),
                "RMSE_test": float(
                    np.sqrt(mean_squared_error(test[cfg.TARGET], pte))
                ),
                "MAE_test": float(mean_absolute_error(test[cfg.TARGET], pte)),
                "R2_train": float(r2_score(train[cfg.TARGET], ptr)),
                "R2_test": float(r2_score(test[cfg.TARGET], pte)),
            }
        )
    return pd.DataFrame(filas).sort_values("RMSE_test").reset_index(drop=True)


def importancia_permutacion(
    modelo, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 20
) -> pd.DataFrame:
    """Importancia por permutación sobre el conjunto de prueba."""
    r = permutation_importance(
        modelo,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=cfg.RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "variable": X_test.columns,
                "importancia": r.importances_mean,
                "std": r.importances_std,
            }
        )
        .sort_values("importancia", ascending=False)
        .reset_index(drop=True)
    )


def resumen_mejor_modelo(metricas_df: pd.DataFrame, baseline: dict) -> dict:
    """Resume el mejor modelo y su mejora frente a la línea base."""
    mejor = metricas_df.iloc[0]
    mejor_mae = metricas_df.sort_values("MAE").iloc[0]
    segundo = metricas_df.iloc[1]
    return {
        "mejor_modelo": str(mejor["modelo"]),
        "mejor_rmse": round(float(mejor["RMSE"]), 3),
        "mejor_mae": round(float(mejor["MAE"]), 3),
        "mejor_r2": round(float(mejor["R2"]), 3),
        "mejor_rmse_std": round(float(mejor["RMSE_std"]), 3),
        "segundo_modelo": str(segundo["modelo"]),
        "segundo_rmse": round(float(segundo["RMSE"]), 3),
        "modelo_menor_mae": str(mejor_mae["modelo"]),
        "menor_mae": round(float(mejor_mae["MAE"]), 3),
        "baseline_rmse": round(float(baseline["RMSE"]), 3),
        "baseline_r2": round(float(baseline["R2"]), 3),
        "mejora_rmse_pct": round(
            float((baseline["RMSE"] - mejor["RMSE"]) / baseline["RMSE"] * 100), 1
        ),
    }


def guardar_resultados(
    metricas_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    holdout: pd.DataFrame,
    repetido: pd.DataFrame,
    resumen: dict,
    importancia: pd.DataFrame,
    baseline: dict,
) -> None:
    """Persiste las tablas y el resumen reproducible en resultados/."""
    metricas_df.to_csv(cfg.METRICS_PATH, index=False, encoding="utf-8-sig", sep=";")
    pred_df.to_csv(cfg.PRED_PATH, index=False, encoding="utf-8-sig", sep=";")
    holdout.to_csv(cfg.HOLDOUT_PATH, index=False, encoding="utf-8-sig", sep=";")
    repetido.to_csv(cfg.REPEAT_PATH, index=False, encoding="utf-8-sig", sep=";")
    importancia.to_csv(cfg.IMPORTANCE_PATH, index=False, encoding="utf-8-sig", sep=";")
    with open(cfg.SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"resumen": resumen, "baseline": baseline},
            f,
            ensure_ascii=False,
            indent=2,
            default=float,
        )
