"""Pipeline de estimación de PM2.5 diario."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as cfg  # noqa: E402


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _faltantes() -> list[Path]:
    return [p for p in cfg.RESULTADOS_REQUERIDOS if not p.exists()]


def _cargar_resultados() -> dict:
    metricas = pd.read_csv(cfg.METRICS_PATH, sep=";", encoding="utf-8-sig")
    pred = pd.read_csv(cfg.PRED_PATH, sep=";", encoding="utf-8-sig")
    pred["fecha"] = pd.to_datetime(pred["fecha"], errors="coerce")
    importancia = pd.read_csv(
        cfg.IMPORTANCE_PATH, sep=";", encoding="utf-8-sig"
    )
    holdout = pd.read_csv(cfg.HOLDOUT_PATH, sep=";", encoding="utf-8-sig")
    repetido = pd.read_csv(cfg.REPEAT_PATH, sep=";", encoding="utf-8-sig")
    resumen_json = json.loads(cfg.SUMMARY_PATH.read_text(encoding="utf-8"))
    return {
        "metricas": metricas,
        "pred": pred,
        "importancia": importancia,
        "holdout": holdout,
        "repetido": repetido,
        "baseline": resumen_json["baseline"],
        "resumen": resumen_json["resumen"],
        "mejor": str(metricas.iloc[0]["modelo"]),
    }


def etapa_datos(reconstruir: bool, raw: Path | None) -> pd.DataFrame:
    """Construye o carga el dataset modelado y sus metadatos."""
    from src.preparacion import (
        cargar_dataset,
        construir_dataset,
        generar_diccionario,
        guardar_auditoria,
        guardar_dataset,
    )

    requeridos = (
        cfg.DATASET_PATH,
        cfg.AUDIT_PATH,
        cfg.DICT_PATH,
        cfg.STATION_PATH,
    )
    if not reconstruir and all(p.exists() for p in requeridos):
        _log("Etapa 1/3: dataset disponible; se carga desde datos/.")
        return cargar_dataset()

    _log("Etapa 1/3: construyendo el dataset diario desde el CSV original...")
    df, audit, est = construir_dataset(raw)
    guardar_dataset(df)
    guardar_auditoria(audit, est)
    generar_diccionario(df).to_csv(
        cfg.DICT_PATH, index=False, encoding="utf-8-sig", sep=";"
    )
    _log(f"Dataset guardado: {df.shape[0]:,} filas, {df.shape[1]} columnas.")
    return df


def etapa_modelos(df: pd.DataFrame | None, reentrenar: bool) -> dict:
    """Entrena, valida y persiste métricas, predicciones y comparaciones."""
    from src.evaluacion import (
        baseline_estacion,
        evaluar_holdout,
        evaluar_holdout_todos,
        guardar_resultados,
        holdout_repetido,
        importancia_permutacion,
        resumen_mejor_modelo,
        validacion_cruzada,
    )
    from src.modelos import construir_modelos

    if not reentrenar and not _faltantes():
        _log("Etapa 2/3: resultados disponibles; se reutilizan.")
        return _cargar_resultados()

    if df is None:
        faltan = ", ".join(p.name for p in _faltantes())
        raise FileNotFoundError(
            "Faltan artefactos de resultados: "
            f"{faltan}. Ejecute `python main.py --todo`."
        )

    _log("Etapa 2/3: entrenando los modelos y calculando la validación cruzada...")
    modelos = construir_modelos()
    metricas_df, pred_df = validacion_cruzada(df, modelos=modelos)
    baseline = baseline_estacion(df)
    mejor = str(metricas_df.iloc[0]["modelo"])
    _log(f"Mejor modelo por CV: {mejor} (RMSE={metricas_df.iloc[0]['RMSE']:.3f}).")

    _log("  - holdout fijo y diez particiones repetidas...")
    holdout = evaluar_holdout_todos(df, modelos)
    repetido = holdout_repetido(df, modelos, n_repeticiones=10)

    _log("  - importancia por permutación del mejor modelo...")
    modelo_mejor, _, test = evaluar_holdout(df, modelos[mejor])
    importancia = importancia_permutacion(
        modelo_mejor, test[cfg.FEATURES], test[cfg.TARGET], n_repeats=20
    )
    resumen = resumen_mejor_modelo(metricas_df, baseline)
    resumen["holdout_repetido_mejor"] = repetido.iloc[0].to_dict()
    resumen["mejor_holdout_repetido"] = str(repetido.iloc[0]["modelo"])

    guardar_resultados(
        metricas_df,
        pred_df,
        holdout,
        repetido,
        resumen,
        importancia,
        baseline,
    )

    return {
        "metricas": metricas_df,
        "pred": pred_df,
        "importancia": importancia,
        "holdout": holdout,
        "repetido": repetido,
        "baseline": baseline,
        "resumen": resumen,
        "mejor": mejor,
    }


def etapa_figuras(res: dict) -> list[Path]:
    from src.graficos import generar_figuras

    _log("Etapa 3/3: generando figuras de comparación...")
    rutas = generar_figuras(
        metricas_df=res["metricas"],
        pred_df=res["pred"],
        holdout_df=res["holdout"],
        importancia=res["importancia"],
        baseline=res["baseline"],
        mejor=res["mejor"],
    )
    _log(f"  - {len(rutas)} figuras guardadas en resultados/figuras/.")
    return rutas


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimación de PM2.5 diario")
    parser.add_argument("--todo", action="store_true", help="ejecuta todo el pipeline")
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="ruta del CSV original de OEFA",
    )
    parser.add_argument(
        "--reconstruir",
        action="store_true",
        help="vuelve a leer el CSV original y reconstruye el dataset",
    )
    parser.add_argument(
        "--reentrenar",
        action="store_true",
        help="recalcula modelos, métricas y comparaciones",
    )
    parser.add_argument("--solo-datos", action="store_true")
    parser.add_argument("--solo-modelos", action="store_true")
    parser.add_argument("--solo-figuras", action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        args.todo = True

    if args.solo_figuras:
        etapa_figuras(etapa_modelos(None, False))
        return

    df = etapa_datos(args.reconstruir, args.raw)
    if args.solo_datos:
        return
    res = etapa_modelos(df, args.reentrenar)
    if args.solo_modelos:
        return
    etapa_figuras(res)


if __name__ == "__main__":
    main()
