"""Figuras de comparación y diagnóstico del pipeline de estimación."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.edgecolor": "#666666",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _guardar(fig, nombre: str) -> Path:
    ruta = cfg.FIG_DIR / nombre
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def _etiqueta_modelo(nombre: str) -> str:
    return cfg.MODELOS_CORTOS.get(nombre, nombre)


def _color_modelo(nombre: str) -> str:
    return cfg.MODEL_COLORS.get(nombre, cfg.COLORS["gray"])


def figura_comparacion_cv(metricas_df: pd.DataFrame, baseline: dict) -> Path:
    """Barras de RMSE y R² con la desviación entre pliegues."""
    d = metricas_df.sort_values("RMSE").reset_index(drop=True)
    nombres = [_etiqueta_modelo(m) for m in d["modelo"]]
    colores = [_color_modelo(m) for m in d["modelo"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for ax, col, std, titulo, fmt in [
        (axes[0], "RMSE", "RMSE_std", "RMSE (menor es mejor)", "{:.2f}"),
        (axes[1], "R2", "R2_std", "R² (mayor es mejor)", "{:.3f}"),
    ]:
        ax.barh(
            nombres,
            d[col],
            color=colores,
            xerr=d[std],
            error_kw=dict(ecolor="#444444", capsize=3, linewidth=0.8),
            height=0.62,
        )
        for i, v in enumerate(d[col]):
            ax.text(
                v + d[std].iloc[i] + 0.02 * max(float(d[col].max()), 1.0),
                i,
                fmt.format(v),
                va="center",
                fontsize=8.2,
            )
        ax.invert_yaxis()
        ax.set_title(titulo, loc="left", color=cfg.COLORS["navy"], fontweight="bold")
        if col == "RMSE":
            ax.axvline(
                baseline["RMSE"],
                color=cfg.COLORS["red"],
                linewidth=1.0,
                linestyle="--",
                label=f"Línea base = {baseline['RMSE']:.2f}",
            )
            ax.legend(loc="lower right", fontsize=8.2)
            ax.set_xlim(
                0,
                max(float((d[col] + d[std]).max()), baseline["RMSE"]) * 1.10,
            )
        else:
            ax.axvline(
                baseline["R2"],
                color=cfg.COLORS["red"],
                linewidth=1.0,
                linestyle="--",
                label=f"Línea base = {baseline['R2']:.3f}",
            )
            ax.legend(loc="lower right", fontsize=8.2)
            ax.set_xlim(0.0, 1.0)
    fig.suptitle(
        "Comparación de modelos con validación cruzada 5-fold",
        x=0.01,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=cfg.COLORS["navy"],
    )
    fig.text(
        0.01,
        -0.02,
        "Barras de error: desviación estándar entre pliegues; predicciones out-of-fold.",
        fontsize=8,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return _guardar(fig, "comparacion_cv.png")


def figura_comparacion_holdout(
    metricas_df: pd.DataFrame, holdout_df: pd.DataFrame
) -> Path:
    """Compara el rendimiento de CV con el holdout fijo 80/20."""
    cv = metricas_df.set_index("modelo")
    ho = holdout_df.set_index("modelo")
    orden = [m for m in metricas_df["modelo"] if m in ho.index]
    nombres = [_etiqueta_modelo(m) for m in orden]
    x = np.arange(len(orden))
    ancho = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
    for ax, col_cv, col_ho, titulo, fmt in [
        (axes[0], "RMSE", "RMSE_test", "RMSE (menor es mejor)", "{:.2f}"),
        (axes[1], "R2", "R2_test", "R² (mayor es mejor)", "{:.3f}"),
    ]:
        v_cv = cv.loc[orden, col_cv].to_numpy(float)
        v_ho = ho.loc[orden, col_ho].to_numpy(float)
        ax.bar(
            x - ancho / 2,
            v_cv,
            width=ancho,
            color=cfg.COLORS["navy"],
            label="CV 5-fold",
        )
        ax.bar(
            x + ancho / 2,
            v_ho,
            width=ancho,
            color=cfg.COLORS["orange"],
            label="Holdout 80/20",
        )
        for i, (a, b) in enumerate(zip(v_cv, v_ho)):
            ax.text(
                i - ancho / 2,
                a + 0.02 * max(float(v_cv.max()), 1.0),
                fmt.format(a),
                ha="center",
                fontsize=7.8,
            )
            ax.text(
                i + ancho / 2,
                b + 0.02 * max(float(v_ho.max()), 1.0),
                fmt.format(b),
                ha="center",
                fontsize=7.8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(nombres, fontsize=8.6)
        ax.set_title(titulo, loc="left", color=cfg.COLORS["navy"], fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.2)
        if col_cv == "RMSE":
            ax.set_ylim(0, max(float(v_cv.max()), float(v_ho.max())) * 1.18)
        else:
            ax.set_ylim(0, 1.0)
    fig.suptitle(
        "Estabilidad del ranking: CV 5-fold frente a holdout 80/20",
        x=0.01,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=cfg.COLORS["navy"],
    )
    fig.text(
        0.01,
        -0.04,
        "El holdout es una partición reservada; la CV resume los cinco pliegues.",
        fontsize=8,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    return _guardar(fig, "comparacion_holdout.png")


def figura_real_vs_predicho(pred_df: pd.DataFrame, modelo: str) -> Path:
    """Dispersión de valores observados frente a predichos out-of-fold."""
    y, p = pred_df["y"], pred_df[modelo]
    res = y - p
    rmse = float(np.sqrt(np.mean(res**2)))
    r2 = 1 - float(np.sum(res**2) / np.sum((y - y.mean()) ** 2))
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.scatter(y, p, s=15, color=cfg.COLORS["teal"], alpha=0.38, edgecolor="none")
    lim = [0, max(float(y.max()), float(p.max())) * 1.03]
    ax.plot(lim, lim, color=cfg.COLORS["navy"], linewidth=1.3, label="Predicción perfecta")
    b, a = np.polyfit(y, p, 1)
    ax.plot(
        lim,
        a + b * np.array(lim),
        color=cfg.COLORS["orange"],
        linewidth=1.3,
        linestyle="--",
        label="Ajuste lineal",
    )
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("PM2.5 observado (µg/m³)")
    ax.set_ylabel("PM2.5 predicho (µg/m³)")
    ax.set_title(
        f"{modelo}: real vs. predicho (out-of-fold)",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=8.4)
    ax.text(
        0.97,
        0.04,
        f"RMSE = {rmse:.2f}\nR² = {r2:.3f}\nn = {len(y):,}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=4),
    )
    return _guardar(fig, "real_vs_predicho.png")


def figura_residuales(pred_df: pd.DataFrame, modelo: str) -> Path:
    """Histograma de residuales y residual frente a la predicción."""
    y, p = pred_df["y"], pred_df[modelo]
    res = y - p
    sd = float(res.std(ddof=1))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    axes[0].hist(res, bins=48, color=cfg.COLORS["navy"], edgecolor="white", linewidth=0.3)
    axes[0].axvline(0, color=cfg.COLORS["orange"], linewidth=1.3)
    axes[0].axvline(
        res.mean(),
        color=cfg.COLORS["red"],
        linewidth=1.0,
        linestyle="--",
        label=f"Media = {res.mean():.2f}",
    )
    axes[0].set_xlabel("Residual = observado − predicho (µg/m³)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].set_title(
        "Distribución de residuales",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
    )
    axes[0].legend(loc="upper right", fontsize=8.4)
    axes[1].scatter(p, res, s=14, color=cfg.COLORS["teal"], alpha=0.35, edgecolor="none")
    axes[1].axhline(0, color=cfg.COLORS["navy"], linewidth=1.0)
    axes[1].axhline(2 * sd, color=cfg.COLORS["gray"], linewidth=0.9, linestyle="--")
    axes[1].axhline(-2 * sd, color=cfg.COLORS["gray"], linewidth=0.9, linestyle="--")
    axes[1].set_xlabel("PM2.5 predicho (µg/m³)")
    axes[1].set_ylabel("Residual (µg/m³)")
    axes[1].set_title(
        "Residual frente a la predicción",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
    )
    axes[1].text(
        0.98,
        0.02,
        f"DE = {sd:.2f}",
        transform=axes[1].transAxes,
        ha="right",
        fontsize=8.4,
        color="#555555",
    )
    fig.suptitle(
        f"Análisis de residuales: {modelo}",
        x=0.01,
        ha="left",
        fontsize=12.2,
        fontweight="bold",
        color=cfg.COLORS["navy"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _guardar(fig, "residuales.png")


def figura_importancia(importancia: pd.DataFrame, modelo: str) -> Path:
    """Importancia por permutación (pérdida de RMSE al permutar)."""
    d = importancia.head(12).iloc[::-1]
    etiquetas = [cfg.LABELS.get(v, v) for v in d["variable"]]
    colores = [
        cfg.COLORS["orange"] if v == "pm10_ug_m3" else cfg.COLORS["teal"]
        for v in d["variable"]
    ]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.barh(
        etiquetas,
        d["importancia"],
        xerr=d["std"],
        color=colores,
        error_kw=dict(ecolor="#444444", capsize=3, linewidth=0.8),
        height=0.64,
    )
    for i, v in enumerate(d["importancia"]):
        ax.text(
            v + d["std"].iloc[i] + 0.02,
            i,
            f"{v:.2f}",
            va="center",
            fontsize=8.2,
        )
    ax.set_xlabel("Aumento de RMSE al permutar la variable (µg/m³)")
    ax.set_title(
        f"Importancia de variables: {modelo}",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
    )
    ax.text(
        0.0,
        -0.16,
        "Permutación sobre el 20% de prueba; 20 repeticiones; barras = desviación estándar.",
        transform=ax.transAxes,
        fontsize=8,
        color="#666666",
    )
    return _guardar(fig, "importancia_variables.png")


def figura_costo(metricas_df: pd.DataFrame) -> Path:
    """Costo computacional medio por fold: entrenamiento y predicción."""
    d = metricas_df.sort_values("tiempo_entrenamiento_s").reset_index(drop=True)
    nombres = [_etiqueta_modelo(m) for m in d["modelo"]]
    colores = [_color_modelo(m) for m in d["modelo"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    axes[0].barh(nombres, d["tiempo_entrenamiento_s"], color=colores, height=0.62)
    axes[0].set_xlabel("Segundos por fold")
    axes[0].set_title(
        "Tiempo de entrenamiento",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
    )
    for i, v in enumerate(d["tiempo_entrenamiento_s"]):
        axes[0].text(v * 1.04 + 0.01, i, f"{v:.2f} s", va="center", fontsize=8.0)
    axes[0].set_xlim(0, max(d["tiempo_entrenamiento_s"]) * 1.30)
    axes[1].barh(
        nombres, d["tiempo_prediccion_s"] * 1000, color=colores, height=0.62
    )
    axes[1].set_xlabel("Milisegundos por fold")
    axes[1].set_title(
        "Tiempo de predicción",
        loc="left",
        color=cfg.COLORS["navy"],
        fontweight="bold",
    )
    for i, v in enumerate(d["tiempo_prediccion_s"] * 1000):
        axes[1].text(v * 1.04 + 0.01, i, f"{v:.1f} ms", va="center", fontsize=8.0)
    axes[1].set_xlim(0, max(d["tiempo_prediccion_s"] * 1000) * 1.30)
    fig.suptitle(
        "Costo computacional medido en la validación cruzada",
        x=0.01,
        ha="left",
        fontsize=12.2,
        fontweight="bold",
        color=cfg.COLORS["navy"],
    )
    fig.text(
        0.01,
        -0.02,
        "Medidas relativas del equipo de referencia; no son comparaciones absolutas.",
        fontsize=8,
        color="#666666",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return _guardar(fig, "costo_computacional.png")


def generar_figuras(
    metricas_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    importancia: pd.DataFrame,
    baseline: dict,
    mejor: str,
) -> list[Path]:
    """Genera las figuras de comparación y diagnóstico del modelo."""
    return [
        figura_comparacion_cv(metricas_df, baseline),
        figura_comparacion_holdout(metricas_df, holdout_df),
        figura_real_vs_predicho(pred_df, mejor),
        figura_residuales(pred_df, mejor),
        figura_importancia(importancia, mejor),
        figura_costo(metricas_df),
    ]
