"""Constructores de los seis modelos de regresión del proyecto.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from . import config as cfg


def crear_pipeline(modelo, numericas, categoricas, escalar: bool) -> Pipeline:
    """Envuelve un regresor con el preprocesamiento común del proyecto."""
    pasos_num = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num.append(("escalar", StandardScaler()))
    transformadores = [
        ("num", Pipeline(pasos_num), list(numericas)),
    ]
    if categoricas:
        transformadores.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(categoricas),
            )
        )
    preprocesamiento = ColumnTransformer(transformadores, remainder="drop")
    return Pipeline([("preprocesamiento", preprocesamiento), ("modelo", modelo)])


# Regresión Lineal (Linear Regression): referencia interpretable y línea base.
def crear_regresion_lineal() -> Pipeline:
    return crear_pipeline(
        LinearRegression(),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=False,
    )


# KNNR (K-Nearest Neighbors Regressor): predicción local por vecinos cercanos.
def crear_knnr() -> Pipeline:
    params = cfg.HYPERPARAMS["KNNR"]
    return crear_pipeline(
        KNeighborsRegressor(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            p=params["p"],
        ),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=True,
    )


# DTR (Decision Tree Regressor): particiones recursivas y medias por hoja.
def crear_dtr() -> Pipeline:
    params = cfg.HYPERPARAMS["DTR"]
    return crear_pipeline(
        DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            min_samples_split=params["min_samples_split"],
            random_state=cfg.RANDOM_STATE,
        ),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=False,
    )


# RFR (Random Forest Regressor): ensamble de árboles por bagging.
def crear_rfr() -> Pipeline:
    params = cfg.HYPERPARAMS["RFR"]
    return crear_pipeline(
        RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            random_state=cfg.RANDOM_STATE,
            n_jobs=cfg.N_JOBS,
        ),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=False,
    )


# SVMR (Support Vector Machine Regressor): margen épsilon con kernel RBF.
def crear_svmr() -> Pipeline:
    params = cfg.HYPERPARAMS["SVMR"]
    return crear_pipeline(
        SVR(
            kernel=params["kernel"],
            C=params["C"],
            epsilon=params["epsilon"],
            gamma=params["gamma"],
        ),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=True,
    )


# ANNR (Artificial Neural Network Regressor): perceptrón multicapa.
def crear_annr() -> Pipeline:
    params = cfg.HYPERPARAMS["ANNR"]
    return crear_pipeline(
        MLPRegressor(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            alpha=params["alpha"],
            learning_rate_init=params["learning_rate_init"],
            max_iter=params["max_iter"],
            early_stopping=params["early_stopping"],
            n_iter_no_change=params["n_iter_no_change"],
            validation_fraction=params["validation_fraction"],
            random_state=cfg.RANDOM_STATE,
        ),
        cfg.FEATURES_NUM,
        cfg.FEATURES_CAT,
        escalar=True,
    )


def construir_modelos() -> dict[str, Pipeline]:
    """Devuelve los seis pipelines en el orden de evaluación."""
    return {
        "Regresión Lineal": crear_regresion_lineal(),
        "KNNR": crear_knnr(),
        "DTR": crear_dtr(),
        "RFR": crear_rfr(),
        "SVMR": crear_svmr(),
        "ANNR": crear_annr(),
    }
