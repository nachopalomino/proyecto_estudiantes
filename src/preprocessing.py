# src/preprocessing.py
# utilidades comunes de carga y preprocesamiento

import os
import pandas as pd
from typing import List, Tuple

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# columnas previstas en el dataset
FEATURES_NUM: List[str] = [
    "horas_estudio_semanal",
    "nota_anterior",
    "tasa_asistencia",
    "horas_sueno",
    "edad",
]

FEATURES_CAT: List[str] = [
    "nivel_dificultad",
    "tiene_tutor",
    "horario_estudio_preferido",
    "estilo_aprendizaje",
]

TARGET_REG = "nota_final"
TARGET_CLF = "aprobado"


def load_data(path: str = "data/dataset_estudiantes.csv") -> pd.DataFrame:
    """
    carga el csv, normaliza categóricas y crea 'aprobado' si no existe.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el CSV en {path}")

    df = pd.read_csv(path)

    # crear variable binaria si no existe
    if TARGET_CLF not in df.columns and TARGET_REG in df.columns:
        df[TARGET_CLF] = (df[TARGET_REG] >= 60).astype(int)

    # normalizar strings (trim + lower)
    for c in FEATURES_CAT:
        if c in df.columns and df[c].dtype == "object":
            df[c] = df[c].astype(str).str.strip().str.lower()

    return df


def build_preprocessor(
    features_num: List[str] = None,
    features_cat: List[str] = None,
) -> ColumnTransformer:
    """
    ColumnTransformer con:
      - numéricas: imputación mediana + estandarización
      - categóricas: imputación moda + one-hot (ignore desconocidos)
    """
    feats_num = features_num if features_num is not None else FEATURES_NUM
    feats_cat = features_cat if features_cat is not None else FEATURES_CAT

    num_pipe = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, feats_num),
            ("cat", cat_pipe, feats_cat),
        ]
    )
    return pre


def feature_names_after_fit(pre: ColumnTransformer) -> List[str]:
    """
    devuelve los nombres de columnas tras el ajuste del preprocesador.
    útil para mapear coeficientes de modelos lineales.
    requiere que 'pre' esté ya fitted.
    """
    names = []

    # numéricas (se conservan tal cual)
    try:
        num_features = pre.transformers_[0][2]  # índice 0 -> "num"
        names.extend(list(num_features))
    except Exception:
        pass

    # categóricas (expanden por one-hot)
    try:
        cat_transformer = pre.named_transformers_["cat"]
        ohe = cat_transformer.named_steps["ohe"]
        cat_features = ohe.get_feature_names_out(
            pre.transformers_[1][2]  # índice 1 -> "cat"
        )
        names.extend(cat_features.tolist())
    except Exception:
        pass

    return names


def split_features_targets(
    df: pd.DataFrame,
    use_cols: Tuple[List[str], List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    separa X, y_reg (nota_final) y y_clf (aprobado).
    """
    feats_num, feats_cat = use_cols if use_cols else (FEATURES_NUM, FEATURES_CAT)
    x_cols = [c for c in feats_num + feats_cat if c in df.columns]
    X = df[x_cols].copy()
    y_reg = df[TARGET_REG] if TARGET_REG in df.columns else None
    y_clf = df[TARGET_CLF] if TARGET_CLF in df.columns else None
    return X, y_reg, y_clf
