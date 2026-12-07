import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

import src.config as cfg

RANDOM_STATE = getattr(cfg, "RANDOM_STATE", 42)
ORDINAL_COLS = getattr(cfg, "ORDINAL_COLS", ["sub_grade", "emp_length"])
NOMINAL_COLS = getattr(
    cfg,
    "NOMINAL_COLS",
    ["home_ownership", "verification_status", "purpose", "addr_state", "zip_code"],
)
EMP_LENGTH_ORDER = getattr(
    cfg,
    "EMP_LENGTH_ORDER",
    [
        "< 1 year", "1 year", "2 years", "3 years", "4 years",
        "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years",
    ],
)


def prepare_X_y(df: pd.DataFrame):
    """Parquet dosyasından X ve y ayırır; pandas string NA değerlerini np.nan yapar."""
    y = df[cfg.TARGET_COL].values if cfg.TARGET_COL in df.columns else None
    feature_cols = [c for c in df.columns if c != cfg.TARGET_COL]
    X = df[feature_cols].copy()

    for col in cfg.CAT_COLS:
        if col in X.columns:
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X, y


def _clip_and_log1p(X):
    """Negatif sentinel değerleri (ör. dti=-1) 0'a çekip log1p uygular."""
    X_arr = np.asarray(X, dtype=np.float64)
    return np.log1p(np.clip(X_arr, a_min=0.0, a_max=None))


def _get_scaler(scaler_name: str):
    scalers = {
        "robust": RobustScaler(),
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    if scaler_name not in scalers:
        raise ValueError(f"Geçersiz scaler: {scaler_name}. Seçenekler: {list(scalers.keys())}")
    return scalers[scaler_name]


def build_preprocessor(path: str = "A", scaler_name: str = "robust") -> ColumnTransformer:
    """
    Sızıntısız ön işleme hattı kurar (istatistikler yalnızca eğitim katmanlarında öğrenilir).
    - Path A (Berkay): Tüm 27 öznitelik + çarpık sütunlara log1p + Robust/Standard Scaler.
    - Path B (Emrullah): Eş doğrusallıklı fico_range_high ve installment çıkarılmış sade set.
    """
    if path == "A":
        skewed_cols = cfg.SKEWED_NUM_COLS + ["dti"]
        drop_cols = []
    elif path == "B":
        skewed_cols = cfg.SKEWED_NUM_COLS + ["dti"]
        drop_cols = ["fico_range_high", "installment"]
    else:
        raise ValueError("path yalnızca 'A' veya 'B' olabilir.")

    regular_cols = [
        c for c in (cfg.NUM_COLS + [cfg.PROCESSED_DATE_COL])
        if c not in skewed_cols and c not in drop_cols
    ]

    skewed_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(_clip_and_log1p, feature_names_out="one-to-one")),
        ("scaler", _get_scaler(scaler_name)),
    ])

    regular_num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", _get_scaler(scaler_name)),
    ])

    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    ordinal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[cfg.SUB_GRADE_ORDER, EMP_LENGTH_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("scaler", _get_scaler(scaler_name)),
    ])

    nominal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=0.005,
            sparse_output=False,
        )),
    ])

    transformers = [
        ("skewed_num", skewed_pipe, skewed_cols),
        ("reg_num", regular_num_pipe, regular_cols),
        ("binary", binary_pipe, cfg.BINARY_COLS),
        ("ordinal", ordinal_pipe, ORDINAL_COLS),
        ("nominal", nominal_pipe, NOMINAL_COLS),
    ]

    return ColumnTransformer(transformers=transformers, remainder="drop", n_jobs=-1)


def build_model_pipeline(
    estimator,
    path: str = "A",
    scaler_name: str = "robust",
    feature_selection: str | None = None,
    k_best: int = 50,
) -> Pipeline:
    """Ön işleme + isteğe bağlı özellik seçimi + modeli tek bir Pipeline içinde birleştirir."""
    steps = [("preprocess", build_preprocessor(path=path, scaler_name=scaler_name))]

    if feature_selection == "l1":
        l1_selector = SelectFromModel(
            LogisticRegression(penalty="l1", C=0.1, solver="liblinear", random_state=RANDOM_STATE)
        )
        steps.append(("select", l1_selector))
    elif feature_selection == "kbest":
        steps.append(("select", SelectKBest(score_func=f_classif, k=k_best)))

    steps.append(("model", estimator))
    return Pipeline(steps)