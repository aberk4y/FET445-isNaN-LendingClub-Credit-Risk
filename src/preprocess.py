"""
FET445 isNaN — Ortak veri hazırlama fonksiyonları (sorumlu: Berkay Aras).

Bu dosyadaki tüm dönüşümler SATIR BAZLIDIR: her satır yalnızca kendi değerlerine
bakılarak dönüştürülür, veri setinden hiçbir istatistik (ortalama, medyan, frekans)
öğrenilmez. Bu yüzden eğitim/test bölmesinden ÖNCE uygulanmaları sızıntı yaratmaz.

Veriden öğrenilen adımlar (eksik değer atama, ölçekleme, kodlama, öznitelik seçimi)
bilinçli olarak burada YOKTUR; onlar model notebook'larında Pipeline içinde,
yalnızca eğitim katlarında öğrenilir.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from src import config as C


# ---------------------------------------------------------------------------
# 1. Ham veriyi okuma
# ---------------------------------------------------------------------------
def load_raw_filtered(path=C.RAW_DATA_PATH, chunksize=200_000):
    """Ham CSV'yi parça parça okur, yalnızca 28 sütunu ve sonucu kesinleşmiş
    (Fully Paid / Charged Off) kredileri tutar.

    Dönüş: (filtrelenmiş DataFrame, tüm loan_status değerlerinin sayımları, ham satır sayısı)
    """
    parts, status_counts, n_raw = [], pd.Series(dtype="int64"), 0
    reader = pd.read_csv(path, usecols=C.RAW_SELECTED_COLS, dtype=str, chunksize=chunksize)
    for chunk in reader:
        n_raw += len(chunk)
        status_counts = status_counts.add(
            chunk[C.TARGET_RAW_COL].value_counts(dropna=False), fill_value=0)
        parts.append(chunk[chunk[C.TARGET_RAW_COL].isin(C.TARGET_MAP)])
    df = pd.concat(parts, ignore_index=True)[C.RAW_SELECTED_COLS]
    return df, status_counts.astype("int64").sort_values(ascending=False), n_raw


# ---------------------------------------------------------------------------
# 2. Tip dönüşümleri
# ---------------------------------------------------------------------------
def parse_types(df):
    """Metin olarak okunan sütunları doğru tiplere çevirir."""
    out = pd.DataFrame(index=df.index)

    # Hedef: Charged Off = 1 (pozitif sınıf)
    out[C.TARGET_COL] = df[C.TARGET_RAW_COL].map(C.TARGET_MAP).astype("int8")

    # Sayısal sütunlar
    for col in C.RAW_NUMERIC_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    # Sıralı kategorikler -> sırası korunan tamsayı
    out["sub_grade_num"] = df["sub_grade"].map(
        {g: i + 1 for i, g in enumerate(C.SUB_GRADE_ORDER)}).astype("int8")  # A1=1 ... G5=35
    out["emp_length_num"] = df["emp_length"].map(C.EMP_LENGTH_MAP)    # eksik -> NaN kalır

    # İkili sütunlar -> 0/1
    out["term_60"] = (df["term"].str.strip() == "60 months").astype("int8")
    out["initial_list_w"] = (df["initial_list_status"] == "w").astype("int8")
    out["is_joint"] = (df["application_type"] == "Joint App").astype("int8")

    # Nominal kategorikler olduğu gibi (kodlama Pipeline içinde yapılacak)
    for col in C.NOMINAL_FEATURES:
        out[col] = df[col]

    # Tarihler
    out["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    out["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
    return out


# ---------------------------------------------------------------------------
# 3. Geçersiz (yer tutucu) değerler
# ---------------------------------------------------------------------------
def fix_invalid_values(df):
    """LendingClub'ın yer tutucu / imkânsız değerlerini NaN yapar.

    Kurallar veriden öğrenilmez, sütun tanımlarından gelir:
      * dti < 0 veya dti >= 999 : borç/gelir oranı negatif olamaz, 999 "hesaplanamadı" kodu
      * annual_inc <= 0         : sıfır gelirle oran hesaplanamaz (sıfıra bölme koruması)
    NaN yapılan değerler daha sonra Pipeline içinde eğitim katının medyanıyla doldurulur.
    Dönüş: (düzeltilmiş DataFrame, her kuralın kaç satırı etkilediği)
    """
    df = df.copy()
    rules = {
        "dti < 0 veya dti >= 999": (df["dti"] < 0) | (df["dti"] >= 999),
        "annual_inc <= 0": df["annual_inc"] <= 0,
    }
    df.loc[rules["dti < 0 veya dti >= 999"], "dti"] = np.nan
    df.loc[rules["annual_inc <= 0"], "annual_inc"] = np.nan
    report = pd.Series({k: int(v.sum()) for k, v in rules.items()}, name="etkilenen_satir")
    return df, report


# ---------------------------------------------------------------------------
# 4. Satır bazlı öznitelik türetme
# ---------------------------------------------------------------------------
def engineer_features(df):
    """Başvuru anında bilinen bilgilerden yeni öznitelikler türetir."""
    df = df.copy()

    # FICO alt ve üst sınırı her zaman 4 puan farklı -> tek sütun yeterli
    df["fico_mean"] = (df["fico_range_low"] + df["fico_range_high"]) / 2

    # Kredi geçmişi uzunluğu: başvuru tarihindeki yaş (ham takvim yılı zamanı ezberletirdi)
    df["credit_history_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25

    # Oranlar (ablasyon grubu). annual_inc NaN ise oran da NaN olur -> inf oluşmaz.
    monthly_inc = df["annual_inc"] / 12
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
    df["installment_to_income"] = df["installment"] / monthly_inc
    df["revol_bal_to_income"] = df["revol_bal"] / df["annual_inc"]

    return df.drop(columns=["fico_range_low", "fico_range_high", "earliest_cr_line"])


# ---------------------------------------------------------------------------
# 5. Bellek optimizasyonu
# ---------------------------------------------------------------------------
def optimize_memory(df):
    """float64 -> float32, nominal metin -> category. Değerler değişmez."""
    df = df.copy()
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    for col in C.NOMINAL_FEATURES:
        df[col] = df[col].astype("category")
    return df[C.ALL_FEATURES + C.META_COLS + [C.TARGET_COL]]


# ===========================================================================
# BÖLÜM B — Pipeline içinde (her CV katında) öğrenilen dönüşümler
# ===========================================================================
# EDA (Notebook 2) kararlarına göre sütun grupları
LOG_COLS = ["annual_inc", "revol_bal"]                                   # kırp + log1p
COUNT_COLS = ["delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec",
              "total_acc", "mort_acc", "pub_rec_bankruptcies"]           # sayım: dönüşüm yok
MISSING_INDICATOR_COLS = ["emp_length_num", "mort_acc"]                  # eksikliği bilgi taşıyanlar
RARE_CATEGORY_MIN_COUNT = 1000                                           # bundan seyrek kategoriler "nadir"de birleşir


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Her sütunu, EĞİTİM verisinde öğrendiği alt/üst yüzdelik dilimlere kırpar.

    Sınırlar fit() sırasında yalnızca o anki eğitim katından öğrenilir;
    doğrulama/test verisine aynı sınırlar uygulanır (sızıntı yok).
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower, axis=0)
        self.upper_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _feature_groups(features):
    """Verilen öznitelik listesini dönüşüm gruplarına ayırır."""
    numeric_all = [c for c in features if c in C.NUMERIC_FEATURES + C.ENGINEERED_FEATURES]
    return {
        "log": [c for c in numeric_all if c in LOG_COLS],
        "count": [c for c in numeric_all if c in COUNT_COLS],
        "cont": [c for c in numeric_all if c not in LOG_COLS + COUNT_COLS],
        "ord": [c for c in features if c in C.ORDINAL_FEATURES],
        "bin": [c for c in features if c in C.BINARY_FEATURES],
        "nom": [c for c in features if c in C.NOMINAL_FEATURES],
        "miss": [c for c in features if c in MISSING_INDICATOR_COLS],
    }


def _to_float32(X):
    return np.asarray(X, dtype=np.float32)


def build_preprocessor(kind="linear", features=None):
    """Ortak ön işleme adımını kurar (her CV katında yeniden fit edilir).

    kind="linear": doğrusal / olasılık tabanlı modeller için
        medyan doldurma -> %1–%99 kırpma -> (log1p) -> RobustScaler, nominallere one-hot.
    kind="tree": ağaç tabanlı modeller için
        yalnızca medyan doldurma ve one-hot; kırpma/log/ölçekleme yok (ağaçlar sıralamaya bakar).
    Her iki türde de emp_length_num ve mort_acc için "eksik mi?" göstergesi eklenir.
    features: kullanılacak öznitelikler (varsayılan: C.ALL_FEATURES; ablasyon için C.BASE_FEATURES).
    """
    g = _feature_groups(features if features is not None else C.ALL_FEATURES)
    if kind == "linear":
        log_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clip", QuantileClipper()),
                             ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", RobustScaler())])
        cont_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clip", QuantileClipper()),
                              ("scale", RobustScaler())])
        count_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", RobustScaler())])
        ord_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", RobustScaler())])
    elif kind == "tree":
        log_pipe = cont_pipe = count_pipe = ord_pipe = SimpleImputer(strategy="median")
    else:
        raise ValueError("kind 'linear' veya 'tree' olmalı")

    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_CATEGORY_MIN_COUNT,
                           sparse_output=False, dtype=np.float32)
    blocks = [
        ("log", log_pipe, g["log"]),
        ("cont", cont_pipe, g["cont"]),
        ("count", count_pipe, g["count"]),
        ("ord", ord_pipe, g["ord"]),
        ("bin", "passthrough", g["bin"]),
        ("nom", onehot, g["nom"]),
        ("miss", MissingIndicator(features="all"), g["miss"]),
    ]
    blocks = [b for b in blocks if b[2]]          # boş grupları atla (ör. ablasyonda)
    columns = ColumnTransformer(blocks, verbose_feature_names_out=True, sparse_threshold=0)
    # Çıktıyı float32'ye çevir: 1 milyon satırda bellek kullanımını yarıya indirir
    return Pipeline([("columns", columns),
                     ("float32", FunctionTransformer(_to_float32, feature_names_out="one-to-one"))])