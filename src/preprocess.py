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