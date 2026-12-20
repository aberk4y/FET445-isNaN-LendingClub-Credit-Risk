"""
FET445 isNaN — Ortak proje ayarları.

Bu dosya tüm notebook'ların tek "doğruluk kaynağıdır": tohum değeri, dosya yolları,
okunacak ham sütunlar ve modele girecek öznitelik grupları burada tanımlanır.
Bir sütun listesi değişecekse yalnızca burada değiştirilir.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Yeniden üretilebilirlik
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # tüm bölme, CV ve model tohumları
TEST_SIZE = 0.20           # %80 eğitim / %20 kilitli test
N_SPLITS = 5               # ortak 5 katlı StratifiedKFold
FIG_DPI = 300              # rapor grafikleri

# ---------------------------------------------------------------------------
# 2. Dosya yolları (proje köküne göre göreli)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"

RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
PARAMS_DIR = RESULTS_DIR / "best_params"
OOF_DIR = RESULTS_DIR / "oof_predictions"

# ---------------------------------------------------------------------------
# 3. Hedef değişken
# ---------------------------------------------------------------------------
TARGET_RAW_COL = "loan_status"
TARGET_COL = "target"                       # 1 = Charged Off (temerrüt), 0 = Fully Paid
TARGET_MAP = {"Fully Paid": 0, "Charged Off": 1}

# ---------------------------------------------------------------------------
# 4. Ham CSV'den okunacak 28 sütun
# ---------------------------------------------------------------------------
RAW_NUMERIC_COLS = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "fico_range_low", "fico_range_high",
]                                                        # 16 sayısal
RAW_CATEGORICAL_COLS = [
    "sub_grade", "emp_length",                           # sıralı
    "home_ownership", "verification_status", "purpose", "addr_state",  # nominal
]                                                        # 6 kategorik
RAW_BINARY_COLS = ["term", "initial_list_status", "application_type"]  # 3 ikili
RAW_DATE_COLS = ["earliest_cr_line", "issue_d"]          # 2 tarih
RAW_SELECTED_COLS = (
    RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS + RAW_BINARY_COLS
    + RAW_DATE_COLS + [TARGET_RAW_COL]
)                                                        # toplam 28

# Bilinçli olarak okunmayan sütunlar (gerekçeleri 1 numaralı notebook'ta)
EXCLUDED_BY_DESIGN = {
    "grade": "sub_grade'in ilk harfi; bilgi tamamen tekrar ediyor",
    "zip_code": "~900 kategori + demografik vekil (proxy) riski; bölge bilgisi addr_state'te var",
    "id / member_id / url": "kimlik sütunu, öngörü gücü yok",
    "emp_title / title / desc": "serbest metin, yüksek kardinalite",
}

# ---------------------------------------------------------------------------
# 5. Temizlik sonrası modele girecek öznitelik grupları
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "fico_mean",               # fico_range_low/high ortalaması
    "credit_history_years",    # issue_d - earliest_cr_line (yıl)
]
ORDINAL_FEATURES = ["sub_grade_num", "emp_length_num"]   # sırası korunarak sayıya çevrildi
BINARY_FEATURES = ["term_60", "initial_list_w", "is_joint"]
NOMINAL_FEATURES = ["home_ownership", "verification_status", "purpose", "addr_state"]

BASE_FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES  # 25

# Ablasyon grubu: türetilmiş oranlar (modeller bunlarla ve bunlarsız karşılaştırılır)
ENGINEERED_FEATURES = ["loan_to_income", "installment_to_income", "revol_bal_to_income"]

ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES        # 28

# Modele girmeyen ama dosyada tutulan yardımcı sütunlar
META_COLS = ["issue_d"]        # yalnızca zaman analizi için; öznitelik DEĞİL

# ---------------------------------------------------------------------------
# 6. Sıralı kategoriler için sabit sıralamalar
# ---------------------------------------------------------------------------
SUB_GRADE_ORDER = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]   # A1 (en iyi) ... G5
EMP_LENGTH_MAP = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}


# ---------------------------------------------------------------------------
# 7. Model notebook'ları (Adım 5)
# ---------------------------------------------------------------------------
TUNE_SAMPLE_FRAC = 0.25    # hiperparametre araması için eğitimden alınan katmanlı alt örneklem
N_ITER_SEARCH = 25         # RandomizedSearchCV deneme sayısı (topluluk modelleri)
CACHE_DIR = PROCESSED_DIR / "pipeline_cache"   # Pipeline ön işleme önbelleği (git dışı)