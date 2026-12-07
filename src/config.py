from pathlib import Path

# Sabit rastgelelik tohumu ve bölme parametreleri
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# Proje dizin yolları
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"

# Hedef değişken
TARGET_COL = "loan_status"

# 16 Sayısal öznitelik (2 sağa aşırı çarpık + 14 düzenli sayısal)
SKEWED_NUM_COLS = [
    "annual_inc",
    "revol_bal",
]

REGULAR_NUM_COLS = [
    "loan_amnt",
    "installment",
    "int_rate",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "fico_range_low",
    "fico_range_high",
]

NUM_COLS = SKEWED_NUM_COLS + REGULAR_NUM_COLS  # 16 sütun

# 7 Kategorik öznitelik (2 sıralı + 5 nominal)
ORDINAL_COLS = [
    "sub_grade",
    "emp_length",
]

NOMINAL_COLS = [
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "zip_code",
]

CAT_COLS = ORDINAL_COLS + NOMINAL_COLS  # 7 sütun

# 3 İkili öznitelik
BINARY_COLS = [
    "term",
    "initial_list_status",
    "application_type",
]

# 1 Tarih özniteliği
RAW_DATE_COL = "earliest_cr_line"
PROCESSED_DATE_COL = "earliest_cr_year"

# Ham CSV'den okunacak tam 28 sütun
RAW_SELECTED_COLS = (
    NUM_COLS + CAT_COLS + BINARY_COLS + [RAW_DATE_COL, TARGET_COL]
)

# Sıralı kategoriler için kesin sıralama listeleri
SUB_GRADE_ORDER = [
    f"{grade}{num}"
    for grade in ["A", "B", "C", "D", "E", "F", "G"]
    for num in range(1, 6)
]

EMP_LENGTH_ORDER = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years",
]