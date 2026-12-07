# FET445 Veri Madenciliği Projesi — Ekip `isNaN`
**Proje:** Bireysel Kredi Başvurularında Temerrüt (Default) Riski Tahmini

## Ekip Üyeleri
- **Berkay Aras** (23040301055) — `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, `LGBMClassifier`
- **Emrullah Yıldız** (23040301101) — `DecisionTreeClassifier`, `HistGradientBoostingClassifier`, `XGBClassifier`

## Kurulum ve Çalıştırma
1. Sanal ortamı kurun: `python -m venv .venv` ve paketleri yükleyin: `pip install -r requirements.txt`
2. Kaggle'dan [All Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) veri setindeki `accepted_2007_to_2018Q4.csv.gz` dosyasını `data/raw/` klasörüne indirin.
3. `notebooks/01_data_prep_and_split.ipynb` dosyasını çalıştırarak ortak `train.parquet` ve `test.parquet` dosyalarını üretin.