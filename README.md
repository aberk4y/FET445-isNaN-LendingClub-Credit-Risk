# FET445 Veri Madenciliği Final Projesi — Ekip `isNaN`

**Araştırma sorusu:** Başvuru anındaki finansal profil ve kredi koşullarına göre hangi bireysel kredi başvuru sahiplerinin borcunu ödeyememe (temerrüt) riski yüksektir?

**Rota:** İkili sınıflandırma · **Hedef:** `loan_status` (`Fully Paid` = 0, `Charged Off` = 1) · **Birincil metrik:** PR-AUC (Average Precision)

## Ekip
| Üye | Öğrenci No | Öznitelik seçim yolu | Modeller |
|---|---|---|---|
| Berkay Aras | 23040301055 | Path A — gömülü (L1 / `SelectFromModel`) | Dummy, Lojistik Regresyon, Gaussian Naive Bayes, Random Forest, LightGBM |
| Emrullah Yıldız | 23040301101 | Path B — filtre (`SelectKBest`) | Dummy, Karar Ağacı, Lasso Lojistik Regresyon, HistGradientBoosting, XGBoost |

Topluluk modellerinin hepsi önce varsayılan parametrelerle, ardından eğitim verisi üzerinde `RandomizedSearchCV` ile ayarlanarak eğitilir.

## Veri seti
N. George, "All Lending Club loan data," Kaggle, 2019. Lisans: CC0 Public Domain.
https://www.kaggle.com/datasets/wordsforthewise/lending-club

1. Kaggle'dan veri setini indirin.
2. Arşivin içindeki `accepted_2007_to_2018Q4.csv.gz` dosyasını **açmadan** `data/raw/` klasörüne koyun.
3. `data/processed/` içeriği 1 numaralı notebook tarafından üretilir.

## Kurulum (Windows, CMD)
Python 3.10.x gereklidir.
```cmd
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name fet445 --display-name "Python (FET445)"
```
Notebook'lar `Python (FET445)` çekirdeğiyle çalıştırılır.

## Çalıştırma sırası
| Sıra | Notebook | Sorumlu | İçerik |
|---|---|---|---|
| 1 | `BerkayAras_23040301055_isNaN_FET445_1.ipynb` | Berkay | Veri yükleme, temizleme, sızıntı eleme, %80/%20 katmanlı bölme |
| 2 | `EmrullahYildiz_23040301101_isNaN_FET445_2.ipynb` | Emrullah | Yalnızca eğitim kümesinde EDA |
| 3 | `BerkayAras_23040301055_isNaN_FET445_3.ipynb` | Berkay | Path A: öznitelik seçimi, modeller, hiperparametre ayarı |
| 4 | `EmrullahYildiz_23040301101_isNaN_FET445_4.ipynb` | Emrullah | Path B: öznitelik seçimi, modeller, hiperparametre ayarı |
| 5 | `BerkayAras_23040301055_isNaN_FET445_5.ipynb` | Berkay (+ Emrullah bölümü) | Ortak tablo, kilitli test, SHAP, hata analizi |

Her notebook teslimden önce `Restart Kernel & Run All` ile baştan sona çalıştırılır. Test kümesi (`test.parquet`) yalnızca 5 numaralı notebook'ta açılır.

## Klasör yapısı
```text
├── data/raw/              # ham veri (git dışı)
├── data/processed/        # train/test parquet (git dışı)
├── docs/proposal/         # proje önerisi
├── docs/data_dictionary.md
├── notebooks/             # numaralı notebook'lar
├── src/                   # config.py, preprocess.py, evaluate.py
└── results/
    ├── metrics/           # CV ve test tabloları (CSV)
    ├── figures/           # rapor grafikleri (300 DPI PNG)
    ├── best_params/       # ayarlanmış hiperparametreler (JSON)
    └── oof_predictions/   # OOF tahminleri (git dışı)
```

## Yeniden üretilebilirlik
- Tüm rastgelelik `RANDOM_STATE = 42` ile sabittir (`src/config.py`).
- Tüm modeller aynı 5 katlı `StratifiedKFold(shuffle=True, random_state=42)` katlarında değerlendirilir.
- Eksik değer atama, ölçekleme, kodlama ve öznitelik seçimi `Pipeline` içinde, yalnızca eğitim katlarında öğrenilir.

## Git iş akışı
Her üye kendi dalında (`berkay`, `emrullah`) çalışır; tamamlanan adımlar `main`'e birleştirilir. Eski deneme sürümü `arsiv-v1-main` ve `arsiv-v1-emrullah` etiketlerinde saklanır.
