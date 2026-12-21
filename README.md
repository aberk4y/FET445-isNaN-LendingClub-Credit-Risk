# FET445 Veri Madenciliği — LendingClub Kredi Temerrüt Riski Tahmini

**Ekip:** isNaN  
**Üyeler:** Berkay Aras (23040301055) · Emrullah Yıldız (23040301101)

## Araştırma sorusu
> Başvuru anındaki finansal profil ve kredi koşullarına göre hangi bireysel kredi başvuru sahiplerinin temerrüt riski yüksektir?

LendingClub'ın 2007–2018 arasında verdiği ve sonucu belli olan **1.345.310 kredi** üzerinde ikili sınıflandırma:
`Charged Off` (temerrüt) = 1, `Fully Paid` = 0. Pozitif oran **%19,96**.

## Temel sonuçlar (kilitli test kümesi, 269.062 kredi)

| Model | Öznitelik | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 | Test Recall |
|---|---|---|---|---|---|---|
| **XGBoost (tuned) — şampiyon** | Tümü (97) | 0,3971 | **0,3967** | **0,7270** | **0,4437** | 0,627 |
| Voting (LightGBM + XGBoost) | Tümü (97) | 0,3948 | 0,3942 | 0,7252 | 0,4421 | 0,622 |
| HistGradientBoosting (tuned) | Path B (30) | 0,3931 | 0,3932 | 0,7247 | 0,4411 | 0,629 |
| LightGBM (tuned) | Tümü (97) | 0,3905 | 0,3899 | 0,7222 | 0,4392 | 0,611 |
| Lojistik regresyon | Tümü (97) | 0,3808 | 0,3811 | 0,7160 | 0,4329 | 0,637 |
| Dummy (most_frequent) | — | 0,1996 | 0,1996 | 0,5000 | 0,0000 | 0,000 |

- Şampiyon model **test görülmeden**, yalnızca 5 katlı CV sonuçlarıyla seçildi. Karar eşiği (0,531) OOF tahminlerinde F1'i en yüksek yapan değerdir.
- 25 modelin hepsinde |CV − test| ≤ 0,007. Sızıntı ya da aşırı öğrenme belirtisi yok.
- Eşleştirilmiş bootstrap (B = 500): şampiyon, diğer bütün modellerden istatistiksel olarak anlamlı biçimde daha iyi. Türetilmiş oranların katkısı ise anlamsız.
- En riskli %10'luk dilimde temerrüt oranı %47,6, en güvenli dilimde %3,4.
- SHAP'a göre en önemli öznitelikler: kredi alt notu, vade, borç/gelir oranı, FICO puanı, konut durumu.

Tüm sonuçlar: `results/metrics/`, tüm grafikler: `results/figures/` (Şekil 1–28).

## Yöntem özeti
- **Sızıntı önleme:** Kredi verildikten sonra oluşan 41 sütun çıkarıldı. Tüm doldurma, kırpma, ölçekleme, kodlama ve öznitelik seçimi adımları `Pipeline` içinde, her CV katının yalnızca eğitim kısmında öğrenilir.
- **Bölme:** %80 eğitim / %20 kilitli test (katmanlı, `random_state=42`). Test kümesi model seçimi bittikten sonra yalnızca bir kez değerlendirildi.
- **Değerlendirme:** Ortak `StratifiedKFold(5)`. Birincil metrik PR-AUC; ek olarak ROC-AUC, F1, recall, precision, Brier ve log-loss.
- **Dengesizlik:** `class_weight="balanced"` / `scale_pos_weight`.
- **Öznitelik seçimi:**
  - Path A (Berkay): L1 lojistik regresyon ile `SelectFromModel`.
  - Path B (Emrullah): `SelectKBest(f_classif)`.
  - Seçim miktarı 1-SE kuralıyla belirlendi.
- **Modeller:** Kukla, Lojistik Regresyon, Lasso-LR, Gaussian NB, Karar Ağacı, Random Forest, LightGBM, HistGradientBoosting, XGBoost, soft Voting. Topluluk modellerinde `RandomizedSearchCV` ile hiperparametre ayarı yapıldı.

## Depo yapısı
```
├── data/
│   ├── raw/                 # ham veri (git dışı, aşağıya bakın)
│   └── processed/           # train/test parquet ve test tahminleri (git dışı, Notebook 1 ve 5 üretir)
├── docs/
│   ├── data_dictionary.md   # veri sözlüğü
│   └── proposal/            # proje önerisi
├── notebooks/               # 6 notebook (aşağıdaki sırayla çalıştırılır)
├── results/
│   ├── best_params/         # ayarlanan hiperparametreler (JSON)
│   ├── figures/             # Şekil 1–28 (PNG, 300 dpi)
│   └── metrics/             # tüm tablolar (CSV)
├── src/
│   ├── config.py            # sabitler, yollar, öznitelik listeleri
│   ├── preprocess.py        # veri hazırlama fonksiyonları ve ön işleme Pipeline'ı
│   ├── evaluate.py          # ortak CV protokolü ve metrikler
│   └── plotting.py          # ortak grafik stili
└── requirements.txt
```

## Notebook'lar ve çalıştırma sırası

| # | Notebook | Sorumlu | İçerik | Şekiller |
|---|---|---|---|---|
| 1 | `BerkayAras_23040301055_isNaN_FET445_1.ipynb` | Berkay | Sütun envanteri, sızıntı analizi, temizleme, öznitelik türetme, eğitim/test bölmesi | — |
| 2 | `EmrullahYildiz_23040301101_isNaN_FET445_2.ipynb` | Emrullah | Keşifsel veri analizi ve ön işleme kararları | 1–8 |
| 3 | `BerkayAras_23040301055_isNaN_FET445_3.ipynb` | Berkay | Path A: L1 seçimi, LR, GNB, Random Forest, LightGBM | 9–10 |
| 4 | `EmrullahYildiz_23040301101_isNaN_FET445_4.ipynb` | Emrullah | Path B: KBest seçimi, Karar Ağacı, Lasso, HistGB, XGBoost | 11–12 |
| 5 | `BerkayAras_23040301055_isNaN_FET445_5.ipynb` | Berkay | Birleşik karşılaştırma, Voting, şampiyon seçimi, **kilitli test**, eşik politikaları, kalibrasyon, bootstrap | 13–22 |
| 6 | `EmrullahYildiz_23040301101_isNaN_FET445_6.ipynb` | Emrullah | SHAP yorumlama, hata analizi, alt grup performansı | 23–28 |

Notebook'lar 1 → 6 sırasıyla çalıştırılmalıdır; her biri bir öncekinin çıktılarını kullanır.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
Python 3.10 ile test edilmiştir. GPU gerekmez.

**Veri:** Kaggle "Lending Club Loan Data" (`wordsforthewise/lending-club`) veri setindeki
`accepted_2007_to_2018Q4.csv.gz` dosyasını indirip `data/raw/` klasörüne koyun (~1,6 GB, git'e eklenmez).

## Sınırlılıklar
- Yalnızca onaylanmış krediler var; reddedilen başvuruların sonucu bilinmiyor (seçim yanlılığı).
- Rastgele bölme kullanıldı. Zaman kayması ve son yıllardaki sağdan sansürleme raporda tartışılıyor.
- Sınıf ağırlıklandırma nedeniyle olasılıklar kalibre değil. Sıralama doğru, ancak olasılıklar doğrudan temerrüt yüzdesi olarak okunmamalı.
- Kredi alt notu ve faiz oranı, LendingClub'ın kendi risk değerlendirmesini yansıtıyor.

## Teslimler
- Rapor: `docs/report/` *(eklenecek)*
- Video sunum: *(YouTube bağlantısı eklenecek)*