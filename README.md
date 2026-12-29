# FET445 Veri Madenciliği — LendingClub Kredi Temerrüt Riski Tahmini

**Ekip:** isNaN  
**Üyeler:** Berkay Aras (23040301055) · Emrullah Yıldız (23040301101)  
**Öğretim Üyesi:** Dr. Yıldız Karadayı · İstanbul Topkapı Üniversitesi

## Teslimler

| Teslim | Berkay Aras | Emrullah Yıldız |
|---|---|---|
| 📄 Proje raporu (PDF) | [Rapor](docs/report/BerkayAras_23040301055_isNaN_FET445_ProjectReport.pdf) | [Rapor](docs/report/EmrullahYildiz_23040301101_isNaN_FET445_ProjectReport.pdf) |
| 🖼️ Sunum slaytları (PDF) | [Slaytlar](docs/presentation/BerkayAras_23040301055_isNaN_FET445_Presentation.pdf) | [Slaytlar](docs/presentation/EmrullahYildiz_23040301101_isNaN_FET445_Presentation.pdf) |
| 🗂️ Sunum slaytları (PPTX) | [PPTX](docs/presentation/BerkayAras_23040301055_isNaN_FET445_Presentation.pptx) | [PPTX](docs/presentation/EmrullahYildiz_23040301101_isNaN_FET445_Presentation.pptx) |
| 📝 Proje önerisi (PDF) | [Öneri](docs/proposal/BerkayAras_23040301055_isNaN_FET445_ProjectOutline.pdf) | [Öneri](docs/proposal/EmrullahYildiz_23040301101_isNaN_FET445_ProjectOutline.pdf) |

| Ortak | Bağlantı |
|---|---|
| ▶️ Sunum videosu (YouTube) | [https://youtu.be/_M7bp9DzmEE](https://youtu.be/_M7bp9DzmEE) |
| 🎬 Sunum videosu (MP4) | [BerkayAras_23040301055_isNaN_FET445_Presentation.mp4](docs/presentation/BerkayAras_23040301055_isNaN_FET445_Presentation.mp4) |
| 📚 Veri sözlüğü | [docs/data_dictionary.md](docs/data_dictionary.md) |
| 💻 Notebook'lar | [notebooks/](notebooks/) |
| 💾 Veri seti (ham, ~393 MB) | [accepted_2007_to_2018Q4.csv.gz](https://github.com/aberk4y/FET445-isNaN-LendingClub-Credit-Risk/releases/download/v1.0/accepted_2007_to_2018Q4.csv.gz) · [v1.0 sürümü](https://github.com/aberk4y/FET445-isNaN-LendingClub-Credit-Risk/releases/tag/v1.0) |

## Araştırma sorusu
> Başvuru anındaki finansal profil ve kredi koşullarına göre hangi bireysel kredi başvuru sahiplerinin temerrüt riski yüksektir?

LendingClub'ın 2007–2018 arasında verdiği ve sonucu belli olan **1.345.310 kredi** üzerinde ikili sınıflandırma yaptık.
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

- Şampiyon modeli **test kümesini açmadan**, yalnızca 5 katlı ÇD sonuçlarıyla seçtik. Testte de PR-AUC, ROC-AUC ve F1'de en yüksek değeri bu model aldı.
- Karar eşiği 0,531. Bu değer OOF tahminlerinde F1'i en yüksek yapan eşiktir.
- 25 yapılandırmanın 23'ünde ÇD ile test arasındaki fark 0,003'ün altında kaldı. Sızıntı ya da aşırı öğrenme belirtisi görülmedi.
- Eşleştirilmiş bootstrap (B = 500) sonucuna göre şampiyon Voting'den, Path B modellerinden ve lojistik regresyondan anlamlı biçimde daha iyi. Türetilmiş oranlar olmadan eğitilen XGBoost ile arasındaki fark (−0,0002) anlamlı değil.
- En riskli %10'luk dilimde temerrüt oranı %47,6, en güvenli dilimde %3,4.
- SHAP'a göre en önemli öznitelikler kredi alt notu, vade, borç/gelir oranı, FICO puanı ve konut durumu.

Tüm sonuçlar `results/metrics/`, tüm grafikler `results/figures/` (Şekil 1–28) klasöründe.

## Yöntem özeti
- **Sızıntı önleme:** Kredi verildikten sonra oluşan 41 sütunu çıkardık. Tüm doldurma, kırpma, ölçekleme, kodlama ve öznitelik seçimi adımları `Pipeline` içinde, her ÇD katının yalnızca eğitim kısmında öğrenilir.
- **Bölme:** %80 eğitim / %20 kilitli test (katmanlı, `random_state=42`). Test kümesini model seçimi bittikten sonra yalnızca bir kez kullandık.
- **Değerlendirme:** Ortak `StratifiedKFold(5)`. Birincil metrik PR-AUC; ek olarak ROC-AUC, F1, recall, precision, Brier ve log-loss.
- **Dengesizlik:** `class_weight="balanced"` / `scale_pos_weight`.
- **Öznitelik seçimi:**
  - Path A (Berkay): L1 lojistik regresyon ile `SelectFromModel`.
  - Path B (Emrullah): `SelectKBest(f_classif)`.
  - Seçim miktarını 1-SE kuralıyla belirledik.
- **Modeller:** Kukla, Lojistik Regresyon, Lasso-LR, Gaussian NB, Karar Ağacı, Random Forest, LightGBM, HistGradientBoosting, XGBoost, soft Voting.
- **Hiperparametre ayarı:** `RandomizedSearchCV`, eğitim verisinin %25'lik katmanlı örnekleminde. Veri miktarına bağlı ayarlar tam veriye ölçeklendi. En iyi değerler `results/best_params/` klasöründe.

## Depo yapısı
```
├── data/
│   ├── raw/                 # ham veri (git dışı, v1.0 sürümünden indirilir)
│   └── processed/           # train/test parquet ve test tahminleri (git dışı, Notebook 1 ve 5 üretir)
├── docs/
│   ├── report/              # iki üyenin adıyla proje raporu (PDF)
│   ├── presentation/        # sunum videosu (MP4) ve iki üyenin slaytları (PDF, PPTX)
│   ├── proposal/            # iki üyenin adıyla proje önerisi (PDF)
│   └── data_dictionary.md   # veri sözlüğü
├── notebooks/               # 6 notebook (aşağıdaki sırayla çalıştırılır)
├── results/
│   ├── best_params/         # ayarlanan hiperparametreler (JSON)
│   ├── figures/             # Şekil 1–28 (PNG, 300 dpi)
│   └── metrics/             # tüm tablolar (CSV)
├── src/
│   ├── config.py            # sabitler, yollar, öznitelik listeleri
│   ├── preprocess.py        # veri hazırlama fonksiyonları ve ön işleme Pipeline'ı
│   ├── evaluate.py          # ortak ÇD protokolü ve metrikler
│   └── plotting.py          # ortak grafik stili
└── requirements.txt
```

## Notebook'lar ve çalıştırma sırası

| # | Notebook | Sorumlu | İçerik | Şekiller |
|---|---|---|---|---|
| 1 | [`BerkayAras_23040301055_isNaN_FET445_1.ipynb`](notebooks/BerkayAras_23040301055_isNaN_FET445_1.ipynb) | Berkay | Sütun envanteri, sızıntı analizi, temizleme, öznitelik türetme, eğitim/test bölmesi | — |
| 2 | [`EmrullahYildiz_23040301101_isNaN_FET445_2.ipynb`](notebooks/EmrullahYildiz_23040301101_isNaN_FET445_2.ipynb) | Emrullah | Keşifsel veri analizi ve ön işleme kararları | 1–8 |
| 3 | [`BerkayAras_23040301055_isNaN_FET445_3.ipynb`](notebooks/BerkayAras_23040301055_isNaN_FET445_3.ipynb) | Berkay | Path A: L1 seçimi, LR, GNB, Random Forest, LightGBM | 9–10 |
| 4 | [`EmrullahYildiz_23040301101_isNaN_FET445_4.ipynb`](notebooks/EmrullahYildiz_23040301101_isNaN_FET445_4.ipynb) | Emrullah | Path B: KBest seçimi, Karar Ağacı, Lasso, HistGB, XGBoost | 11–12 |
| 5 | [`BerkayAras_23040301055_isNaN_FET445_5.ipynb`](notebooks/BerkayAras_23040301055_isNaN_FET445_5.ipynb) | Berkay | Birleşik karşılaştırma, Voting, şampiyon seçimi, **kilitli test**, eşik politikaları, kalibrasyon, bootstrap | 13–22 |
| 6 | [`EmrullahYildiz_23040301101_isNaN_FET445_6.ipynb`](notebooks/EmrullahYildiz_23040301101_isNaN_FET445_6.ipynb) | Emrullah | SHAP yorumlama, hata analizi, alt grup performansı | 23–28 |

Her notebook bir öncekinin çıktılarını kullandığı için notebook'lar 1 → 6 sırasıyla çalıştırılmalıdır.

## Kurulum ve yeniden üretme

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```
Python 3.10 ile test edildi. GPU gerekmez.

**Veri:** Ham veri dosyası yaklaşık 393 MB olduğu ve GitHub'ın 100 MB'lık dosya sınırını aştığı için depoya değil, [v1.0 sürümüne](https://github.com/aberk4y/FET445-isNaN-LendingClub-Credit-Risk/releases/tag/v1.0) eklendi.
Dosyanın kaynağı Kaggle'daki "All Lending Club loan data" (`wordsforthewise/lending-club`, CC0) veri setidir.

1. [`accepted_2007_to_2018Q4.csv.gz`](https://github.com/aberk4y/FET445-isNaN-LendingClub-Credit-Risk/releases/download/v1.0/accepted_2007_to_2018Q4.csv.gz) dosyasını indirin ve adını değiştirmeden `data/raw/` klasörüne koyun.
2. Notebook'ları 1'den 6'ya kadar sırayla çalıştırın. Tüm tohum değerleri `src/config.py` içinde sabit.

## Sınırlılıklar
- Veride yalnızca onaylanmış krediler var. Reddedilen başvuruların sonucu bilinmiyor (seçim yanlılığı).
- Rastgele bölme kullandık. Zaman kayması ve son yıllardaki sağdan sansürleme raporda tartışılıyor.
- Sınıf ağırlıklandırma nedeniyle olasılıklar kalibre değil. Sıralama doğru, ancak olasılıklar doğrudan temerrüt yüzdesi olarak okunmamalı.
- Kredi alt notu ve faiz oranı LendingClub'ın kendi risk değerlendirmesini yansıtıyor.

## Veri seti atfı
N. George, "All Lending Club loan data," Kaggle, 2019. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/wordsforthewise/lending-club
