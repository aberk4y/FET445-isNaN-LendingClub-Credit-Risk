# Veri Sözlüğü — LendingClub Kredi Temerrüt Projesi (Ekip `isNaN`)

**Sorumlu:** Emrullah Yıldız (23040301101)

## 1. Veri setinin tanıtımı

| Özellik | Değer |
|---|---|
| Ad | All Lending Club Loan Data — `accepted_2007_to_2018Q4.csv.gz` |
| Kaynak | N. George, "All Lending Club loan data," Kaggle, 2019. https://www.kaggle.com/datasets/wordsforthewise/lending-club [1] |
| Lisans | CC0: Public Domain (kişisel tanımlayıcı içermez) |
| Toplanma | LendingClub platformunda 2007 Haziran – 2018 Aralık arasında **onaylanmış** bireysel kredilerin kayıtları; şirketin kamuya açtığı veriden derlenmiştir. |
| Bir satır | Onaylanmış tek bir bireysel kredi |
| Ham boyut | 2.260.701 satır × 151 sütun |
| Analiz kümesi | Sonucu kesinleşmiş 1.345.310 kredi (`Fully Paid` / `Charged Off`) |
| Eğitim / test | 1.076.248 / 269.062 (katmanlı, `random_state = 42`) |
| Hedef | `target`: 1 = Charged Off (temerrüt, **pozitif sınıf**), 0 = Fully Paid |
| Sınıf dengesi | Charged Off %19,96 (268.559) · Fully Paid %80,04 (1.076.751) |

Eksik değer oranları **yalnızca eğitim kümesinden** hesaplanmıştır (Notebook 1 çıktısı `train.parquet`).

## 2. Modelde kullanılan sütunlar

| # | Sütun (işlenmiş) | Ham sütun | Açıklama | Tür | Birim / Kategoriler | Eksik % (eğitim) | Rol |
|---|---|---|---|---|---|---|---|
| 1 | `loan_amnt` | `loan_amnt` | Başvuranın talep ettiği kredi tutarı | Sayısal (sürekli) | USD, 500 – 40.000 | 0,00 | öznitelik |
| 2 | `int_rate` | `int_rate` | Krediye uygulanan yıllık faiz oranı | Sayısal (sürekli) | %, 5,31 – 30,99 | 0,00 | öznitelik |
| 3 | `installment` | `installment` | Aylık taksit tutarı | Sayısal (sürekli) | USD, 4,93 – 1.719,83 | 0,00 | öznitelik |
| 4 | `annual_inc` | `annual_inc` | Beyan edilen yıllık brüt gelir (≤ 0 değerler NaN yapıldı) | Sayısal (sürekli, sağa çarpık) | USD, 1 – 9.550.000 | 0,03 | öznitelik |
| 5 | `dti` | `dti` | Aylık borç ödemelerinin aylık gelire oranı (−1 ve 999 yer tutucuları NaN yapıldı) | Sayısal (sürekli) | %, 0 – 991,6 | 0,03 | öznitelik |
| 6 | `delinq_2yrs` | `delinq_2yrs` | Son 2 yılda 30+ gün gecikme sayısı | Sayısal (sayım) | adet, 0 – 39 | 0,00 | öznitelik |
| 7 | `inq_last_6mths` | `inq_last_6mths` | Son 6 aydaki kredi sorgulama sayısı | Sayısal (sayım) | adet, 0 – 8 | 0,00 | öznitelik |
| 8 | `open_acc` | `open_acc` | Açık kredi hesabı sayısı | Sayısal (sayım) | adet, 0 – 90 | 0,00 | öznitelik |
| 9 | `pub_rec` | `pub_rec` | Olumsuz kamu kaydı sayısı | Sayısal (sayım) | adet, 0 – 86 | 0,00 | öznitelik |
| 10 | `revol_bal` | `revol_bal` | Döner kredi (kredi kartı) bakiyesi | Sayısal (sürekli, sağa çarpık) | USD, 0 – 2.904.836 | 0,00 | öznitelik |
| 11 | `revol_util` | `revol_util` | Döner kredi limit kullanım oranı (>100 = limit aşımı, gerçek değer) | Sayısal (sürekli) | %, 0 – 892,3 | 0,06 | öznitelik |
| 12 | `total_acc` | `total_acc` | Toplam kredi hesabı sayısı | Sayısal (sayım) | adet, 2 – 176 | 0,00 | öznitelik |
| 13 | `mort_acc` | `mort_acc` | İpotek hesabı sayısı | Sayısal (sayım) | adet, 0 – 51 | 3,53 | öznitelik |
| 14 | `pub_rec_bankruptcies` | `pub_rec_bankruptcies` | Kamu kayıtlarındaki iflas sayısı | Sayısal (sayım) | adet, 0 – 11 | 0,05 | öznitelik |
| 15 | `fico_mean` | `fico_range_low`, `fico_range_high` | Başvuru anındaki FICO aralığının ortası (iki sütun her zaman 4 puan farklı) | Sayısal (türetilmiş) | puan, 627 – 847,5 | 0,00 | öznitelik |
| 16 | `credit_history_years` | `earliest_cr_line`, `issue_d` | Başvuru anındaki kredi geçmişi uzunluğu | Sayısal (türetilmiş, tarihten) | yıl, 3,0 – 83,2 | 0,00 | öznitelik |
| 17 | `sub_grade_num` | `sub_grade` | LendingClub alt risk notu, sırası korunarak sayıya çevrildi | Sıralı | A1 = 1 … G5 = 35 | 0,00 | öznitelik |
| 18 | `emp_length_num` | `emp_length` | Çalışma süresi | Sıralı | yıl, 0 (`< 1 year`) – 10 (`10+ years`) | 5,84 | öznitelik |
| 19 | `term_60` | `term` | Kredi vadesi 60 ay mı? | İkili | 0 = 36 ay, 1 = 60 ay | 0,00 | öznitelik |
| 20 | `initial_list_w` | `initial_list_status` | Kredi platformda bütün (`w`) olarak mı listelendi? | İkili | 0 = `f` (kesirli), 1 = `w` (bütün) | 0,00 | öznitelik |
| 21 | `is_joint` | `application_type` | Ortak başvuru mu? | İkili | 0 = Individual, 1 = Joint App | 0,00 | öznitelik |
| 22 | `home_ownership` | `home_ownership` | Konut sahipliği durumu | Kategorik (nominal) | MORTGAGE, RENT, OWN, ANY, OTHER, NONE (son üçü < %0,04) | 0,00 | öznitelik |
| 23 | `verification_status` | `verification_status` | Gelirin doğrulanma durumu | Kategorik (nominal) | Not Verified, Source Verified, Verified | 0,00 | öznitelik |
| 24 | `purpose` | `purpose` | Kredinin amacı | Kategorik (nominal) | 14 kategori (ör. debt_consolidation, credit_card) | 0,00 | öznitelik |
| 25 | `addr_state` | `addr_state` | Başvuranın yaşadığı eyalet | Kategorik (nominal) | 51 kategori (50 eyalet + DC) | 0,00 | öznitelik |
| 26 | `loan_to_income` | — | `loan_amnt` / `annual_inc` | Sayısal (türetilmiş oran) | oran, 0 – 40.000 | 0,03 | öznitelik (ablasyon) |
| 27 | `installment_to_income` | — | `installment` / (`annual_inc` / 12) | Sayısal (türetilmiş oran) | oran, 0 – 13.208 | 0,03 | öznitelik (ablasyon) |
| 28 | `revol_bal_to_income` | — | `revol_bal` / `annual_inc` | Sayısal (türetilmiş oran) | oran, 0 – 65.324 | 0,03 | öznitelik (ablasyon) |
| — | `issue_d` | `issue_d` | Kredinin verildiği ay | Tarih | 2007-07 – 2018-12 | 0,00 | **yardımcı** (öznitelik değil; kredi yaşı hesabı ve zaman analizi) |
| — | `target` | `loan_status` | Kredinin sonucu | İkili (hedef) | 1 = Charged Off, 0 = Fully Paid | 0,00 | **hedef** |

**Toplam:** 28 öznitelik (25 temel + 3 türetilmiş oran), 1 yardımcı sütun, 1 hedef.

## 3. Dışarıda bırakılan sütunlar

Ham dosyadaki 151 sütunun tamamının rolü `results/metrics/column_inventory.csv` dosyasındadır. Özet:

| Grup | Sütun sayısı | Örnekler | Gerekçe |
|---|---|---|---|
| **Sızıntı** (onay / ödeme sonrası) | 41 | `funded_amnt`, `total_pymnt`, `total_rec_prncp`, `recoveries`, `collection_recovery_fee`, `last_pymnt_amnt`, `last_fico_range_*`, `hardship_*`, `debt_settlement_flag`, `settlement_*` | Kredi verildikten sonra oluşur; başvuru anında bilinmez ve hedefi doğrudan ele verir. |
| Kimlik / serbest metin | 6 | `id`, `member_id`, `url`, `emp_title`, `title`, `desc` | Öngörü gücü yok veya yüksek kardinaliteli serbest metin. |
| Ortak başvuru | 16 | `annual_inc_joint`, `dti_joint`, `sec_app_*` | Yalnızca ortak başvurularda (~%2) dolu. |
| Tekrar eden / etik | 3 | `grade`, `zip_code`, `policy_code` | `grade` = `sub_grade`'in ilk harfi; `zip_code` ~900 kategori ve demografik vekil (*redlining*) riski taşır; `policy_code` sabit. |
| Kapsam dışı (büro) | 57 | `tot_cur_bal`, `bc_util`, `num_actv_bc_tl`, `mths_since_last_delinq` | Başvuru anında bilinir (sızıntı **değil**) ancak birçoğu erken yıllarda eksik; proje önerisindeki öznitelik kümesiyle sınırlı kalındı. |
| Hedef filtresi dışı satırlar | — | `Current`, `Late`, `In Grace Period`, `Default`, `Does not meet the credit policy...` | Sonucu belli değil veya güncel kredi politikasını temsil etmiyor (915.391 satır). |

## Kaynakça
[1] N. George, "All Lending Club loan data," Kaggle, 2019. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/wordsforthewise/lending-club