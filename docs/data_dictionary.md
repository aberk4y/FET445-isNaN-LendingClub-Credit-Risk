# LendingClub Veri Sözlüğü (28 Seçili Sütun)

Projede yalnızca kredi başvuru anında bilinen **27 öznitelik** ve **1 hedef değişken (`loan_status`)** olmak üzere toplam **28 sütun** kullanılmıştır. Kredi onayından sonra oluşan ödeme/tahsilat sütunları veri sızıntısını (*data leakage*) önlemek amacıyla en başta dışlanmıştır.

| Sütun Adı | Veri Türü | Açıklama | Birim / Değer Aralığı | Eğitim Eksik Oranı (%) |
| :--- | :--- | :--- | :--- | :--- |
| `loan_amnt` | Sayısal (Sürekli) | Başvuru sahibinin talep ettiği kredi tutarı | USD ($500 – $40.000) | %0.00 |
| `installment` | Sayısal (Sürekli) | Kredi onaylandığında ödenecek aylık taksit tutarı | USD ($4.93 – $1.719.83) | %0.00 |
| `int_rate` | Sayısal (Sürekli) | Krediye uygulanan yıllık faiz oranı | Yüzde (%5.31 – %30.99) | %0.00 |
| `annual_inc` | Sayısal (Sürekli - Sağa Çarpık) | Başvuru sahibinin beyan ettiği yıllık brüt gelir (`log1p` uygulanır) | USD ($0 – $10.999.200) | %0.00 |
| `dti` | Sayısal (Sürekli) | Aylık borç ödemelerinin aylık gelire oranı (*Debt-to-Income*) | Oran / Yüzde (-1 – 999) | %0.03 |
| `delinq_2yrs` | Sayısal (Kesikli) | Son 2 yılda 30+ gün gecikmeye düşen kredi/ödeme sayısı | Adet (0 – 39) | %0.00 |
| `inq_last_6mths` | Sayısal (Kesikli) | Son 6 aydaki kredi sorgulama sayısı (konut/oto hariç) | Adet (0 – 33) | %0.00 (1 satır) |
| `open_acc` | Sayısal (Kesikli) | Kredi dosyasındaki mevcut açık kredi hesabı sayısı | Adet (0 – 90) | %0.00 |
| `pub_rec` | Sayısal (Kesikli) | Olumsuz kamu kaydı (haciz, vergi borcu vb.) sayısı | Adet (0 – 86) | %0.00 |
| `revol_bal` | Sayısal (Sürekli - Sağa Çarpık) | Toplam döner (*revolving*) kredi bakiyesi (`log1p` uygulanır) | USD ($0 – $2.904.836) | %0.00 |
| `revol_util` | Sayısal (Sürekli) | Döner kredi limitinin kullanım oranı | Yüzde (%0.0 – %892.3) | %0.07 |
| `total_acc` | Sayısal (Kesikli) | Kredi dosyasındaki toplam (açık ve kapalı) hesap sayısı | Adet (2 – 176) | %0.00 |
| `mort_acc` | Sayısal (Kesikli) | Sahip olunan konut kredisi (*mortgage*) hesabı sayısı | Adet (0 – 51) | %3.53 |
| `pub_rec_bankruptcies` | Sayısal (Kesikli) | Kamu kayıtlarına geçmiş resmi iflas sayısı | Adet (0 – 12) | %0.05 |
| `fico_range_low` | Sayısal (Kesikli) | Başvuru anındaki FICO kredi skor aralığının alt sınırı | Puan (625 – 845) | %0.00 |
| `fico_range_high` | Sayısal (Kesikli) | Başvuru anındaki FICO kredi skor aralığının üst sınırı | Puan (629 – 850) | %0.00 |
| `sub_grade` | Kategorik (Sıralı) | LendingClub tarafından atanan alt kredi risk derecesi | `A1` – `G5` (35 sıralı sınıf) | %0.00 |
| `emp_length` | Kategorik (Sıralı) | Mevcut işteki toplam çalışma süresi | `< 1 year` – `10+ years` (11 sınıf) | %5.84 |
| `home_ownership` | Kategorik (Nominal) | Başvuru sahibinin konut mülkiyet durumu | `MORTGAGE`, `RENT`, `OWN`, `ANY`, `OTHER`, `NONE` | %0.00 |
| `verification_status` | Kategorik (Nominal) | Gelirin LendingClub tarafından doğrulanma durumu | `Verified`, `Source Verified`, `Not Verified` | %0.00 |
| `purpose` | Kategorik (Nominal) | Kredi çekilme amacı | `debt_consolidation`, `credit_card`, `home_improvement` vb. (14 sınıf) | %0.00 |
| `addr_state` | Kategorik (Nominal) | Başvuru sahibinin ikamet ettiği ABD eyaleti | 2 harfli eyalet kodu (`CA`, `NY`, `TX` vb. — 51 sınıf) | %0.00 |
| `zip_code` | Kategorik (Nominal) | Posta kodunun ilk 3 hanesi (anonimleştirilmiş bölge kodu) | `xxx` formatı (örn. `945xx`) | %0.00 |
| `term` | İkili (Binary) | Kredi vadesi (ön işlemede `36 months -> 0`, `60 months -> 1` kodlanır) | `36 months` (`0`), `60 months` (`1`) | %0.00 |
| `initial_list_status` | İkili (Binary) | Kredinin piyasaya ilk arz statüsü (tam veya parçalı fonlama) | `w` (Whole), `f` (Fractional) | %0.00 |
| `application_type` | İkili (Binary) | Başvurunun bireysel veya ortak başvuru olma durumu | `Individual`, `Joint App` | %0.00 |
| `earliest_cr_line` (`earliest_cr_year`) | Tarih / Sayısal | İlk kredi hesabının açılış tarihi (ön işlemede açılış yılına dönüştürülür) | Yıl (`1933` – `2015`) | %0.00 |
| `loan_status` *(Hedef)* | İkili (Target) | Kredinin nihai ödeme durumu (`Fully Paid = 0`, `Charged Off = 1`) | `0` (%80.04), `1` (%19.96) | %0.00 |