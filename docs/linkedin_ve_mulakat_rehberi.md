# LinkedIn Paylaşım Taslakları (Olgun, Abartısız, Yönetici & Kıdemli Mühendis Dostu)

> **Ton İlkesi:** Sıfır "devrim yaptım" abartısı, sıfır yapay emoji yağmuru. CEO, CTO ve kıdemli ML mühendislerinin saygı duyduğu şey: **merak + deneysel disiplin + kendi modelinin sınırını dürüstçe raporlama.**

---

## Seçenek 1 — Kısa ve Net Versiyon (Önerilen — Okunma Oranı En Yüksek)

Rastgele çapraz doğrulamada **0.982 R²** alan modelim, gerçek mekânsal testte **-2.15 R²**'ye düştü. Bu projeden öğrendiğim en değerli şey de tam olarak bu fark oldu.

Makine öğrenmesi temellerini gerçek bir problem üzerinde pekiştirmek için 2024–2025'in üç güncel makalesini tek bir deneyde birleştirdim:
- **SatCLIP (AAAI 2025, Microsoft):** Uydu görüntüsü indirmeden `(enlem, boylam)` koordinatlarını 256 boyutlu uydu-hizalı çevre vektörüne dönüştürüyor.
- **TabPFN v2 (Nature 2025):** Küçük tablo verilerinde tek ileri geçişte (in-context learning) tahmin üretiyor.
- **Split Conformal Prediction (ICLR 2024 ailesi):** Tek nokta tahmini yerine %90 hedefli belirsizlik aralığı veriyor.

Türkiye'nin 81 ilinden Open-Meteo 2024 güneş radyasyonu verisinde yaptığım deneyde üç net sonuç çıktı:

1. **Mekânsal veri sızıntısı (Spatial Leakage):** Rastgele bölünmede `Ridge + SatCLIP` **0.982 R²** (MAE 10.2) verdi. Çünkü SatCLIP uzayında Rize–Trabzon benzerliği 0.99, İstanbul–Yalova 0.98; model coğrafyayı öğrenmek yerine yan komşusundan kopya çekiyordu.
2. **35 km tamponlu Mekânsal Blok CV:** Test bloklarına 35 km'den yakın eğitim noktalarını çıkardığımda 256 boyutlu `SatCLIP L40`, ~95 eğitim noktasında boyut lanetine (`p > n`) yenilip **-2.15 R²**'ye düştü. Bu rejimde **TabPFN v2 + ham koordinatlar** (0.667 R², 0.18 sn) en iyi genellemeyi sağladı.
3. **Dağılım kayması ve belirsizlik:** Rastgele bölünmede %90 hedefini tutan Conformal kapsama, yeni coğrafi bölgelere geçince **%76.3**'e geriledi.

Ardından iki takip deneyi daha kurdum:
- **Türkiye'de boyut sıkıştırma (sızıntısız PCA):** 256 boyutlu SatCLIP'i 4–8 PCA bileşenine indirmek çöküşü büyük ölçüde düzeltti (`CatBoost + L40 + PCA(8)`: `-0.748` → `+0.682 R²`), ancak kalibrasyon bloğunda en iyi görünen yapılandırma test bloğunda hâlâ dalgalı kaldı.
- **20.640 bölgelik California Housing (25 km tamponlu mekânsal holdout):** Bu kez SatCLIP, aynı modelde ham koordinatları açık farkla geçti (`CatBoost`: `0.262` → `0.467 R²`). Buna rağmen en çarpıcı sonuç şuydu: Yalnızca 2.048 satırla **hiç koordinat kullanmayan TabPFN v2 (`0.613 MAE`, `0.38 sn`)**, hem 15 kat yavaş çalışan SatCLIP kombinasyonunu hem de 11.766 satırla eğitilen CatBoost'u yakaladı.
- **Hata analizi:** Türkiye'de SatCLIP'in en çok yanıldığı yerler **Gümüşhane (`202 kWh/m²` hata) ve Bayburt (`176 kWh/m²` hata)** oldu — çünkü model bunları yakınlıktan dolayı bulutlu Doğu Karadeniz kıyısıyla (Rize/Trabzon) eşleştirdi, oysa dağ bariyerinin arkasındaki yağmur gölgesinde (1.200–2.044 m rakım) çok daha güneşli bir mikro-iklim var.

Sonuç olarak büyük bir foundation model eklemek her zaman daha iyi skor getirmiyor; değerlendirme protokolü dürüst kurulmadığında sadece daha ikna edici bir aşırı öğrenme üretiyor.

Kod, tekrar üretilebilir Colab defteri ve tüm deney tabloları GitHub'da: https://github.com/umutbudun94/satclip-spatial-ml

#MachineLearning #DataScience #SpatialML #SatCLIP #TabPFN #ConformalPrediction

---

## Paylaşım Görseli Sırası (2 Görsel Yeterli — Temiz ve Ciddi)
1. **1. Görsel:** [`docs/img/leakage_bar.png`](img/leakage_bar.png) (`turkey_leakage_bar.html` ekran görüntüsü) (Mavi Rastgele CV vs Kırmızı Mekânsal Blok CV — tek bakışta tezi kanıtlıyor).
2. **2. Görsel:** [`docs/img/error_map.png`](img/error_map.png) — yan yana eşit zoom'lu Türkiye hata haritası.

---

## Paylaşmadan Önce 30 Saniyelik Kendini Kontrol Listesi
- [ ] GitHub reposunda `.venv` veya gereksiz büyük geçici dosyalar yok (`.gitignore` aktif).
- [ ] README'deki tüm sayılar Colab'dan çıkan gerçek sayılarla birebir aynı.
- [ ] Aşağıdaki 5 soruyu kâğıda bakmadan rahatça cevaplayabiliyorum:
  1. *Spatial Leakage ve 35 km tampon (buffer) neyi engelledi?*
  2. *`R²` nasıl eksi (-2.15) çıktı?*
  3. *Boyut laneti (`p = 256 > n = 95`) neden aşırı öğrenme yaptı?*
  4. *PCA'yı neden sadece `train` verisine `fit_transform` ettin?*
  5. *Conformal %90 kapsaması yeni coğrafi bölgede neden %76.3'e düştü?*
