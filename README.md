# Adres Değil Manzara: SatCLIP + TabPFN v2 + Conformal Prediction ile Mekânsal Genelleme

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![SatCLIP](https://img.shields.io/badge/SatCLIP-AAAI%202025-1f6feb)](https://arxiv.org/abs/2311.17179)
[![TabPFN v2](https://img.shields.io/badge/TabPFN%20v2-Nature%202025-8250df)](https://www.nature.com/articles/s41586-024-08328-6)

> *"Bir modele `(enlem, boylam)` vermek ona adres vermektir. SatCLIP embedding'i vermek, o adresin uydudan nasıl göründüğünü anlatmaktır — ancak küçük veride 256 boyutlu bir foundation embedding her zaman ham koordinatı yenmez."*

Bu proje, **2024–2025'in üç güncel makalesini** tek bir tekrar üretilebilir deney boru hattında birleştirerek, coğrafi makine öğrenmesindeki üç kritik mühendislik sorusunu gerçek veriyle test eder:

1. **Mekânsal Veri Sızıntısı (Spatial Leakage):** Rastgele bölünme (*random holdout*) ile **35 km tamponlu Mekânsal Blok Holdout** arasındaki skor uçurumu ne kadar büyük?
2. **Küçük Fiziksel Veri vs Büyük Kentsel Veri:** Uydu-hizalı **SatCLIP** embedding'leri (`L40` / `L10` / sızıntısız `PCA`) hangi rejimde ham koordinatları geçiyor, hangi rejimde boyut lanetine ($p > n$) yeniliyor?
3. **Dağılım Kayması Altında Belirsizlik:** **Split Conformal Prediction** (%90 hedef aralık) yabancı coğrafi bölgelere geçildiğinde ne kadar güvenilir kalıyor?

---

## Boru Hattı

```mermaid
flowchart LR
    A["Koordinatlar<br/>(enlem, boylam)"] --> B["SatCLIP Location Encoder<br/>ViT16-L40 / L10 → 256-d"]
    A --> C["Mekânsal Blok CV<br/>ızgara blokları + BallTree tampon"]
    T["Tablo özellikleri<br/>(Open-Meteo / California)"] --> F
    B --> P["Sızıntısız PCA<br/>(yalnızca train'de fit)"]
    P --> F["4'lü ablasyon<br/>no_coords · raw_coords ·<br/>satclip_only · satclip_plus_features"]
    B --> F
    C -->|"train / cal / test indeksleri"| M
    F --> M["Modeller<br/>Ridge · HistGBDT · CatBoost · TabPFN v2"]
    M -->|"cal artıkları → q̂"| K["Split Conformal<br/>%90 tahmin aralığı"]
    K --> R["Metrikler & Raporlar<br/>MAE · R² · en kötü blok · kapsama"]
```

**Sızıntı koruması (kod düzeyinde):**
* Test ve kalibrasyon kümeleri **tam ızgara blokları** olarak ayrılır; hiçbir blok iki kümede birden yer almaz.
* `buffer_km` içindeki eğitim noktaları, **hem `cal` hem `test`** noktalarına olan en yakın büyük-daire mesafesine göre çıkarılır ([`splits.py`](src/satclip_spatial/splits.py)). Mesafe sorgusu `sklearn.neighbors.BallTree(metric="haversine")` ile yapılır; `O(n_train × n_eval)` mesafe matrisi oluşturulmadığı için 20.640 noktalı California verisinde de bellek güvenlidir.
* Ölçekleyiciler ve PCA yalnızca eğitim kümesinde öğrenilir ([`fit_leakfree_pca`](src/satclip_spatial/models.py)); Ridge düzenlileştirme katsayısı eğitim kümesi üzerinde içsel `RidgeCV` ile seçilir (not: CLI betiği temel 4'lü ablasyonu çalıştırır, PCA deneyi Colab defterindeki Hücre 7'dedir).

---

## Dayandığı Makaleler

| Bileşen | Makale | Yayın | Kaynak |
| :--- | :--- | :--- | :--- |
| **Konum Temsili** | *SatCLIP: Global, General-Purpose Location Embeddings with Satellite Imagery* (Klemmer et al., Microsoft Research) | **AAAI 2025** | [arXiv](https://arxiv.org/abs/2311.17179) · [GitHub](https://github.com/microsoft/satclip) |
| **Tabular Foundation Model** | *Accurate predictions on small data with a tabular foundation model* (Hollmann et al., Prior Labs) | **Nature 2025** | [Nature](https://www.nature.com/articles/s41586-024-08328-6) · [GitHub](https://github.com/PriorLabs/TabPFN) |
| **Belirsizlik Ölçümü** | Split Conformal Prediction (sonlu-örneklem kuantil; *Conformal Risk Control* [ICLR 2024](https://arxiv.org/abs/2208.02814) ailesinin regresyon temeli) | **Split Conformal** | [arXiv](https://arxiv.org/abs/2208.02814) · [GitHub](https://github.com/aangelopoulos/conformal-risk) |

---

## Deney 1: Türkiye 81 İl & Çevresi Güneş Radyasyonu (Open-Meteo 2024, `n = 162`)

### 1.1. SatCLIP Sıfır-Görüntü Coğrafi Benzerlik Doğrulaması
Hiçbir uydu görüntüsü indirmeden yalnızca `(enlem, boylam)` koordinatlarının `SatCLIP-ViT16-L40` kosinüs benzerliği:
* **İstanbul** → Yalova (`0.98`), Kocaeli (`0.98`)
* **Konya** → Karaman (`0.97`), Aksaray (`0.97`), Niğde (`0.96`)
* **Rize** → Trabzon (`0.99`), Bayburt (`0.97`), Artvin (`0.97`)
* **Antalya** → Burdur (`0.96`), Denizli (`0.94`), Isparta (`0.93`)

### 1.2. Rastgele Bölünme vs 35 km Tamponlu Mekânsal Blok Holdout (Colab Deney Sonuçları)

| Bölünme | Model | Özellik Modu | MAE (kWh/m²) | RMSE | R² | %90 Conformal Kapsama | Genişlik (`2·q̂`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `random` | Ridge | `satclip_plus_features` | 10.239 | 12.761 | **+0.982** | 1.000 | 163.26 |
| `random` | TabPFN v2 | `satclip_plus_features` | 12.099 | 15.815 | +0.972 | 1.000 | 132.55 |
| `random` | TabPFN v2 | `raw_coords` | 14.004 | 18.317 | +0.962 | 1.000 | 132.95 |
| `spatial_buf35km` | **TabPFN v2** | **`raw_coords`** | **27.756** | **31.328** | **+0.667** | **1.000** | **167.68** |
| `spatial_buf35km` | CatBoost | `raw_coords` | 27.429 | 32.512 | +0.641 | 1.000 | 189.07 |
| `spatial_buf35km` | Ridge | `raw_coords` | 31.267 | 40.643 | +0.440 | 0.974 | 191.60 |
| `spatial_buf35km` | TabPFN v2 | `no_coords` | 38.578 | 43.961 | +0.344 | 1.000 | 246.15 |
| `spatial_buf35km` | CatBoost | `satclip_plus_features` | 49.408 | 71.779 | -0.748 | 0.895 | 203.40 |
| `spatial_buf35km` | TabPFN v2 | `satclip_plus_features` | 57.315 | 76.593 | -0.990 | **0.763** | 181.43 |
| `spatial_buf35km` | Ridge | `satclip_plus_features` | 73.318 | 96.447 | **-2.156** | 1.000 | 512.81 |

**Temel Bulgular (Tek Mekânsal Holdout Bölünmesi, `seed=42`):**
1. **Mekânsal Sızıntı:** Rastgele bölünmede `Ridge + SatCLIP` **+0.982 R²** ile kusursuz görünürken, 35 km tamponlu mekânsal blok holdout'ta **-2.156 R²**'ye düştü (MAE 7.2 kat arttı).
2. **Küçük Veride Boyut Etkisi ($p > n$ Hipotezi):** Eğitimde ~95 nokta varken 256 boyutlu `SatCLIP L40` vektörü bu bölünmede sert bir genelleme kaybı yaşadı; **RMSE (31.33) ve R² (+0.667) açısından en iyi sonucu TabPFN v2 + ham koordinatlar** (0.18 sn), **MAE (27.43) açısından en düşük hatayı ise CatBoost + ham koordinatlar** verdi.
3. **Mekânsal Kayma ve Conformal Kapsama:** Rastgele bölünmede %90 hedefini aşan Split Conformal kapsaması, yeni coğrafi bloklara geçildiğinde `TabPFN v2 + SatCLIP` için **%76.3**'e geriledi (bu düşüş coğrafi dağılım kaymasıyla tutarlıdır; kesin nedensel ayrım çoklu bölünme gerektirir).

### 1.3. Görseller (Colab çıktısı)

![Rastgele CV vs Mekânsal Blok CV — MAE](docs/img/leakage_bar.png)

*Mavi: rastgele bölünme, kırmızı: 35 km tamponlu mekânsal blok holdout. Rastgele bölünmede en düşük hatayı veren SatCLIP modları, mekânsal testte en çok bozulan modlar oluyor. (Ridge `satclip_only` çubuğu ölçeğin dışına taşıyor.)*

![TabPFN v2 mekânsal test hatası: ham koordinat vs SatCLIP](docs/img/error_map.png)

*Aynı renk ölçeğinde TabPFN v2 mekânsal test hataları. SatCLIP'li modelde en büyük hatalar (Gümüşhane, Bayburt) Doğu Karadeniz'in iç kesiminde toplanıyor.*

---

## Deney 2: Tedavi Deneyi — Türkiye Mekânsal Holdout'ta `L10` vs `L40` + Sızıntısız PCA

256 boyutlu SatCLIP vektörünü yalnızca eğitim kümesinde fit edilen `PCA (k = 4, 8, 16)` ile sıkıştırdığımızda (seçim sızıntısını önlemek için `cal_MAE` ile sıralı; öne çıkan satırlar):

| Embedding | `pca_k` | Model | `cal_MAE` | `test_MAE` | `test_R2` |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `L40` | 16 | TabPFN v2 | **17.508** | 45.545 | -0.020 |
| `L10` | 8 | Ridge | 22.307 | 34.573 | +0.338 |
| `L40` | 4 | CatBoost | 23.986 | 27.924 | +0.534 |
| `L10` | 4 | CatBoost | 25.213 | 27.554 | +0.546 |
| `L40` | 8 | CatBoost | 30.045 | **26.826** | **+0.682** |
| `L10` | 4 | Ridge | 45.599 | 29.449 | +0.508 |

**Bulgu:** Sızıntısız PCA, SatCLIP'teki çöküşü belirgin biçimde iyileştirdi (`CatBoost + L40 + PCA(8)`: `-0.748` → `+0.682 R²`; `Ridge + L10 + PCA(4)`: `-2.156` → `+0.508 R²`). Ancak `cal_MAE` sıralamasında 1. çıkan `L40 + PCA(16) + TabPFN v2` testte `-0.020 R²` verdi — bu da küçük mekânsal bloklarda kalibrasyon varyansının yüksek olduğunu dürüstçe gösteriyor.

---

## Deney 3: Büyük Kentsel Veri — California Housing (`n = 20.640`, 25 km Tamponlu Mekânsal Holdout)

`train = 11.766` (tamponda elenen `4.950`), `cal = 980`, `test = 2.944`. Adil kıyaslama için `Ridge`, `CatBoost` ve `TabPFN v2` aynı **2.048** eğitim satırıyla yarıştırıldı; ayrıca tam veri etkisini görmek için `catboost_full` (`11.766` satır) eklendi:

| Model | Özellik Modu | Eğitim Satırı | MAE | RMSE | R² | Süre (sn) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **TabPFN v2** | **`no_coords`** | 2.048 | **0.613** | 0.866 | 0.529 | **0.38** |
| **TabPFN v2** | **`satclip_plus_features`** | 2.048 | 0.616 | 0.883 | 0.511 | 5.67 |
| CatBoost (full) | `no_coords` | 11.766 | 0.618 | **0.864** | **0.531** | 1.40 |
| CatBoost | `satclip_plus_features` | 2.048 | 0.650 | 0.921 | 0.467 | 32.88 |
| TabPFN v2 | `raw_coords` | 2.048 | 0.656 | 0.892 | 0.501 | 0.41 |
| CatBoost (full) | `satclip_plus_features` | 11.766 | 0.658 | 0.911 | 0.478 | 37.09 |
| CatBoost (full) | `raw_coords` | 11.766 | 0.744 | 1.010 | 0.359 | 2.20 |
| CatBoost | `raw_coords` | 2.048 | 0.840 | 1.084 | 0.262 | 1.13 |
| Ridge | `satclip_only` | 2.048 | 1.685 | 2.087 | -1.736 | 0.19 |

**Kritik Mühendislik Bulguları:**
1. **SatCLIP, ham koordinatlara kıyasla ciddi kazanç sağladı:** Aynı model ailesinde `satclip_plus_features`, `raw_coords`'u `CatBoost (2.048)` üzerinde **+0.205 R²** (`0.262` → `0.467`), `CatBoost (full)` üzerinde **+0.119 R²** (`0.359` → `0.478`), `TabPFN v2` üzerinde ise **+0.010 R²** (`0.501` → `0.511`) ile geçti.
2. **Dürüst Baseline Gerçeği:** Güçlü sosyo-ekonomik tablo özellikleri (`MedInc`, `HouseAge` vb.) varken hiç görülmemiş yeni bölgelere genellemede **`TabPFN v2 (no_coords)`** yalnızca 2.048 satırla (`0.613 MAE`, `0.38 sn`) hem `raw_coords`'u hem 15 kat yavaş çalışan `satclip_plus_features`'ı geride bıraktı ve 5.7 kat fazla veriyle eğitilen `CatBoost (full)` ile başa baş kaldı.

---

## Hata Analizi: Model Nerede ve Neden Çuvalladı?

Türkiye mekânsal test bloklarında `TabPFN v2 + SatCLIP` modelinin en yüksek hata yaptığı 5 nokta:

| Bölge | Gerçek (kWh/m²) | Tahmin | Mutlak Hata | Rakım (m) | Yıllık Yağış (mm) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Gümüşhane** | 1725.9 | 1523.8 | **202.1** | 1191 | 498.3 |
| **Gümüşhane_1** | 1725.9 | 1538.7 | **187.2** | 1401 | 498.3 |
| **Bayburt** | 1801.0 | 1625.5 | **175.6** | 1558 | 522.1 |
| **Iğdır** | 1693.1 | 1825.4 | **132.3** | 858 | 474.9 |
| **Bayburt_1** | 1702.1 | 1581.8 | **120.3** | 2044 | 602.0 |

**Fiziksel/Coğrafi Sebep (Yağmur Gölgesi Etkisi):** SatCLIP, Gümüşhane ve Bayburt'u coğrafi yakınlık nedeniyle bulutlu ve yağışlı Doğu Karadeniz kıyısıyla (Trabzon/Rize — benzerlik `0.97`) grupladı ve güneş radyasyonunu `~1520–1625` olarak düşük tahmin etti. Oysa bu iller **Doğu Karadeniz dağ bariyerinin hemen arkasındaki yağmur gölgesinde** (1.200–2.044 m rakım, yalnızca `~498 mm` yağış) yer aldığı için gerçek radyasyon `~1725–1801 kWh/m²` seviyesindedir. Ham koordinat + tablo özellikleri bu mikro-iklim geçişini `~57.8 kWh/m²` maksimum hatayla çok daha iyi yakaladı.

---

## Hızlı Çalıştırma

### Seçenek A: Google Colab (Önerilen — Ücretsiz T4 GPU)
1. [notebooks/satclip_spatial_ml_colab.ipynb](notebooks/satclip_spatial_ml_colab.ipynb) dosyasını [Google Colab](https://colab.research.google.com/)'a yükleyin.
2. `Runtime -> Change runtime type -> T4 GPU` seçin ve `Run all` ile tüm deneyleri tekrarlayın.

### Seçenek B: Yerel Çalıştırma (Windows, PowerShell)
```powershell
.\scripts\setup_and_download.ps1   # .venv'i sıfırdan kurar (uv gerekir), testleri çalıştırır, verileri indirir
.\.venv\Scripts\python.exe scripts\run_benchmark.py --dataset turkey_climate --models ridge catboost tabpfn_v2
.\.venv\Scripts\streamlit.exe run app\streamlit_app.py
```

### Seçenek C: Yerel Çalıştırma (Linux / macOS)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pip install --no-deps git+https://github.com/microsoft/satclip.git
python scripts/download_data.py
python scripts/run_benchmark.py --dataset turkey_climate --models ridge catboost tabpfn_v2
streamlit run app/streamlit_app.py
```

## Testler

```bash
pip install numpy pandas scikit-learn pytest   # testler için ağır bağımlılıklar gerekmez
pytest -q
```

[`tests/test_splits_and_leakage.py`](tests/test_splits_and_leakage.py) şunları doğrular:
* `train` / `cal` / `test` indeksleri arasında kesişim yoktur.
* Tampon dışlama, eğitim noktalarını **hem `cal` hem `test`** kümesine `buffer_km`'den uzak tutar (bağımsız yoğun Haversine referansıyla kontrol edilir).
* BallTree en-yakın-mesafe sonuçları yoğun Haversine matrisiyle birebir eşleşir; İstanbul–Ankara mesafesi ~350 km çıkar.
* `fit_leakfree_pca` yalnızca eğitim verisinde fit edilir ve $p > n$ durumunda bileşen sayısını `n_train - 1` ile sınırlar.
* Split Conformal, değiştirilebilir (exchangeable) veride nominal %90 kapsamayı tutturur.

Aynı testler her push ve pull request'te [GitHub Actions](.github/workflows/ci.yml) üzerinde Python 3.11 ile çalışır.

## Proje Yapısı
```text
satclip-spatial-ml/
├── .github/workflows/ci.yml                 # pytest CI (Python 3.11, hafif bağımlılıklar)
├── configs/experiment.yaml                  # Kilitli deney protokolü
├── notebooks/satclip_spatial_ml_colab.ipynb # Tek tıkla T4 GPU Colab deney defteri
├── src/satclip_spatial/                     # Veri, BallTree tamponlu Spatial CV, SatCLIP, modeller, Conformal
├── scripts/                                 # Kurulum, veri indirme ve CLI benchmark betikleri
├── app/streamlit_app.py                     # 4 sekmeli interaktif harita ve hata analizi demosu
├── docs/ogretici_rehber.html                # 3 canlı simülasyonlu interaktif öğrenme rehberi
├── docs/linkedin_ve_mulakat_rehberi.md      # Bulguların özeti ve mülakat soruları
└── tests/test_splits_and_leakage.py         # Sızıntı, tampon mesafesi, PCA ve Conformal birim testleri
```

## Lisans

[MIT](LICENSE). SatCLIP ağırlıkları ve TabPFN v2 kendi lisanslarına tabidir; ayrıntılar için ilgili depolara bakın.
