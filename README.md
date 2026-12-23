# Mikrodizi Gen İfadesi Verilerinden ALL/AML Alt Tip Sınıflandırması

Golub ve ark. (1999) verisi (ana) ve GSE7186 (Andersson ve ark., 2007; benzer açık
kaynak veri seti) üzerinde **sızıntısız ön işleme**, **Nested Stratified CV**,
3 ML yöntemi (LR-Elastic Net/L1, SVM, Random Forest), yönergedeki karar ağacı
referansı ve **bonus B1** PyTorch MLP karşılaştırması. Etiketler: ALL = 0, AML = 1.

> Ham veri depoda yoktur; Drive/zip kullanılmaz. Veriler resmi kaynaklardan
> (Kaggle + NCBI GEO) betikle indirilir.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Test edilen ortam: Python 3.14.5, CPU (CUDA yoksa PyTorch otomatik CPU kullanır).
Ayrıntılı sürüm/donanım bilgisi: `outputs/environment_info.json`.

## Veri indirme (otomatik)

```bash
python src/00_download_data.py          # mevcutsa atlar; --force ile yeniden indirir
```

* **Golub**: Kaggle `crawford/gene-expression` (kagglehub) → `data/raw/golub/`
  (`actual.csv`, `data_set_ALL_AML_train.csv`, `data_set_ALL_AML_independent.csv`).
  Kaggle kimlik doğrulaması istenirse: <https://www.kaggle.com/settings> →
  *Create New Token* → `kaggle.json` dosyasını `~/.kaggle/` (Windows:
  `%USERPROFILE%\.kaggle\`) altına koyun veya `KAGGLE_USERNAME` / `KAGGLE_KEY`
  ortam değişkenlerini tanımlayın.
* **GSE7186**: NCBI GEO Series Matrix + GPL4861 platform SOFT dosyası, HTTPS ile
  girişsiz → `data/raw/gse7186/`.
* Her dosyanın URL, bayt ve SHA-256 değeri `outputs/data_manifest.json`'a yazılır.

## Tek komutla yeniden üretim

```bash
python run_all.py
```

Veri eksikse önce indirir, ardından 01–07 adımlarını sırayla çalıştırır
(12 çekirdekli CPU'da yaklaşık 50–60 dk). Sabit tohumlar:
`SEEDS = [42, 123, 456, 789, 2026]`. Ayrıntılı günlük `outputs/run.log`.

## Doğrulama protokolleri

| Protokol | Veri | Kurulum |
|---|---|---|
| A | Golub 38/34 | Ayar yalnız 38 eğitimde (3-kat iç CV); 34 test yalnız 1 kez |
| B | Golub 72 | 5 tekrar × 5 kat dış Nested Stratified CV, 3-kat iç ayar (balanced_accuracy) |
| C | GSE7186 121 | B ile birebir aynı dış/iç kurulum ve tohumlar |

Dış kat indeksleri `outputs/<veri>/outer_folds.json` dosyasına kaydedilir ve tüm
modeller (MLP dahil) aynı katları kullanır.

## Depo dosya haritası

```
.
├── run_all.py                    # tek komutla tüm analiz
├── requirements.txt              # sabit paket sürümleri
├── setup.cfg                     # PEP 8 denetim ayarı (max-line-length=90)
├── .gitignore                    # ham veri, ders PDF'leri, run.log hariç
├── src/
│   ├── 00_download_data.py       # Kaggle + GEO indirme, SHA-256 manifest
│   ├── common_utils.py           # sabitler, yükleyiciler, sızıntısız ön işleme,
│   │                             # dış katlar, metrikler ve %95 Gİ
│   ├── ml_core.py                # modeller, arama uzayları, Nested CV yürütücü
│   ├── 01_golub_eda.py           # Golub EDA -> outputs/golub/eda_summary.json
│   ├── 02_gse7186_eda.py         # GSE7186 EDA -> outputs/gse7186/eda_summary.json
│   ├── 03_golub_models.py        # Protokol A + B (DT, LR-EN, SVM, RF)
│   ├── 04_gse7186_models.py      # Protokol C (aynı modeller)
│   ├── 05_bonus_dl.py            # B1: PyTorch MLP (A + B + C), loss eğrileri
│   ├── 06_rs_ablations_stats.py  # RS1, RS2, Friedman/Wilcoxon/Holm, ablasyonlar,
│   │                             # yorumlanabilirlik, hata analizi
│   └── 07_figures_tables.py      # 15 şekil, LaTeX/CSV tablolar, results_summary.json
└── outputs/
    ├── golub/ gse7186/ bonus_dl/ analysis/   # ham sonuç dosyaları (CSV/JSON)
    ├── figures/                  # fig01–fig15 (PNG 300 DPI + PDF), sekil_yorumlari.md
    ├── tables/                   # CSV + IEEE LaTeX (booktabs) tablolar
    ├── results_summary.json      # rapordaki tüm sayıların tek kaynağı
    ├── data_manifest.json        # indirilen dosyaların SHA-256 kayıtları
    ├── environment_info.json     # sürüm ve donanım bilgisi
    └── video_kod_rehberi.md      # videoda gösterilecek kritik satırlar (Ek B)
```

## Önemli notlar ve sınırlılıklar

* GSE7186 GEO'da yazarlarca normalize edilmiş **log2 oran** ölçeğindedir; bu nedenle
  ona [20, 16000] kırpma ve log2 uygulanmaz. GEO'daki normalizasyon CV dışında
  yapılmıştır (kaçınılmaz sınırlılık).
* GPL4861 anotasyonunda gen sembolü/Entrez sütunu yoktur (yalnız IMAGE klon ID);
  bu yüzden Golub ile ortak gen eşlemesi yapılmamış, veri setleri ayrı analiz
  edilmiştir.
* 6 normal kemik iliği örneği (lösemi alt tipi olmadığı için) GSE7186'dan çıkarılmıştır.
* Tekrarlı CV katları bağımsız değildir; %95 Gİ ve Wilcoxon p-değerleri iyimserdir.
  Tamamlayıcı olarak Nadeau–Bengio düzeltmeli t-testi raporlanmıştır.
