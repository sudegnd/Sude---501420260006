"""Ham veri indirme betiği.

Golub (1999) verisi Kaggle'daki resmi "crawford/gene-expression" kümesinden
(kagglehub), GSE7186 Series Matrix ve GPL4861 platform tablosu ise NCBI GEO'dan
HTTPS ile girişsiz indirilir. Dosyalar zaten data/raw/ altındaysa tekrar
indirilmez (--force ile zorlanır). Her dosyanın URL, bayt ve SHA-256 bilgisi
outputs/data_manifest.json içine yazılır.

Kullanım:  python src/00_download_data.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GOLUB_DIR = RAW / "golub"
GSE_DIR = RAW / "gse7186"
MANIFEST = ROOT / "outputs" / "data_manifest.json"

KAGGLE_SLUG = "crawford/gene-expression"
GOLUB_FILES = ["actual.csv", "data_set_ALL_AML_train.csv",
               "data_set_ALL_AML_independent.csv"]
GEO_FILES = {
    "GSE7186_series_matrix.txt.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7186/matrix/"
        "GSE7186_series_matrix.txt.gz",
    "GPL4861_family.soft.gz":
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL4nnn/GPL4861/soft/"
        "GPL4861_family.soft.gz",
}


def sha256(path: Path) -> str:
    """Dosyanın SHA-256 özetini akış halinde hesaplar (bütünlük kanıtı)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_golub(force: bool) -> None:
    """Golub CSV'lerini kagglehub ile indirip data/raw/golub/ altına kopyalar."""
    GOLUB_DIR.mkdir(parents=True, exist_ok=True)
    if not force and all((GOLUB_DIR / f).exists() for f in GOLUB_FILES):
        print("[golub] dosyalar mevcut, indirme atlandı")
        return
    try:
        import kagglehub
        cache = Path(kagglehub.dataset_download(KAGGLE_SLUG,
                                                force_download=force))
    except Exception as exc:  # kimlik doğrulama veya ağ hatası
        print(f"[golub] Kaggle indirmesi başarısız: {exc}")
        print("Kaggle API token kurulumu:\n"
              "  1) https://www.kaggle.com/settings -> 'Create New Token'\n"
              "  2) İnen kaggle.json dosyasını ~/.kaggle/kaggle.json "
              "(Windows: %USERPROFILE%\\.kaggle\\kaggle.json) konumuna koyun\n"
              "     veya KAGGLE_USERNAME ve KAGGLE_KEY ortam değişkenlerini "
              "tanımlayın\n"
              "  3) Betiği yeniden çalıştırın: python src/00_download_data.py")
        sys.exit(1)
    for name in GOLUB_FILES:
        src = next(cache.rglob(name))
        shutil.copy2(src, GOLUB_DIR / name)
    print("[golub] indirildi ->", GOLUB_DIR)


def download_geo(force: bool) -> None:
    """GSE7186 Series Matrix ve GPL4861 SOFT dosyasını NCBI'dan indirir."""
    GSE_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in GEO_FILES.items():
        dst = GSE_DIR / name
        if dst.exists() and not force:
            print(f"[geo] {name} mevcut, indirme atlandı")
            continue
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with dst.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        print(f"[geo] indirildi -> {dst.name}")


def write_manifest() -> None:
    """İndirilen her dosya için URL, bayt ve SHA-256 kaydı oluşturur."""
    entries = []
    for name in GOLUB_FILES:
        p = GOLUB_DIR / name
        entries.append({"file": f"data/raw/golub/{name}",
                        "url": f"https://www.kaggle.com/datasets/{KAGGLE_SLUG}",
                        "bytes": p.stat().st_size, "sha256": sha256(p)})
    for name, url in GEO_FILES.items():
        p = GSE_DIR / name
        entries.append({"file": f"data/raw/gse7186/{name}", "url": url,
                        "bytes": p.stat().st_size, "sha256": sha256(p)})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print("[manifest] yazıldı ->", MANIFEST.relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="dosyalar mevcut olsa da yeniden indir")
    args = parser.parse_args()
    download_golub(args.force)
    download_geo(args.force)
    write_manifest()


if __name__ == "__main__":
    main()
