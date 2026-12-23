"""Tüm analizi tek komutla yeniden üreten ana betik.

Kullanım:  python run_all.py            (veri yoksa önce indirir)
           python run_all.py --force-download
Adımlar: 00 indirme -> 01/02 EDA -> 03/04 ML modelleri -> 05 bonus DL ->
06 RS/ablasyon/istatistik -> 07 şekil ve tablolar. Ayrıntılı günlük:
outputs/run.log
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from common_utils import environment_info, save_json  # noqa: E402

STEPS = ["01_golub_eda.py", "02_gse7186_eda.py", "03_golub_models.py",
         "04_gse7186_models.py", "05_bonus_dl.py", "06_rs_ablations_stats.py",
         "07_figures_tables.py"]
RAW_FILES = ["data/raw/golub/actual.csv",
             "data/raw/golub/data_set_ALL_AML_train.csv",
             "data/raw/golub/data_set_ALL_AML_independent.csv",
             "data/raw/gse7186/GSE7186_series_matrix.txt.gz",
             "data/raw/gse7186/GPL4861_family.soft.gz"]


def run(script: str, *args: str) -> None:
    t0 = time.perf_counter()
    print(f"==> {script}", flush=True)
    subprocess.run([sys.executable, str(SRC / script), *args], cwd=SRC,
                   check=True)
    print(f"    tamam ({time.perf_counter() - t0:.0f} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    missing = [f for f in RAW_FILES if not (ROOT / f).exists()]
    if missing or args.force_download:
        run("00_download_data.py", *(["--force"] if args.force_download
                                     else []))
    save_json(environment_info(), ROOT / "outputs" / "environment_info.json")
    for s in STEPS:
        run(s)
    print("Tüm adımlar tamamlandı. Sonuçlar: outputs/")


if __name__ == "__main__":
    main()
