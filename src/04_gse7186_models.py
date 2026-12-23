"""GSE7186 modelleri: Protokol C (121 örnek; Protokol B ile birebir aynı
5x5 dış / 3-kat iç Nested Stratified CV ve aynı tohumlar).

Aynı 3 ML yöntemi + DT baseline, aynı çıktı şemasıyla outputs/gse7186/ altına.
Ön işleme: eğitim katında >%20 eksik prob eleme -> medyan imputasyon -> düşük
varyans filtresi -> z-skor (kırpma/log2 YOK; veri log-oran ölçeğinde).
"""
from __future__ import annotations

from common_utils import OUT, get_logger, load_gse7186
from ml_core import run_nested_cv

log = get_logger("04_gse7186_models")


def main() -> None:
    (OUT / "gse7186").mkdir(parents=True, exist_ok=True)
    X, y, sub = load_gse7186()
    log.info("GSE7186: X=%s, ALL=%d, AML=%d", X.shape, (y == 0).sum(), y.sum())
    run_nested_cv("gse7186", X, y, sub, log, protocol="C")


if __name__ == "__main__":
    main()
