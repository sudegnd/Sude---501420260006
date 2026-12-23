"""Golub modelleri: Protokol A (38/34 sabit bölme) + Protokol B (72 örnek,
5x5 dış Nested Stratified CV, 3-kat iç ayar).

Modeller: DT baseline (yönerge referansı), LR (L1/Elastic Net), SVM (linear /
RBF), RF. Çıktılar outputs/golub/ altına yazılır (metrikler, tahminler,
olasılıklar/skorlar, seçilen hiperparametreler, iç CV sonuçları, süreler).
"""
from __future__ import annotations

from common_utils import OUT, get_logger, load_golub
from ml_core import run_nested_cv, run_protocol_A

log = get_logger("03_golub_models")


def main() -> None:
    (OUT / "golub").mkdir(parents=True, exist_ok=True)
    X, y, split, _ = load_golub(drop_affx=True)
    log.info("Golub: X=%s, ALL=%d, AML=%d", X.shape, (y == 0).sum(), y.sum())
    run_protocol_A(X, y, split, log)
    run_nested_cv("golub", X, y, split, log, protocol="B")


if __name__ == "__main__":
    main()
