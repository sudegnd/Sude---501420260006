"""Ortak yardımcılar: sabitler, veri yükleyicileri, sızıntısız ön işleme
dönüştürücüleri, ortak dış CV katları ve metrik / güven aralığı fonksiyonları.

Tüm betikler (01-07) bu modülü kullanır; böylece aynı tohumlar, aynı dış katlar
ve aynı metrik tanımları her modelde birebir paylaşılır.
Problem: ALL vs. AML alt tip sınıflandırması (etiket: ALL=0, AML=1).
"""
from __future__ import annotations

import gzip
import json
import logging
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ----------------------------------------------------------------------------
# Sabitler ve yollar (mutlak yol yok: depo köküne göre göreli)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
SEEDS = [42, 123, 456, 789, 2026]
N_OUTER, N_INNER = 5, 3
CLIP_LO, CLIP_HI = 20.0, 16000.0
MAX_MISSING = 0.20          # GSE7186: eğitim katında >%20 eksik prob elenir
VAR_DROP_Q = 0.25           # eğitim katında en düşük varyanslı %25 gen elenir
LABELS = {"ALL": 0, "AML": 1}

warnings.filterwarnings("ignore", category=UserWarning,
                        module="sklearn.feature_selection")


def get_logger(name: str) -> logging.Logger:
    """Ekrana kısa, outputs/run.log dosyasına ayrıntılı günlük yazan logger."""
    OUT.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(OUT / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(obj, path: Path) -> None:
    """NumPy türlerini de destekleyen JSON yazıcı."""
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=conv), encoding="utf-8")


# ----------------------------------------------------------------------------
# Golub yükleyici
# ----------------------------------------------------------------------------
def _golub_matrix(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Gen x örnek CSV'yi örnek x gen matrisine çevirir; call sütunlarını ayırır."""
    df = pd.read_csv(path)
    probes = df["Gene Accession Number"].astype(str)
    desc = pd.Series(df["Gene Description"].values, index=probes, name="desc")
    # KRİTİK BLOK 2a: "call" / "call.N" sütunları P/A/M kalite çağrılarıdır,
    # sayısal öznitelik değildir -> modele girmez (yalnız EDA'da kullanılır).
    patient_cols = [c for c in df.columns if re.fullmatch(r"\d+", str(c))]
    call_cols = [c for c in df.columns if str(c).startswith("call")]
    assert len(patient_cols) == len(call_cols), "her hastanın bir call sütunu olmalı"
    expr = df[patient_cols].T
    expr.columns = probes
    expr.index = expr.index.astype(int)
    # call sütunu, kendisinden hemen önceki hasta sütununa aittir
    calls = {}
    cols = list(df.columns)
    for c in call_cols:
        owner = cols[cols.index(c) - 1]
        calls[int(owner)] = df[c].values
    calls = pd.DataFrame(calls, index=probes).T.loc[expr.index]
    return expr.astype(float), calls, desc


def load_golub(drop_affx: bool = True, return_calls: bool = False):
    """Golub verisini yükler ve hasta ID üzerinden etiket eşler.

    Döndürür: X (72 x p, index=hasta no), y (0/1), split ('train'/'test'),
    desc (prob -> gen açıklaması) [, calls].
    """
    d = RAW / "golub"
    xtr, ctr, desc = _golub_matrix(d / "data_set_ALL_AML_train.csv")
    xte, cte, _ = _golub_matrix(d / "data_set_ALL_AML_independent.csv")
    actual = pd.read_csv(d / "actual.csv")

    # KRİTİK BLOK 1: CSV'lerde hasta sütunları karışık sıradadır
    # (ör. 39, 40, 42, 47, ...). Etiket KONUMA göre değil HASTA ID'sine göre
    # eşlenir ve aşağıdaki assert'lerle doğrulanır.
    assert actual["patient"].is_unique, "actual.csv'de yinelenen hasta var"
    assert set(xtr.index).isdisjoint(xte.index), "eğitim/test çakışması var"
    X = pd.concat([xtr, xte]).sort_index()
    calls = pd.concat([ctr, cte]).loc[X.index]
    lab = actual.set_index("patient")["cancer"]
    assert set(X.index) == set(lab.index), "etiketsiz veya fazladan hasta var"
    y = lab.loc[X.index].map(LABELS)
    assert y.notna().all()
    split = pd.Series(np.where(X.index.isin(xtr.index), "train", "test"),
                      index=X.index, name="split")
    assert X.shape == (72, 7129), X.shape
    assert (split == "train").sum() == 38 and (split == "test").sum() == 34
    assert y.sum() == 25 and (y == 0).sum() == 47
    assert y[split == "train"].sum() == 11 and y[split == "test"].sum() == 14
    assert list(xtr.columns) == list(xte.columns), "prob sırası farklı"

    if drop_affx:
        # KRİTİK BLOK 2b: AFFX* Affymetrix kontrol problarıdır (hibridizasyon /
        # spike-in kontrolleri), biyolojik gen değildir -> çıkarılır.
        keep = ~X.columns.str.startswith("AFFX")
        X, calls = X.loc[:, keep], calls.loc[:, keep]
    y.name = "y"
    out = (X, y, split, desc.loc[X.columns])
    return out + (calls,) if return_calls else out


# ----------------------------------------------------------------------------
# GSE7186 yükleyici
# ----------------------------------------------------------------------------
def load_gpl4861() -> pd.DataFrame:
    """GPL4861 platform tablosunu SOFT dosyasından akış halinde okur."""
    rows, inside, header = [], False, None
    path = RAW / "gse7186" / "GPL4861_family.soft.gz"
    with gzip.open(path, "rt", encoding="latin-1") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                inside = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if inside:
                parts = line.rstrip("\n").split("\t")
                if header is None:
                    header = parts
                else:
                    rows.append(parts)
    gpl = pd.DataFrame(rows, columns=header)
    gpl["ID"] = gpl["ID"].astype(str)
    return gpl.set_index("ID")


def load_gse7186(drop_controls: bool = True, return_meta: bool = False):
    """GSE7186 Series Matrix'i yükler; normal kemik iliği örneklerini çıkarır.

    Döndürür: X (121 x p, index=GSM), y (ALL=0, AML=1), subtype (B-ALL/T-ALL/AML)
    [, meta sözlüğü].
    """
    path = RAW / "gse7186" / "GSE7186_series_matrix.txt.gz"
    with gzip.open(path, "rt", encoding="latin-1") as f:
        lines = f.read().splitlines()
    meta = {}
    for ln in lines:
        if ln.startswith("!Sample_"):
            key = ln.split("\t")[0]
            meta.setdefault(key, [v.strip('"') for v in ln.split("\t")[1:]])
    start = next(i for i, ln in enumerate(lines)
                 if ln.startswith("!series_matrix_table_begin"))
    end = next(i for i, ln in enumerate(lines)
               if ln.startswith("!series_matrix_table_end"))
    from io import StringIO
    tab = pd.read_csv(StringIO("\n".join(lines[start + 1:end])), sep="\t",
                      index_col=0)
    tab.index = tab.index.astype(str)
    X_all = tab.T.astype(float)
    gsm = meta["!Sample_geo_accession"]
    titles = pd.Series(meta["!Sample_title"], index=gsm)
    assert list(X_all.index) == gsm, "örnek sırası metadata ile uyumsuz"

    # KRİTİK BLOK 2c: Alt tip etiketi ham metadata başlığından türetilir.
    # "Normal Bone Marrow" (6 sağlıklı kontrol) lösemi alt tipi olmadığı için
    # ALL vs. AML görevinden ÇIKARILIR. B-lineage ALL + T-cell ALL -> ALL (0).
    def subtype(t: str) -> str:
        if t.startswith("B-lineage ALL"):
            return "B-ALL"
        if t.startswith("T-cell ALL"):
            return "T-ALL"
        if t.startswith("AML"):
            return "AML"
        if t.startswith("Normal Bone Marrow"):
            return "NBM"
        raise ValueError(f"tanımsız örnek başlığı: {t}")
    sub_all = titles.map(subtype)
    n_nbm = int((sub_all == "NBM").sum())
    assert n_nbm == 6, n_nbm
    keep = sub_all != "NBM"
    X, sub = X_all.loc[keep], sub_all.loc[keep]
    assert sub.value_counts().to_dict() == {"B-ALL": 87, "AML": 23, "T-ALL": 11}
    y = (sub == "AML").astype(int).rename("y")
    assert X.shape[0] == 121 and y.sum() == 23

    n_probes_raw = X.shape[1]
    n_ctrl = 0
    if drop_controls:
        # Platformdaki kontrol spotları (landing light, B-actin vb.;
        # TYPE != cDNA_clone) biyolojik klon değildir -> çıkarılır.
        gpl = load_gpl4861()
        types = gpl["TYPE"].reindex(X.columns)
        is_clone = (types == "cDNA_clone").values
        n_ctrl = int((~is_clone).sum())
        X = X.loc[:, is_clone]
    # NOT: Veri GEO'da zaten normalize log2 oran (Cy5/Cy3) ölçeğindedir; bu
    # normalizasyon CV dışında, yazarlar tarafından yapılmıştır (sınırlılık).
    if return_meta:
        return X, y, sub, {"n_probes_raw": n_probes_raw,
                           "n_control_spots_removed": n_ctrl,
                           "n_normal_bm_removed": n_nbm,
                           "titles": titles}
    return X, y, sub


def load_dataset(name: str):
    """'golub' veya 'gse7186' için (X, y, grup bilgisi) döndürür."""
    if name == "golub":
        X, y, split, _ = load_golub()
        return X, y, split
    X, y, sub = load_gse7186()
    return X, y, sub


# ----------------------------------------------------------------------------
# Sızıntısız ön işleme dönüştürücüleri (hepsi yalnız eğitim katında fit edilir)
# ----------------------------------------------------------------------------
def _inf_to_nan(X):
    X = np.asarray(X, dtype=float).copy()
    X[~np.isfinite(X)] = np.nan
    return X


def _clip_log2(X):
    """Durumsuz dönüşüm: [20, 16000] kırpma + log2 (yalnız Golub ham sinyali)."""
    return np.log2(np.clip(np.asarray(X, dtype=float), CLIP_LO, CLIP_HI))


class MissingRateFilter(BaseEstimator, TransformerMixin):
    """Eğitim katında eksik oranı max_missing'i aşan probları eler."""

    def __init__(self, max_missing: float = MAX_MISSING):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_ = np.isnan(X).mean(axis=0) <= self.max_missing
        # tamamen boş sütunlar imputasyonu bozmasın
        self.keep_ &= ~np.all(np.isnan(X), axis=0)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_support(self):
        return self.keep_


class VarianceQuantileFilter(BaseEstimator, TransformerMixin):
    """Eğitim katı varyansının alt q diliminde kalan genleri eler.

    Etiket kullanmaz; eşik yalnız eğitim katındaki varyanslardan hesaplanır.
    """

    def __init__(self, q: float = VAR_DROP_Q):
        self.q = q

    def fit(self, X, y=None):
        v = np.nanvar(np.asarray(X, dtype=float), axis=0)
        thr = np.quantile(v, self.q) if self.q > 0 else -np.inf
        self.keep_ = (v > thr) & (v > 1e-12)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_support(self):
        return self.keep_


class ExpressionFilter(BaseEstimator, TransformerMixin):
    """Golub ek filtre (ablasyon): log2 ölçekte eğitim örneklerinin en az
    min_frac kadarında log2(100) eşiğini aşmayan ("ifade edilmeyen") genleri
    eler. Etiket kullanmaz."""

    def __init__(self, thr: float = np.log2(100), min_frac: float = 0.2):
        self.thr, self.min_frac = thr, min_frac

    def fit(self, X, y=None):
        self.keep_ = (np.asarray(X) > self.thr).mean(axis=0) >= self.min_frac
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_support(self):
        return self.keep_


def make_imputer(kind: str = "median"):
    """Ablasyon için ortalama / medyan / KNN imputasyonu."""
    if kind == "knn":
        return KNNImputer(n_neighbors=5)
    return SimpleImputer(strategy=kind, keep_empty_features=False)


def preprocessing_steps(dataset: str, *, clip_log: bool = True,
                        var_filter: bool = True, expr_filter: bool = False,
                        scale: bool = True, impute: str = "median") -> list:
    """Veri setine özgü sızıntısız ön işleme adımlarını döndürür.

    KRİTİK BLOK 3: sonvize.pdf'deki tüm veri düzenleme kararları (INF/NaN
    kontrolü, imputasyon, kırpma+log2, düşük varyans filtresi, z-skor) bir
    sklearn Pipeline'ının adımlarıdır. Pipeline.fit() yalnız EĞİTİM katında
    çağrıldığı için medyanlar, varyans eşikleri ve ölçekleme istatistikleri
    test katını hiç görmez; test katına yalnız transform() uygulanır.
    """
    steps = [("inf2nan", FunctionTransformer(_inf_to_nan,
                                             feature_names_out="one-to-one"))]
    if dataset == "golub":
        steps.append(("impute", make_imputer(impute)))
        if clip_log:
            # Golub ham Affymetrix sinyalidir: negatif/çok düşük değerler arka
            # plan düzeltmesi artefaktıdır -> [20,16000] kırpma + log2.
            steps.append(("clip_log2", FunctionTransformer(_clip_log2)))
        if expr_filter:
            steps.append(("expr_filter", ExpressionFilter()))
    else:
        # KRİTİK BLOK 2d: GSE7186 zaten log2 ORAN ölçeğindedir (negatif değer
        # doğaldır, 0 = referansla eşit ifade). [20,16000] kırpma ve log2
        # bu veriyi yok eder -> KESİNLİKLE uygulanmaz. Bunun yerine eksik
        # oranı yüksek problar eğitim katında elenir, kalanlar impute edilir.
        steps.append(("missing_filter", MissingRateFilter()))
        steps.append(("impute", make_imputer(impute)))
    if var_filter:
        steps.append(("var_filter", VarianceQuantileFilter()))
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def make_pipeline(dataset: str, clf, k: int | None = 50, **prep) -> Pipeline:
    """Ön işleme + (isteğe bağlı) SelectKBest(f_classif) + sınıflandırıcı."""
    steps = preprocessing_steps(dataset, **prep)
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def selected_feature_mask(pipe: Pipeline, n_features: int) -> np.ndarray:
    """Fit edilmiş pipeline'da, girdi sütunlarından hangilerinin
    sınıflandırıcıya ulaştığını (maske zinciri ile) bulur."""
    idx = np.arange(n_features)
    for name, step in pipe.steps[:-1]:
        if hasattr(step, "get_support"):
            idx = idx[step.get_support()]
        elif isinstance(step, SimpleImputer):
            # keep_empty_features=False: tamamen boş sütunlar düşer
            stats_ = step.statistics_
            if len(stats_) == len(idx):
                idx = idx[~np.isnan(stats_)]
    mask = np.zeros(n_features, bool)
    mask[idx] = True
    return mask


# ----------------------------------------------------------------------------
# Ortak dış CV katları
# ----------------------------------------------------------------------------
def outer_folds(y: pd.Series, dataset: str, save: bool = True) -> list[dict]:
    """5 tekrar x 5 kat Stratified dış katları üretir ve diske kaydeder.

    KRİTİK BLOK 4: Dış döngü yansız değerlendirme içindir; her tekrarın tohumu
    SEEDS'ten gelir. Aynı katlar (aynı indeksler) LR, SVM, RF, DT ve MLP için
    birebir kullanılır -> eşleştirilmiş istatistiksel testler geçerli olur.
    """
    folds = []
    yv = np.asarray(y)
    for r, seed in enumerate(SEEDS):
        skf = StratifiedKFold(N_OUTER, shuffle=True, random_state=seed)
        for f, (tr, te) in enumerate(skf.split(np.zeros(len(yv)), yv)):
            folds.append({"repeat": r, "seed": seed, "fold": f,
                          "train_idx": tr.tolist(), "test_idx": te.tolist()})
    if save:
        path = OUT / dataset / "outer_folds.json"
        if path.exists():
            # Daha önce kaydedilmiş katlarla birebir aynı olmalı
            old = json.loads(path.read_text(encoding="utf-8"))
            assert old["folds"] == folds, "dış katlar değişti!"
        save_json({"dataset": dataset, "ids": [str(i) for i in y.index],
                   "folds": folds}, path)
    return folds


def inner_cv(seed: int) -> StratifiedKFold:
    """İç döngü: hiperparametre ayarı için 3-kat Stratified K-Fold."""
    return StratifiedKFold(N_INNER, shuffle=True, random_state=seed)


# ----------------------------------------------------------------------------
# Metrikler ve güven aralıkları
# ----------------------------------------------------------------------------
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall",
           "specificity", "f1", "roc_auc", "pr_auc"]
METRIC_TR = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced Acc.",
             "precision": "Precision", "recall": "Recall (Sens.)",
             "specificity": "Specificity", "f1": "F1",
             "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def compute_metrics(y_true, y_pred, y_score) -> dict:
    """Zorunlu metriklerin tamamını ve karışıklık matrisini hesaplar.
    Pozitif sınıf = AML (1)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score)
        if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": average_precision_score(y_true, y_score)
        if len(np.unique(y_true)) == 2 else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return {k: float(v) for k, v in out.items()}


def ci95_t(values) -> tuple[float, float, float, float]:
    """Kat skorlarından ort., std ve t-dağılımlı %95 Gİ.

    Uyarı: tekrarlı CV katları bağımsız değildir (eğitim kümeleri örtüşür);
    bu Gİ iyimserdir ve betimsel amaçla verilir.
    """
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    m, s = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * s / np.sqrt(len(v))
    return float(m), float(s), float(m - h), float(m + h)


def bootstrap_ci(y_true, y_pred, y_score, n_boot: int = 2000,
                 seed: int = 42) -> dict:
    """Tek bağımsız test (Protokol A) için yüzdelik bootstrap %95 Gİ."""
    rng = np.random.default_rng(seed)
    y_true, y_pred, y_score = map(np.asarray, (y_true, y_pred, y_score))
    res = {m: [] for m in METRICS}
    n = len(y_true)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y_true[i])) < 2:
            continue
        mm = compute_metrics(y_true[i], y_pred[i], y_score[i])
        for m in METRICS:
            res[m].append(mm[m])
    return {m: (float(np.nanpercentile(v, 2.5)),
                float(np.nanpercentile(v, 97.5))) for m, v in res.items()}


def summarize_folds(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Kat bazlı metrik tablosunu ort ± std ve %95 Gİ'ye özetler."""
    rows = []
    for key, g in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        for m in METRICS:
            mu, sd, lo, hi = ci95_t(g[m])
            row.update({f"{m}_mean": mu, f"{m}_std": sd,
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        for c in ["tn", "fp", "fn", "tp"]:
            row[c] = int(g[c].sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# EDA yardımcıları (01 ve 02 betikleri ortak kullanır)
# ----------------------------------------------------------------------------
def describe_values(values) -> dict:
    """Düzleştirilmiş değerler için ort., std, medyan, çarpıklık, basıklık."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    return {"n_values": int(v.size), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)), "median": float(np.median(v)),
            "min": float(v.min()), "max": float(v.max()),
            "skewness": float(stats.skew(v)),
            "kurtosis": float(stats.kurtosis(v))}


def iqr_outliers(values, k: float = 3.0) -> int:
    """Gen bazında k*IQR dışında kalan değer sayısı."""
    X = np.asarray(values, dtype=float)
    q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    return int(np.nansum((X < q1 - k * iqr) | (X > q3 + k * iqr)))


def discriminative_genes(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Welch t, Mann-Whitney U, BH-FDR, Cohen d ve SNR (Golub 1999) tablosu.

    UYARI: Tüm örnekler ve etiketler kullanıldığı için yalnız KEŞİF amaçlıdır;
    bu gen listesi hiçbir modele aktarılmaz (sızıntı olurdu).
    """
    from statsmodels.stats.multitest import multipletests
    # Sabit genler (ör. kırpma sonrası tüm örneklerde 16000 tavanında) test
    # edilemez; kayan nokta hatası sahte büyük |t| üretmesin diye çıkarılır.
    X = X.loc[:, X.var(axis=0, skipna=True) > 1e-8]
    a, b = X[y == 1].values, X[y == 0].values
    with warnings.catch_warnings():
        # tabanda sabit (log2 20) genlerde varyans ~0 -> hassasiyet uyarısı
        warnings.simplefilter("ignore", RuntimeWarning)
        t, p = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        u_p = stats.mannwhitneyu(a, b, axis=0, nan_policy="omit").pvalue
    ma, mb = np.nanmean(a, 0), np.nanmean(b, 0)
    sa, sb = np.nanstd(a, 0, ddof=1), np.nanstd(b, 0, ddof=1)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * sa ** 2 + (nb - 1) * sb ** 2) / (na + nb - 2))
    df = pd.DataFrame({"probe": X.columns, "delta_AML_minus_ALL": ma - mb,
                       "t": np.asarray(t), "p_welch": np.asarray(p),
                       "p_mwu": np.asarray(u_p),
                       "cohen_d": (ma - mb) / sp,
                       "snr": (ma - mb) / (sa + sb)})
    df = df.dropna(subset=["t"])
    df["fdr_welch"] = multipletests(df["p_welch"], method="fdr_bh")[1]
    df["fdr_mwu"] = multipletests(df["p_mwu"], method="fdr_bh")[1]
    df["abs_t"] = df["t"].abs()
    return df.sort_values("abs_t", ascending=False).reset_index(drop=True)


def embeddings(Z: np.ndarray, y, seed: int = 42,
               perplexities=(5, 15, 30)) -> tuple[pd.DataFrame, dict]:
    """z-skorlu matris için PCA ve t-SNE (girdi: ilk 50 PC) gömmeleri."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    pca = PCA(n_components=min(50, Z.shape[0] - 1), random_state=seed)
    P = pca.fit_transform(Z)
    emb = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1]})
    info = {"pca_explained_variance_ratio":
            pca.explained_variance_ratio_[:10].tolist(),
            "pca_cum_var_10": float(pca.explained_variance_ratio_[:10].sum()),
            "silhouette_pca2_class": float(silhouette_score(P[:, :2], y))}
    for perp in perplexities:
        T = TSNE(2, perplexity=perp, random_state=seed,
                 init="pca").fit_transform(P)
        emb[f"tsne{perp}_1"], emb[f"tsne{perp}_2"] = T[:, 0], T[:, 1]
        info[f"silhouette_tsne_perp{perp}"] = float(silhouette_score(T, y))
    return emb, info


def environment_info() -> dict:
    """Kütüphane sürümleri ve donanım bilgisi (tekrarlanabilirlik)."""
    import importlib
    import os
    import platform
    mods = ["kagglehub", "requests", "numpy", "pandas", "scipy", "sklearn",
            "statsmodels", "matplotlib", "seaborn", "joblib", "imblearn",
            "optuna", "shap", "torch"]
    vers = {}
    for m in mods:
        try:
            vers[m] = importlib.import_module(m).__version__
        except Exception:
            vers[m] = None
    info = {"python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "packages": vers, "seeds": SEEDS}
    try:
        import torch
        info["torch_cuda"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch_cuda"] = False
    return info
