"""Araştırma soruları (RS1, RS2), ablasyonlar, istatistiksel testler,
yorumlanabilirlik ve hata analizi.

* Metrikler: tüm modeller x tüm protokoller (CV: ort ± std, %95 Gİ).
* İstatistik: aynı 25 dış katta Friedman + ikili Wilcoxon (Holm-Bonferroni),
  eşleştirilmiş rank-biserial etki büyüklüğü ve Nadeau-Bengio düzeltmeli t.
* RS1: öznitelik seçimini tüm veride yapmak (sızıntı) başarımı şişirir mi?
  Aynı model/k/katlarla sızıntılı vs sızıntısız + rastgele etiket kontrolü.
* RS2: Golub ve GSE7186'da yöntem sıralaması (Spearman / Kendall).
* Ablasyonlar: k taraması ve ön işleme seçenekleri (sabit hiperparametre).
* Yorumlanabilirlik: L1/EN katsayıları, kat dışı permütasyon önemi,
  seçim sıklığı, Jaccard kararlılığı, klasik Golub genleriyle örtüşme.
Çıktı: outputs/analysis/
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from joblib import Parallel, delayed
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

from common_utils import (METRICS, OUT, compute_metrics, get_logger,
                          load_golub, load_gse7186, outer_folds,
                          preprocessing_steps, save_json, summarize_folds)

log = get_logger("06_rs_ablations_stats")
DST = OUT / "analysis"
K_SWEEP = [10, 20, 50, 100, 250, 500, 1000]
MODELS_ALL = ["DT_baseline", "LR_EN", "SVM", "RF", "MLP"]
# sonvize.pdf Tablo V ve metninde vurgulanan klasik Golub genleri
CLASSIC_PROBES = ["U46499_at", "M27891_at", "M31523_at", "M23197_at",
                  "M84526_at", "X95735_at", "L09209_s_at", "Z49194_at",
                  "M11722_at", "D88422_at"]
CLASSIC_KEYWORDS = ["CD33", "MYELOPEROXIDASE", "ZYXIN", "AZUROCIDIN",
                    "CYSTATIN A", "LYN ", "CD19", "TCL1", "TERMINAL TRANSFERASE",
                    "BLK ", "RAG1", "MB-1", "CST3", "CYSTATIN C", "TCF3", "E2A"]


# ----------------------------------------------------------------------------
# Sonuçların toplanması
# ----------------------------------------------------------------------------
def load_fold_metrics(dataset: str, protocol: str) -> pd.DataFrame:
    ml = pd.read_csv(OUT / dataset / f"prot{protocol}_fold_metrics.csv")
    dl = pd.read_csv(OUT / "bonus_dl" / f"{dataset}_prot{protocol}_fold_metrics.csv")
    df = pd.concat([ml, dl], ignore_index=True)
    assert (df.groupby("model").size() == 25).all()
    return df


def load_predictions(dataset: str, protocol: str) -> pd.DataFrame:
    ml = pd.read_csv(OUT / dataset / f"prot{protocol}_predictions.csv")
    dl = pd.read_csv(OUT / "bonus_dl" / f"{dataset}_prot{protocol}_predictions.csv")
    return pd.concat([ml, dl], ignore_index=True)


# ----------------------------------------------------------------------------
# İstatistiksel testler
# ----------------------------------------------------------------------------
def rank_biserial(d: np.ndarray) -> float:
    """Eşleştirilmiş rank-biserial korelasyon (Wilcoxon etki büyüklüğü)."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def nadeau_bengio_p(d: np.ndarray, n_tr: int, n_te: int) -> float:
    """Düzeltilmiş tekrarlı k-kat t-testi (Nadeau & Bengio, 2003):
    örtüşen eğitim kümelerinden doğan kat bağımlılığı için varyans düzeltmesi."""
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 1.0
    t = d.mean() / np.sqrt((1 / n + n_te / n_tr) * var)
    return float(2 * stats.t.sf(abs(t), n - 1))


def paired_tests(df: pd.DataFrame, metric: str, n: int) -> dict:
    """KRİTİK BLOK 7: Aynı 25 dış katta eşleştirilmiş testler.

    Friedman: tüm modeller birlikte (kat = blok). Ardından ikili Wilcoxon
    işaretli sıralar testi + Holm-Bonferroni düzeltmesi. UYARI: tekrarlı CV
    katları bağımsız değildir (eğitim kümeleri ~%60 örtüşür); bu nedenle
    p-değerleri iyimserdir. Tamamlayıcı olarak Nadeau-Bengio düzeltmeli
    t-testi raporlanır.
    """
    wide = df.pivot_table(index=["repeat", "fold"], columns="model",
                          values=metric)[MODELS_ALL]
    fr = stats.friedmanchisquare(*[wide[m].values for m in MODELS_ALL])
    rows = []
    for a, b in itertools.combinations(MODELS_ALL, 2):
        d = (wide[a] - wide[b]).values
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = stats.wilcoxon(wide[a], wide[b], zero_method="zsplit").pvalue
        rows.append({"metric": metric, "model_a": a, "model_b": b,
                     "mean_diff": float(d.mean()), "wilcoxon_p": float(p),
                     "rank_biserial": rank_biserial(d),
                     "nadeau_bengio_p": nadeau_bengio_p(d, int(n * .8),
                                                        n - int(n * .8))})
    pw = pd.DataFrame(rows)
    pw["wilcoxon_p_holm"] = multipletests(pw["wilcoxon_p"], method="holm")[1]
    pw["nb_p_holm"] = multipletests(pw["nadeau_bengio_p"], method="holm")[1]
    mean_ranks = wide.rank(axis=1, ascending=False).mean().to_dict()
    return {"friedman_stat": float(fr.statistic),
            "friedman_p": float(fr.pvalue), "mean_ranks": mean_ranks,
            "pairwise": pw}


# ----------------------------------------------------------------------------
# Sabit hiperparametreli deney yürütücü (RS1 ve ablasyonlar)
# ----------------------------------------------------------------------------
def fixed_clf(name: str, seed: int, class_weight="balanced"):
    if name == "LR":
        return LogisticRegression(solver="saga", l1_ratio=0.5, C=1.0,
                                  class_weight=class_weight, max_iter=200000,
                                  random_state=seed)
    if name == "SVM":
        return SVC(kernel="linear", C=0.1, class_weight=class_weight,
                   random_state=seed)
    return RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                  class_weight=class_weight, n_jobs=1,
                                  random_state=seed)


def _score(est, X):
    try:
        return est.predict_proba(X)[:, 1]
    except AttributeError:
        return est.decision_function(X)


def _converged(est) -> bool:
    """Pipeline içindeki tüm saga LR'lerin max_iter'a ulaşmadığını doğrular."""
    ok = True
    for _, step in est.steps:
        for obj in (step, getattr(step, "estimator_", None)):
            if isinstance(obj, LogisticRegression):
                ok &= bool(np.max(obj.n_iter_) < obj.max_iter)
    return ok


def _eval_fold(build, X, y, fd):
    tr, te = np.array(fd["train_idx"]), np.array(fd["test_idx"])
    est = build(fd["seed"]).fit(X[tr], y[tr])
    m = compute_metrics(y[te], est.predict(X[te]), _score(est, X[te]))
    return {"repeat": fd["repeat"], "fold": fd["fold"], **m,
            "converged": _converged(est)}


def run_fixed(build, X, y, folds) -> pd.DataFrame:
    """Aynı 25 dış katta sabit pipeline'ı değerlendirir (paralel)."""
    res = Parallel(n_jobs=-1)(delayed(_eval_fold)(build, X, y, fd)
                              for fd in folds)
    df = pd.DataFrame(res)
    CONV["fits"] += len(df)
    CONV["not_converged"] += int((~df.converged).sum())
    return df


CONV = {"fits": 0, "not_converged": 0}   # sabit deneylerde yakınsama sayacı


def build_variant(dataset, variant, k=50, model="LR"):
    """Ablasyon varyantı için pipeline kurucusu döndürür."""
    prep = {}
    cw = "balanced"
    sel = ("select", None)
    if variant == "no_clip_log2":
        prep["clip_log"] = False
    elif variant == "no_var_filter":
        prep["var_filter"] = False
    elif variant == "expr_filter":
        prep["expr_filter"] = True
    elif variant == "no_scaling":
        prep["scale"] = False
    elif variant in ("impute_mean", "impute_knn"):
        prep["impute"] = variant.split("_")[1]
    elif variant == "class_weight_none":
        cw = None

    def build(seed):
        steps = preprocessing_steps(dataset, **prep)
        if variant == "sel_pca":
            steps.append(("pca", PCA(n_components=20, random_state=seed)))
        elif variant == "sel_l1":
            steps.append(("select", SelectFromModel(
                LogisticRegression(solver="saga", l1_ratio=1.0, C=0.5,
                                   class_weight="balanced", max_iter=200000,
                                   random_state=seed),
                max_features=k, threshold=-np.inf)))
        else:
            steps.append(("select", SelectKBest(f_classif, k=k)))
        if variant == "smote":
            steps.append(("smote", SMOTE(random_state=seed)))
            steps.append(("clf", fixed_clf(model, seed, None)))
            return ImbPipeline(steps)
        steps.append(("clf", fixed_clf(model, seed, cw)))
        return Pipeline(steps)
    return build


# ----------------------------------------------------------------------------
# RS1: sızıntılı vs sızıntısız
# ----------------------------------------------------------------------------
def rs1(dataset, X, y, folds) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tek fark: SelectKBest'in nerede fit edildiği.

    Sızıntılı: ön işleme + SelectKBest TÜM örnekler ve etiketlerle bir kez fit
    edilir, seçilen genlerle CV yapılır. Sızıntısız: tüm adımlar kat içinde.
    Rastgele etiket kontrolü: etiketler karıştırıldığında sızıntısız başarım
    ~0,5'e düşmeli; sızıntılı başarım yüksek kalırsa şişirme kanıtlanır.
    """
    rows, null_rows = [], []
    Xv, yv = X.values, y.values

    def leaky_builder(model):
        # Seçilmiş genler üzerinde yalnız ölçekleme + sınıflandırıcı
        return lambda s: Pipeline([("scale", StandardScaler()),
                                   ("clf", fixed_clf(model, s))])

    for model, k in itertools.product(["LR", "SVM"], [10, 50]):
        for setting in ["leak_free", "leaky"]:
            if setting == "leak_free":
                df = run_fixed(build_variant(dataset, "base", k, model),
                               Xv, yv, folds)
            else:
                df = run_fixed(leaky_builder(model),
                               leaky_select(dataset, Xv, yv, k), yv, folds)
            rows.append(df.assign(model=model, k=k, setting=setting))
    # Rastgele etiket (null) kontrolü: 10 permütasyon, LR, k=10
    rng = np.random.default_rng(2026)
    for p in range(10):
        yp = rng.permutation(yv)
        fp = outer_folds(pd.Series(yp, index=y.index), dataset, save=False)
        for setting in ["leak_free", "leaky"]:
            if setting == "leak_free":
                df = run_fixed(build_variant(dataset, "base", 10, "LR"),
                               Xv, yp, fp)
            else:
                df = run_fixed(leaky_builder("LR"),
                               leaky_select(dataset, Xv, yp, 10), yp, fp)
            null_rows.append({"perm": p, "setting": setting,
                              "balanced_accuracy": df.balanced_accuracy.mean(),
                              "roc_auc": df.roc_auc.mean()})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(null_rows)


def leaky_select(dataset, Xv, yv, k):
    """BİLEREK SIZINTILI: seçim tüm veri + etiketlerle (yalnız RS1 için)."""
    pre = Pipeline(preprocessing_steps(dataset, scale=True)
                   + [("select", SelectKBest(f_classif, k=k))])
    return pre.fit_transform(Xv, yv)


# ----------------------------------------------------------------------------
# Yorumlanabilirlik ve hata analizi
# ----------------------------------------------------------------------------
def jaccard_mean(sets: list[set]) -> float:
    vals = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)
            if len(a | b)]
    return float(np.mean(vals)) if vals else float("nan")


def interpretability(dataset, protocol, desc=None) -> dict:
    fi = json.loads((OUT / dataset / f"prot{protocol}_feature_info.json")
                    .read_text(encoding="utf-8"))
    lr = fi["LR_EN"]
    n = len(lr)
    nz_sets, coef_acc, perm_acc, sel_sets = [], {}, {}, []
    for f in lr:
        coef = dict(zip(f["selected"], f["coef"]))
        nz = {g for g, c in coef.items() if c != 0}
        nz_sets.append(nz)
        sel_sets.append(set(f["selected"]))
        for g in nz:
            coef_acc.setdefault(g, []).append(coef[g])
        for g, v in f["perm_importance_auc_drop"].items():
            perm_acc.setdefault(g, []).append(v)
    rows = []
    for g, cs in coef_acc.items():
        rows.append({"probe": g, "sel_freq_pct": 100 * len(cs) / n,
                     "mean_coef": float(np.mean(cs)),
                     "mean_abs_coef": float(np.mean(np.abs(cs))),
                     "mean_perm_auc_drop": float(np.sum(perm_acc.get(g, [0]))
                                                 / n)})
    tab = pd.DataFrame(rows).sort_values(
        ["sel_freq_pct", "mean_abs_coef"], ascending=False)
    if desc is not None:
        tab["description"] = desc.reindex(tab["probe"]).values
    tab.to_csv(DST / f"{dataset}_lr_gene_importance.csv", index=False)
    # RF: impurity önemi + kat dışı permütasyon önemi
    rf_rows = {}
    for f in fi["RF"]:
        for g, v in zip(f["rf_top50"], f["rf_top50_imp"]):
            rf_rows.setdefault(g, {"imp": [], "perm": []})["imp"].append(v)
        for g, v in f["perm_importance_auc_drop"].items():
            rf_rows.setdefault(g, {"imp": [], "perm": []})["perm"].append(v)
    rf = pd.DataFrame([{"probe": g, "top50_freq_pct": 100 * len(d["imp"]) / n,
                        "mean_impurity_imp": float(np.sum(d["imp"]) / n),
                        "mean_perm_auc_drop": float(np.sum(d["perm"]) / n)}
                       for g, d in rf_rows.items()]).sort_values(
        "mean_impurity_imp", ascending=False)
    if desc is not None:
        rf["description"] = desc.reindex(rf["probe"]).values
    rf.to_csv(DST / f"{dataset}_rf_gene_importance.csv", index=False)
    out = {"lr_nonzero_mean": float(np.mean([len(s) for s in nz_sets])),
           "lr_nonzero_jaccard_mean": jaccard_mean(nz_sets),
           "selectk_jaccard_mean": jaccard_mean(sel_sets),
           "rf_top50_jaccard_mean": jaccard_mean(
               [set(f["rf_top50"]) for f in fi["RF"]]),
           "lr_converged_all": all(f["converged"] for f in lr),
           "top20_lr": tab.head(20)["probe"].tolist()}
    if desc is not None:
        def classic(t):
            hits = []
            for p in t:
                d = str(desc.get(p, "")).upper()
                if p in CLASSIC_PROBES or any(k in d for k in CLASSIC_KEYWORDS):
                    hits.append(p)
            return hits
        out["classic_overlap_lr_top20"] = classic(tab.head(20)["probe"])
        out["classic_overlap_rf_top20"] = classic(rf.head(20)["probe"])
        out["classic_probe_list"] = CLASSIC_PROBES
    return out


def error_analysis(dataset, protocol) -> pd.DataFrame:
    pr = load_predictions(dataset, protocol)
    pr["wrong"] = (pr["y"] != pr["pred"]).astype(int)
    g = pr.groupby("id").agg(y=("y", "first"), group=("group", "first"),
                             err_rate=("wrong", "mean"),
                             n_eval=("wrong", "size")).reset_index()
    lrp = pr[pr.model == "LR_EN"].groupby("id")["score"].mean()
    g["mean_LR_prob_AML"] = g["id"].map(lrp)
    per_model = pr.pivot_table(index="id", columns="model", values="wrong",
                               aggfunc="mean")
    g = g.merge(per_model.add_prefix("err_"), left_on="id", right_index=True)
    g = g.sort_values("err_rate", ascending=False)
    g.to_csv(DST / f"{dataset}_misclassified.csv", index=False)
    sub = pr.groupby(["model", "group"])["wrong"].mean().unstack()
    sub.to_csv(DST / f"{dataset}_error_by_group.csv")
    return g


# ----------------------------------------------------------------------------
def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    Xg, yg, split, desc = load_golub()
    Xs, ys, sub = load_gse7186()
    data = {"golub": (Xg, yg, "B"), "gse7186": (Xs, ys, "C")}

    # 1) Metrik özetleri ve istatistiksel testler
    for ds, (X, y, prot) in data.items():
        fm = load_fold_metrics(ds, prot)
        summarize_folds(fm, ["model"]).to_csv(DST / f"{ds}_cv_summary.csv",
                                              index=False)
        st = {}
        pws = []
        for metric in ["balanced_accuracy", "roc_auc", "f1"]:
            t = paired_tests(fm, metric, len(y))
            pws.append(t.pop("pairwise"))
            st[metric] = t
        pd.concat(pws).to_csv(DST / f"{ds}_pairwise_tests.csv", index=False)
        res[f"stats_{ds}"] = st
        log.info("%s Friedman (BAcc) p=%.4g", ds,
                 st["balanced_accuracy"]["friedman_p"])

    # 2) RS2: yöntem sıralaması iki veri setinde korunuyor mu?
    rs2 = {}
    sm = {ds: pd.read_csv(DST / f"{ds}_cv_summary.csv").set_index("model")
          for ds in data}
    for metric in ["balanced_accuracy", "roc_auc", "f1"]:
        a = sm["golub"].loc[MODELS_ALL, f"{metric}_mean"]
        b = sm["gse7186"].loc[MODELS_ALL, f"{metric}_mean"]
        rho, p = stats.spearmanr(a, b)
        tau, pt = stats.kendalltau(a, b)
        rs2[metric] = {"golub": a.to_dict(), "gse7186": b.to_dict(),
                       "rank_golub": a.rank(ascending=False).to_dict(),
                       "rank_gse7186": b.rank(ascending=False).to_dict(),
                       "spearman_rho": float(rho), "spearman_p": float(p),
                       "kendall_tau": float(tau), "kendall_p": float(pt)}
    res["rs2"] = rs2
    log.info("RS2 Spearman (BAcc) rho=%.3f p=%.3f",
             rs2["balanced_accuracy"]["spearman_rho"],
             rs2["balanced_accuracy"]["spearman_p"])

    # 3) RS1: sızıntılı vs sızıntısız (Golub ana; GSE7186 ek kontrol)
    res["rs1"] = {}
    for ds, (X, y, _) in data.items():
        folds = outer_folds(y, ds)
        df, null = rs1(ds, X, y, folds)
        df.to_csv(DST / f"{ds}_rs1_folds.csv", index=False)
        null.to_csv(DST / f"{ds}_rs1_null_labels.csv", index=False)
        summ = []
        for (m, k), g in df.groupby(["model", "k"]):
            lf = g[g.setting == "leak_free"].sort_values(["repeat", "fold"])
            lk = g[g.setting == "leaky"].sort_values(["repeat", "fold"])
            d = lk.balanced_accuracy.values - lf.balanced_accuracy.values
            p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(
                lk.balanced_accuracy, lf.balanced_accuracy,
                zero_method="zsplit").pvalue
            summ.append({"model": m, "k": int(k),
                         "bacc_leak_free": lf.balanced_accuracy.mean(),
                         "bacc_leaky": lk.balanced_accuracy.mean(),
                         "auc_leak_free": lf.roc_auc.mean(),
                         "auc_leaky": lk.roc_auc.mean(),
                         "delta_bacc": float(d.mean()), "wilcoxon_p": float(p)})
        nm = null.groupby("setting")[["balanced_accuracy", "roc_auc"]].mean()
        res["rs1"][ds] = {"real_labels": summ,
                          "null_labels_mean": nm.to_dict("index")}
        pd.DataFrame(summ).to_csv(DST / f"{ds}_rs1_summary.csv", index=False)
        log.info("RS1 %s: null etiket BAcc sızıntılı=%.3f sızıntısız=%.3f", ds,
                 nm.loc["leaky", "balanced_accuracy"],
                 nm.loc["leak_free", "balanced_accuracy"])

    # 4) Ablasyonlar
    abl_rows, k_rows = [], []
    for ds, (X, y, _) in data.items():
        folds = outer_folds(y, ds)
        for model, k in itertools.product(["LR", "SVM", "RF"], K_SWEEP):
            df = run_fixed(build_variant(ds, "base", k, model), X.values,
                           y.values, folds)
            k_rows.append({"dataset": ds, "model": model, "k": k,
                           **{f"{m}_mean": df[m].mean() for m in METRICS},
                           **{f"{m}_std": df[m].std() for m in METRICS}})
        variants = ["base", "no_var_filter", "no_scaling", "impute_mean",
                    "impute_knn", "class_weight_none", "smote", "sel_pca",
                    "sel_l1"]
        if ds == "golub":
            variants[1:1] = ["no_clip_log2", "with_affx", "expr_filter"]
        for v in variants:
            Xv = X.values
            vv = v
            if v == "with_affx":
                Xa, ya, _, _ = load_golub(drop_affx=False)
                assert (ya.index == y.index).all()
                Xv, vv = Xa.values, "base"
            df = run_fixed(build_variant(ds, vv, 50, "LR"), Xv, y.values,
                           folds)
            abl_rows.append({"dataset": ds, "variant": v,
                             **{f"{m}_mean": df[m].mean() for m in METRICS},
                             **{f"{m}_std": df[m].std() for m in METRICS}})
        log.info("Ablasyonlar tamam: %s", ds)
    pd.DataFrame(k_rows).to_csv(DST / "k_sweep.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(DST / "preprocessing_ablation.csv",
                                  index=False)

    # 5) Yorumlanabilirlik ve hata analizi
    res["interpretability"] = {"golub": interpretability("golub", "B", desc),
                               "gse7186": interpretability("gse7186", "C")}
    for ds, (_, _, prot) in data.items():
        e = error_analysis(ds, prot)
        res.setdefault("errors", {})[ds] = e.head(10)[
            ["id", "y", "group", "err_rate", "mean_LR_prob_AML"]].to_dict(
            "records")
    res["fixed_experiments_convergence"] = dict(CONV)
    save_json(res, DST / "analysis_results.json")
    log.info("06 tamam")


if __name__ == "__main__":
    main()
