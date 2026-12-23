"""Golub (1999) keşifsel veri analizi (EDA).

Veri kalitesi (INF/NaN, negatif, <20, >16000, 3xIQR, AFFX), P/A/M call
istatistikleri, sınıf ve eğitim/test dağılımı, kırpma+log2 öncesi/sonrası
betimsel istatistikler, PCA/t-SNE, ayırt edici genler, etiketsiz Ward
kümeleme ve eğitim/test kayması (domain sınıflandırıcı) hesaplanır.
Çıktı: outputs/golub/eda_summary.json + şekiller için ara CSV'ler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common_utils import (CLIP_HI, CLIP_LO, OUT, SEEDS, describe_values,
                          discriminative_genes, embeddings, get_logger,
                          iqr_outliers, load_golub, save_json)

log = get_logger("01_golub_eda")
DST = OUT / "golub"


def domain_auc(Z: np.ndarray, d: np.ndarray) -> float:
    """Eğitim/test ayırt eden sınıflandırıcının 5x5 CV ortalama AUC'si
    (batch/kayma göstergesi; uzun permütasyon döngüsü kullanılmaz)."""
    aucs = []
    for seed in SEEDS:
        clf = Pipeline([("s", StandardScaler()),
                        ("lr", LogisticRegression(C=0.1, max_iter=5000))])
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        s = cross_val_predict(clf, Z, d, cv=cv, method="decision_function")
        aucs.append(roc_auc_score(d, s))
    return float(np.mean(aucs))


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    X_full, y, split, desc, calls = load_golub(drop_affx=False,
                                               return_calls=True)
    V = X_full.values
    summ: dict = {"n_samples": int(V.shape[0]), "n_probes": int(V.shape[1]),
                  "p_over_n": round(V.shape[1] / V.shape[0], 1)}
    affx = X_full.columns.str.startswith("AFFX")
    summ["quality"] = {
        "n_nan": int(np.isnan(V).sum()), "n_inf": int(np.isinf(V).sum()),
        "pct_negative": float((V < 0).mean() * 100),
        "pct_below_20": float((V < CLIP_LO).mean() * 100),
        "n_above_16000": int((V > CLIP_HI).sum()),
        "n_outside_3iqr": iqr_outliers(V), "n_affx_controls": int(affx.sum()),
        "min": float(V.min()), "max": float(V.max()),
    }
    # P/A/M çağrıları: ölçüm güvenilirliği (sinyal düzeyiyle tutarlı mı?)
    C = calls.values
    summ["calls"] = {
        f"pct_{c}": float((C == c).mean() * 100) for c in ["A", "P", "M"]}
    summ["calls"].update({
        "median_signal_A": float(np.median(V[C == "A"])),
        "median_signal_P": float(np.median(V[C == "P"])),
        "median_signal_M": float(np.median(V[C == "M"]))})
    present_rate = (C == "P").mean(axis=0)
    summ["calls"]["n_genes_present_le5pct"] = int((present_rate <= .05).sum())
    summ["calls"]["n_genes_present_ge95pct"] = int((present_rate >= .95).sum())
    pd.Series(present_rate, index=X_full.columns,
              name="present_rate").to_csv(DST / "eda_present_rate.csv")

    # Sınıf ve bölünme dağılımı; eğitim/test AML oranı farkı ki-kare testi
    tab = pd.crosstab(split, y)
    chi = stats.chi2_contingency(tab.values)
    summ["class_distribution"] = {
        "ALL": int((y == 0).sum()), "AML": int((y == 1).sum()),
        "train_ALL": int(tab.loc["train", 0]),
        "train_AML": int(tab.loc["train", 1]),
        "test_ALL": int(tab.loc["test", 0]),
        "test_AML": int(tab.loc["test", 1]),
        "aml_pct_train": float(y[split == "train"].mean() * 100),
        "aml_pct_test": float(y[split == "test"].mean() * 100),
        "chi2_p_train_vs_test": float(chi.pvalue)}

    # Betimsel istatistikler: ham ve [20,16000] kırpma + log2 (AFFX hariç)
    X, _, _, _ = load_golub(drop_affx=True)
    L = np.log2(np.clip(X.values, CLIP_LO, CLIP_HI))
    desc_rows = {}
    for nm, M in [("raw", X.values), ("clip_log2", L)]:
        for cl, mask in [("ALL", y.values == 0), ("AML", y.values == 1),
                         ("all", np.ones(len(y), bool))]:
            desc_rows[f"{nm}_{cl}"] = describe_values(M[mask])
    summ["descriptive"] = desc_rows
    summ["pct_at_floor_after_clip"] = float((L <= np.log2(CLIP_LO)).mean()
                                            * 100)

    # PCA / t-SNE (girdi: kırpma+log2 -> z-skor; yalnız görselleştirme)
    Z = StandardScaler().fit_transform(L)
    emb, info = embeddings(Z, y.values)
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    P2 = PCA(2, random_state=42).fit_transform(Z)
    info["silhouette_pca2_train_test"] = float(
        silhouette_score(P2, (split == "test").astype(int)))
    emb.insert(0, "id", X.index)
    emb["y"], emb["split"] = y.values, split.values
    emb.to_csv(DST / "eda_embeddings.csv", index=False)
    summ["dimensionality_reduction"] = info

    # Ayırt edici genler (KEŞİF; tüm 72 örnek -> modele aktarılmaz)
    dg = discriminative_genes(pd.DataFrame(L, index=X.index,
                                           columns=X.columns), y)
    dg["description"] = desc.reindex(dg["probe"]).values
    dg.head(200).to_csv(DST / "eda_discriminative_genes.csv", index=False)
    summ["discriminative"] = {
        "n_fdr_lt_0.05": int((dg["fdr_welch"] < 0.05).sum()),
        "top40_max_fdr": float(dg["fdr_welch"].head(40).max()),
        "top10": dg.head(10)[["probe", "description", "delta_AML_minus_ALL",
                              "t", "fdr_welch"]].to_dict("records")}

    # Etiketsiz Ward kümeleme (tüm genler) ile sınıf uyumu (ARI)
    lab = fcluster(linkage(Z, "ward"), 2, "maxclust")
    top40 = dg["probe"].head(40)
    Z40 = StandardScaler().fit_transform(
        pd.DataFrame(L, columns=X.columns)[top40])
    lab40 = fcluster(linkage(Z40, "ward"), 2, "maxclust")
    summ["clustering"] = {"ARI_ward_all_genes": float(
        adjusted_rand_score(y, lab)),
        "ARI_ward_top40_genes_optimistic": float(adjusted_rand_score(y, lab40))}

    # Eğitim/test kayması: gen bazlı sınıf içi test + domain sınıflandırıcı
    from statsmodels.stats.multitest import multipletests
    d = (split == "test").astype(int).values
    shift = {"all": {"n": 72, "domain_auc": domain_auc(L, d)}}
    for cl, nm in [(0, "ALL"), (1, "AML")]:
        m = y.values == cl
        p = stats.ttest_ind(L[m & (d == 0)], L[m & (d == 1)],
                            equal_var=False).pvalue
        p = np.nan_to_num(p, nan=1.0)
        shift[nm] = {"n": int(m.sum()),
                     "n_genes_fdr_lt_0.05": int(
                         (multipletests(p, method="fdr_bh")[1] < .05).sum()),
                     "domain_auc": domain_auc(L[m], d[m])}
    summ["train_test_shift"] = shift
    med = pd.DataFrame({"id": X.index, "y": y.values, "split": split.values,
                        "median_log2": np.median(L, 1),
                        "std_log2": L.std(1, ddof=1)})
    med.to_csv(DST / "eda_sample_stats.csv", index=False)
    save_json(summ, DST / "eda_summary.json")
    log.info("Golub EDA tamam: n=%d p=%d, domain AUC=%.3f",
             V.shape[0], V.shape[1], shift["all"]["domain_auc"])


if __name__ == "__main__":
    main()
