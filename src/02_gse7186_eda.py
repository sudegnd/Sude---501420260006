"""GSE7186 (Andersson ve ark., 2007) keşifsel veri analizi (EDA).

Ham Series Matrix'ten ölçülen: örnek/prob sayısı, eksik oranı, negatif oran,
3xIQR dışı değerler, alt tip dağılımı (B-ALL/T-ALL/AML), log-oran betimsel
istatistikleri, PCA/t-SNE, ayırt edici problar ve GPL4861 anotasyonunda gen
sembolü bulunup bulunmadığı (çapraz platform eşleme imkanı) kontrol edilir.
Çıktı: outputs/gse7186/eda_summary.json + şekiller için ara CSV'ler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from common_utils import (MAX_MISSING, OUT, describe_values,
                          discriminative_genes, embeddings, get_logger,
                          iqr_outliers, load_gpl4861, load_gse7186, save_json)

log = get_logger("02_gse7186_eda")
DST = OUT / "gse7186"


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    X, y, sub, meta = load_gse7186(return_meta=True)
    V = X.values
    gpl = load_gpl4861()
    summ: dict = {
        "n_samples": int(V.shape[0]), "n_probes": int(V.shape[1]),
        "p_over_n": round(V.shape[1] / V.shape[0], 1),
        "n_normal_bm_removed": meta["n_normal_bm_removed"],
        "n_control_spots_removed": meta["n_control_spots_removed"],
        "gpl4861_n_spots": int(len(gpl)),
        "gpl4861_type_counts": gpl["TYPE"].replace("", "bos").value_counts()
        .to_dict(),
        "gpl4861_columns": gpl.columns.tolist(),
    }
    # Gen sembolü sütunu var mı? Yoksa Golub ile sahte gen eşlemesi YAPILMAZ.
    sym_cols = [c for c in gpl.columns
                if any(k in c.upper() for k in ["SYMBOL", "GENE", "ENTREZ"])]
    summ["gene_symbol_columns"] = sym_cols
    summ["cross_platform_mapping_possible"] = bool(sym_cols)

    miss_probe = np.isnan(V).mean(0)
    summ["quality"] = {
        "pct_missing": float(np.isnan(V).mean() * 100),
        "n_inf": int(np.isinf(V).sum()),
        "pct_negative": float((V[~np.isnan(V)] < 0).mean() * 100),
        "n_outside_3iqr": iqr_outliers(V),
        "n_probes_missing_gt_20pct": int((miss_probe > MAX_MISSING).sum()),
        "n_probes_no_missing": int((miss_probe == 0).sum()),
        "pct_missing_per_sample_max": float(np.isnan(V).mean(1).max() * 100),
    }
    pd.Series(miss_probe, index=X.columns,
              name="missing_rate").to_csv(DST / "eda_missing_rate.csv")
    summ["class_distribution"] = {
        **sub.value_counts().to_dict(), "ALL": int((y == 0).sum()),
        "AML": int((y == 1).sum()), "aml_pct": float(y.mean() * 100)}
    summ["descriptive_log_ratio"] = {
        cl: describe_values(V[m]) for cl, m in
        [("ALL", y.values == 0), ("AML", y.values == 1),
         ("all", np.ones(len(y), bool))]}

    # Görselleştirme için (yalnız EDA): >%20 eksik prob elenir, medyan
    # imputasyon + z-skor. Modelde bu adımlar eğitim katında fit edilir.
    keep = miss_probe <= MAX_MISSING
    Xi = SimpleImputer(strategy="median").fit_transform(V[:, keep])
    Z = StandardScaler().fit_transform(Xi)
    emb, info = embeddings(Z, y.values)
    emb.insert(0, "id", X.index)
    emb["y"], emb["subtype"] = y.values, sub.values
    emb.to_csv(DST / "eda_embeddings.csv", index=False)
    summ["dimensionality_reduction"] = info

    dg = discriminative_genes(pd.DataFrame(Xi, index=X.index,
                                           columns=X.columns[keep]), y)
    dg["clone_id"] = gpl["CLONE_ID"].reindex(dg["probe"].astype(str)).values
    dg.head(200).to_csv(DST / "eda_discriminative_genes.csv", index=False)
    summ["discriminative"] = {
        "n_fdr_lt_0.05": int((dg["fdr_welch"] < 0.05).sum()),
        "top40_max_fdr": float(dg["fdr_welch"].head(40).max()),
        "top10": dg.head(10)[["probe", "clone_id", "delta_AML_minus_ALL", "t",
                              "fdr_welch"]].to_dict("records")}
    lab = fcluster(linkage(Z, "ward"), 2, "maxclust")
    summ["clustering"] = {"ARI_ward_all_probes": float(
        adjusted_rand_score(y, lab))}
    summ["limitations"] = [
        "GEO verisi yazarlarca normalize edilmis log2 oran (Cy5/Cy3, "
        "Stratagene Universal Human Reference) olcegindedir; bu normalizasyon "
        "CV disinda yapilmistir.",
        "GPL4861 anotasyonunda gen sembolu/Entrez sutunu yoktur (yalniz IMAGE "
        "klon ID); Golub ile ortak gen eslemesi yapilmamis, veri setleri ayri "
        "analiz edilmistir."]
    save_json(summ, DST / "eda_summary.json")
    log.info("GSE7186 EDA tamam: n=%d p=%d eksik=%.2f%% esleme=%s",
             V.shape[0], V.shape[1], summ["quality"]["pct_missing"],
             summ["cross_platform_mapping_possible"])


if __name__ == "__main__":
    main()
