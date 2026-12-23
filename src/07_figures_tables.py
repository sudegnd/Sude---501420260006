"""Şekiller, tablolar ve tek sayı kaynağı (results_summary.json).

* 15 şekil: >=300 DPI PNG + vektör PDF, renk körlüğüne uygun Okabe-Ito
  paleti, IEEE çift sütun genişliğinde (7,16 in) okunaklı yazı boyutları.
* outputs/tables/: CSV + IEEE LaTeX (booktabs, en iyi değer kalın).
* outputs/results_summary.json: rapordaki her sayının tek kaynağı.
* outputs/figures/sekil_yorumlari.md: sayılar koddan doldurulan yorum taslağı.
Tüm sayılar önceki betiklerin çıktılarından okunur; elle girilmiş sonuç yoktur.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from sklearn.metrics import (auc, precision_recall_curve,  # noqa: E402
                             roc_curve)

from common_utils import (CLIP_HI, CLIP_LO, FIG, METRIC_TR, METRICS,  # noqa
                          OUT, TAB, get_logger, load_golub, load_gse7186,
                          save_json)

log = get_logger("07_figures_tables")
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5,
                     "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "figure.dpi": 100, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
W2 = 7.16  # IEEE çift sütun genişliği (inç)
C_ALL, C_AML = "#0072B2", "#D55E00"
MODELS = ["DT_baseline", "LR_EN", "SVM", "RF", "MLP"]
MNAME = {"DT_baseline": "DT (referans)", "LR_EN": "LR-EN", "SVM": "SVM",
         "RF": "RF", "MLP": "MLP (B1)"}
MCOL = {"DT_baseline": "#999999", "LR_EN": "#0072B2", "SVM": "#E69F00",
        "RF": "#009E73", "MLP": "#CC79A7"}
DSNAME = {"golub": "Golub", "gse7186": "GSE7186"}
PROT = {"golub": "B", "gse7186": "C"}
CAPTIONS: dict[str, str] = {}


def savefig(fig, name: str) -> None:
    """PNG (300 DPI) + vektör PDF kaydeder ve boş şekil olmadığını doğrular."""
    FIG.mkdir(parents=True, exist_ok=True)
    assert fig.axes and all(ax.has_data() or not ax.axison or ax.images
                            or ax.patches or ax.texts for ax in fig.axes), name
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    assert (FIG / f"{name}.png").stat().st_size > 10_000, f"{name} boş?"


def panel(ax, s: str) -> None:
    ax.set_title(s, loc="left", fontweight="bold")


# ----------------------------------------------------------------------------
# Veri okuma yardımcıları
# ----------------------------------------------------------------------------
def fold_metrics(ds: str) -> pd.DataFrame:
    p = PROT[ds]
    return pd.concat([pd.read_csv(OUT / ds / f"prot{p}_fold_metrics.csv"),
                      pd.read_csv(OUT / "bonus_dl" /
                                  f"{ds}_prot{p}_fold_metrics.csv")],
                     ignore_index=True)


def predictions(ds: str) -> pd.DataFrame:
    p = PROT[ds]
    return pd.concat([pd.read_csv(OUT / ds / f"prot{p}_predictions.csv"),
                      pd.read_csv(OUT / "bonus_dl" /
                                  f"{ds}_prot{p}_predictions.csv")],
                     ignore_index=True)


def protA() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.concat([pd.read_csv(OUT / "golub" / "protA_metrics.csv"),
                   pd.read_csv(OUT / "bonus_dl" / "golub_protA_metrics.csv")],
                  ignore_index=True)
    p = pd.concat([pd.read_csv(OUT / "golub" / "protA_predictions.csv"),
                   pd.read_csv(OUT / "bonus_dl" /
                               "golub_protA_predictions.csv")],
                  ignore_index=True)
    return m, p


def params_table(ds: str) -> pd.DataFrame:
    p = PROT[ds]
    a = pd.read_csv(OUT / ds / f"prot{p}_best_params.csv")
    b = pd.read_csv(OUT / "bonus_dl" / f"{ds}_prot{p}_best_params.csv")
    return pd.concat([a, b], ignore_index=True)


# ----------------------------------------------------------------------------
# Şekiller
# ----------------------------------------------------------------------------
def fig01(golub, gse):
    X, y, split = golub
    _, yg, sub = gse
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0))
    v = [(y == 0).sum(), (y == 1).sum()]
    axs[0].bar(["ALL", "AML"], v, color=[C_ALL, C_AML])
    for i, c in enumerate(v):
        axs[0].text(i, c + 1, f"{c} (%{100 * c / len(y):.0f})", ha="center")
    panel(axs[0], "(a) Golub, tümü (n=72)")
    w = 0.38
    for j, (nm, col) in enumerate([("ALL", C_ALL), ("AML", C_AML)]):
        vals = [((split == s) & (y == j)).sum() for s in ["train", "test"]]
        axs[1].bar(np.arange(2) + (j - .5) * w, vals, w, color=col, label=nm)
        for i, c in enumerate(vals):
            axs[1].text(i + (j - .5) * w, c + .5, str(c), ha="center")
    axs[1].set_xticks([0, 1], ["Eğitim (38)", "Bağımsız test (34)"])
    axs[1].legend(frameon=False)
    panel(axs[1], "(b) Golub, 38/34 bölünmesi")
    cnt = sub.value_counts()
    order = ["B-ALL", "T-ALL", "AML"]
    cols = ["#56B4E9", "#0072B2", C_AML]
    axs[2].bar(order, [cnt[o] for o in order], color=cols)
    for i, o in enumerate(order):
        axs[2].text(i, cnt[o] + 1.5, f"{cnt[o]} (%{100 * cnt[o] / len(sub):.1f})",
                    ha="center")
    panel(axs[2], "(c) GSE7186 alt tipler (n=121)")
    for ax in axs:
        ax.set_ylabel("Örnek sayısı")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.tight_layout()
    savefig(fig, "fig01_sinif_dagilimlari")
    CAPTIONS["fig01"] = (
        f"Golub verisi {int((y == 0).sum())} ALL / {int(y.sum())} AML "
        f"(%{100 * y.mean():.1f} AML) içerir; GSE7186'da AML oranı "
        f"%{100 * yg.mean():.1f}'e düşer ve ALL sınıfı B-ALL ({cnt['B-ALL']}) "
        f"ile T-ALL ({cnt['T-ALL']}) alt tiplerinin birleşimidir. Dengesizlik "
        "nedeniyle stratified bölme, class_weight ve dengeli doğruluk kullanıldı.")


def _box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01",
                                fc=fc, ec="#333333", lw=.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7,
                                 lw=.7, color="#333333"))


def fig02():
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    # Üst: ön işleme pipeline'ı
    g = ["Golub ham\nsinyal", "INF→NaN\nmedyan imp.", "[20, 16000]\nkırpma+log2",
         "Düşük varyans\nfiltresi (alt %25)", "z-skor\n(StandardScaler)",
         "SelectKBest\n(f_classif, k)", "Sınıflandırıcı\nLR / SVM / RF / MLP"]
    s = ["GSE7186\nlog-oran", ">%20 eksik\nprob eleme", "medyan\nimputasyon"]
    xs = np.linspace(1, 86, 7)
    for i, t in enumerate(g):
        _box(ax, xs[i], 46, 12, 9, t, "#DCEBF7" if i < 3 else "#E8F5E9")
        if i:
            _arrow(ax, (xs[i - 1] + 12, 50.5), (xs[i], 50.5))
    for i, t in enumerate(s):
        _box(ax, xs[i], 33, 12, 9, t, "#FDE8D7")
        if i:
            _arrow(ax, (xs[i - 1] + 12, 37.5), (xs[i], 37.5))
    _arrow(ax, (xs[2] + 12, 37.5), (xs[3] + 1, 46))
    ax.text(50, 58.5, "Sızıntısız Pipeline: tüm adımlar YALNIZ eğitim katında "
            "fit edilir; test katına yalnız transform uygulanır",
            ha="center", fontsize=7, fontweight="bold")
    ax.text(xs[3] + 6, 31.5, "GSE7186: kırpma/log2 YOK (veri zaten log-oran)",
            fontsize=6, color="#A04000", ha="left")
    # Alt: Nested CV şeması
    ax.text(50, 26.5, "Nested Stratified CV (Protokol B/C): 5 tekrar × 5 dış "
            "kat, tohumlar {42, 123, 456, 789, 2026}", ha="center",
            fontsize=7, fontweight="bold")
    for r in range(5):
        for f in range(5):
            x0 = 4 + f * 9
            col = "#D55E00" if f == r else "#0072B2"
            ax.add_patch(plt.Rectangle((x0, 19 - r * 3.6), 8.4, 2.8, fc=col,
                                       alpha=.85, ec="white"))
        ax.text(2.5, 20.4 - r * 3.6, f"k{r + 1}", ha="right", va="center",
                fontsize=5.5)
    ax.text(26, 1.0, "mavi: dış eğitim, turuncu: dış test (yansız değerlendirme)",
            ha="center", fontsize=5.8)
    _arrow(ax, (50, 13), (58, 13))
    _box(ax, 59, 6, 38, 15,
         "İç döngü (yalnız dış eğitim katı):\n3-kat Stratified CV, GridSearch\n"
         "scoring = balanced_accuracy\nMLP: early stopping iç doğrulamada\n"
         "→ en iyi ayarla dış eğitimde yeniden fit", "#F3E5F5")
    fig.tight_layout()
    savefig(fig, "fig02_pipeline_nested_cv")
    CAPTIONS["fig02"] = (
        "Tüm veri düzenleme adımları tek bir Pipeline içinde yalnız eğitim "
        "katında fit edilir; hiperparametreler iç 3-kat döngüde seçilir ve dış "
        "test katı yalnız bir kez, değerlendirme için kullanılır. Beş model de "
        "diske kaydedilmiş aynı 25 dış katı paylaşır.")


def fig03(golub, gse, eda_g, eda_s):
    X, y, _ = golub
    V = X.values.ravel()
    C = np.clip(V, CLIP_LO, CLIP_HI)
    L = np.log2(C)
    G = gse[0].values.ravel()
    G = G[~np.isnan(G)]
    fig, axs = plt.subplots(2, 2, figsize=(W2 * .75, 3.4))
    axs = axs.ravel()
    axs[0].hist(V, bins=200, color="#666666")
    axs[0].set_yscale("log")
    panel(axs[0], "(a) Golub ham sinyal")
    axs[0].set_xlabel("Sinyal")
    axs[1].hist(C, bins=200, color="#666666")
    axs[1].set_yscale("log")
    panel(axs[1], "(b) Golub [20, 16000] kırpılmış")
    axs[1].set_xlabel("Sinyal")
    axs[2].hist(L, bins=100, color="#009E73")
    panel(axs[2], "(c) Golub kırpma + log2")
    axs[2].set_xlabel("log2(sinyal)")
    axs[3].hist(G, bins=200, color="#E69F00")
    axs[3].set_yscale("log")
    panel(axs[3], "(d) GSE7186 log-oran (dönüşüm yok)")
    axs[3].set_xlabel("log2(Cy5/Cy3)")
    notes = [f"çarpıklık={eda_g['raw_all']['skewness']:.2f}\n"
             f"basıklık={eda_g['raw_all']['kurtosis']:.1f}", "",
             f"çarpıklık={eda_g['clip_log2_all']['skewness']:.2f}\n"
             f"basıklık={eda_g['clip_log2_all']['kurtosis']:.2f}",
             f"çarpıklık={eda_s['skewness']:.3f}\n"
             f"basıklık={eda_s['kurtosis']:.2f}"]
    for ax, t in zip(axs, notes):
        ax.set_ylabel("Frekans")
        if t:
            ax.text(.97, .95, t, transform=ax.transAxes, ha="right",
                    va="top", fontsize=6)
    fig.tight_layout()
    savefig(fig, "fig03_dagilimlar_kirpma_log2")
    CAPTIONS["fig03"] = (
        f"Ham Golub sinyali ağır sağ kuyrukludur (çarpıklık "
        f"{eda_g['raw_all']['skewness']:.2f}); kırpma+log2 sonrası çarpıklık "
        f"{eda_g['clip_log2_all']['skewness']:.2f}'e iner, ancak değerlerin "
        "tabanda (log2 20) yığılması dağılımı sansürlü bir karışıma çevirir. "
        "GSE7186 zaten simetrik log-oran ölçeğindedir (çarpıklık "
        f"{eda_s['skewness']:.3f}); bu nedenle ona kırpma/log2 uygulanmadı.")


def fig04(eg, es, sg, ss):
    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.95))
    ev_g = sg["dimensionality_reduction"]["pca_explained_variance_ratio"]
    ev_s = ss["dimensionality_reduction"]["pca_explained_variance_ratio"]
    for cl, col, nm in [(0, C_ALL, "ALL"), (1, C_AML, "AML")]:
        for sp, mk in [("train", "o"), ("test", "^")]:
            d = eg[(eg.y == cl) & (eg.split == sp)]
            axs[0].scatter(d.PC1, d.PC2, s=8, c=col, marker=mk,
                           label=f"{nm}-{'eğitim' if sp == 'train' else 'test'}",
                           edgecolors="none")
        d = eg[eg.y == cl]
        axs[1].scatter(d.tsne15_1, d.tsne15_2, s=8, c=col, label=nm,
                       edgecolors="none")
    axs[0].set_xlabel(f"PC1 (%{100 * ev_g[0]:.1f})")
    axs[0].set_ylabel(f"PC2 (%{100 * ev_g[1]:.1f})")
    axs[0].legend(frameon=False, fontsize=5, handletextpad=.1)
    panel(axs[0], "(a) Golub PCA")
    panel(axs[1], "(b) Golub t-SNE (perp=15)")
    axs[1].legend(frameon=False, fontsize=5.5)
    for st, col, mk in [("B-ALL", "#56B4E9", "o"), ("T-ALL", "#0072B2", "s"),
                        ("AML", C_AML, "^")]:
        d = es[es.subtype == st]
        axs[2].scatter(d.PC1, d.PC2, s=8, c=col, marker=mk, label=st,
                       edgecolors="none")
        axs[3].scatter(d.tsne15_1, d.tsne15_2, s=8, c=col, marker=mk,
                       label=st, edgecolors="none")
    axs[2].set_xlabel(f"PC1 (%{100 * ev_s[0]:.1f})")
    axs[2].set_ylabel(f"PC2 (%{100 * ev_s[1]:.1f})")
    axs[2].legend(frameon=False, fontsize=5.5)
    panel(axs[2], "(c) GSE7186 PCA")
    panel(axs[3], "(d) GSE7186 t-SNE (perp=15)")
    for ax in (axs[1], axs[3]):
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    fig.tight_layout()
    savefig(fig, "fig04_pca_tsne")
    dg, ds_ = sg["dimensionality_reduction"], ss["dimensionality_reduction"]
    CAPTIONS["fig04"] = (
        f"Golub'da PC1+PC2 varyansın %{100 * (ev_g[0] + ev_g[1]):.1f}'ini "
        f"açıklar ve sınıflar kısmen örtüşür (t-SNE silhouette, perp=15: "
        f"{dg['silhouette_tsne_perp15']:.2f}); eğitim/test örnekleri iç içedir "
        f"(silhouette {dg['silhouette_pca2_train_test']:.2f}). GSE7186'da AML "
        f"daha belirgin ayrışır (t-SNE silhouette "
        f"{ds_['silhouette_tsne_perp15']:.2f}).")


def _heat(ax, M, y, title, labels=None):
    Z = (M - M.mean(0)) / M.std(0)
    order = leaves_list(linkage(Z, "ward"))
    gorder = leaves_list(linkage(Z.T, "ward"))
    Z = Z[order][:, gorder]
    im = ax.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5,
                   interpolation="nearest")
    yy = np.asarray(y)[order]
    for i, v in enumerate(yy):
        ax.add_patch(plt.Rectangle((i - .5, -2.6), 1, 1.8,
                                   color=C_AML if v else C_ALL, clip_on=False))
    ax.set_xticks([])
    if labels is not None:
        ax.set_yticks(range(len(gorder)), np.asarray(labels)[gorder],
                      fontsize=3.6)
    else:
        ax.set_yticks([])
    ax.set_xlabel(f"Örnekler (n={len(y)}); üst şerit: mavi ALL, turuncu AML")
    ax.set_title(title, loc="left", fontweight="bold", pad=16)
    return im


def fig05(golub, gse):
    X, y, _ = golub
    Xs, ys, _ = gse
    dg = pd.read_csv(OUT / "golub" / "eda_discriminative_genes.csv").head(40)
    ds = pd.read_csv(OUT / "gse7186" / "eda_discriminative_genes.csv").head(40)
    L = np.log2(np.clip(X[dg.probe].values, CLIP_LO, CLIP_HI))
    S = Xs[ds.probe.astype(str)].values
    S = np.where(np.isnan(S), np.nanmedian(S, 0), S)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.6))
    _heat(axs[0], L, y, "(a) Golub, ilk 40 gen (|t|)", dg.probe.values)
    im = _heat(axs[1], S, ys, "(b) GSE7186, ilk 40 prob (|t|)")
    cb = fig.colorbar(im, ax=axs, fraction=.02, pad=.01)
    cb.set_label("z-skor")
    fig.suptitle("KEŞİF AMAÇLI: genler tüm örnek ve etiketlerle seçildi "
                 "(sızıntı uyarısı; modellere aktarılmadı)", fontsize=6.5,
                 color="#A04000", y=1.03)
    savefig(fig, "fig05_isi_haritasi_40gen")
    CAPTIONS["fig05"] = (
        "Etikete göre seçilmiş 40 gen iki zıt ifade bloğu oluşturur; ancak "
        "seçim tüm örneklerle yapıldığından bu ayrım iyimserdir ve yalnız "
        "keşif amaçlıdır. Modellerde gen seçimi her eğitim katında yeniden "
        "yapılmıştır.")


def fig06(fm):
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.0), sharey=False)
    for j, (ds, metric) in enumerate(itertools_product()):
        ax = axs[j]
        d = fm[ds]
        data = [d[d.model == m][metric].values for m in MODELS]
        bp = ax.boxplot(data, widths=.55, patch_artist=True, showfliers=False)
        for patch, m in zip(bp["boxes"], MODELS):
            patch.set(facecolor=MCOL[m], alpha=.45)
        for i, v in enumerate(data):
            jit = np.random.default_rng(i).uniform(-.18, .18, len(v))
            ax.scatter(i + 1 + jit, v, s=3, c=MCOL[MODELS[i]], zorder=3)
        ax.set_xticks(range(1, 6), [MNAME[m].split(" ")[0] for m in MODELS],
                      rotation=30)
        ax.set_ylabel(METRIC_TR[metric])
        panel(ax, f"({'abcd'[j]}) {DSNAME[ds]} – {METRIC_TR[metric]}")
    fig.tight_layout()
    savefig(fig, "fig06_cv_skor_dagilimlari")


def itertools_product():
    return [(ds, m) for ds in ["golub", "gse7186"]
            for m in ["balanced_accuracy", "roc_auc"]]


def _mean_curve(pr, kind):
    grid = np.linspace(0, 1, 101)
    ys, aucs = [], []
    for _, g in pr.groupby(["repeat", "fold"]):
        if kind == "roc":
            fpr, tpr, _ = roc_curve(g.y, g.score)
            ys.append(np.interp(grid, fpr, tpr))
            ys[-1][0] = 0
            aucs.append(auc(fpr, tpr))
        else:
            p, r, _ = precision_recall_curve(g.y, g.score)
            ys.append(np.interp(grid, r[::-1], p[::-1]))
            aucs.append(auc(r, p))
    return grid, np.mean(ys, 0), np.std(ys, 0), np.mean(aucs)


def fig07(prA, pr):
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.3))
    for m in MODELS:
        g = prA[prA.model == m]
        fpr, tpr, _ = roc_curve(g.y, g.score)
        p, r, _ = precision_recall_curve(g.y, g.score)
        axs[0, 0].plot(fpr, tpr, c=MCOL[m], lw=1,
                       label=f"{MNAME[m]} ({auc(fpr, tpr):.3f})")
        axs[1, 0].plot(r, p, c=MCOL[m], lw=1,
                       label=f"{MNAME[m]} ({auc(r, p):.3f})")
        for j, ds in enumerate(["golub", "gse7186"]):
            d = pr[ds][pr[ds].model == m]
            for i, kind in enumerate(["roc", "pr"]):
                x, mu, sd, a = _mean_curve(d, kind)
                ax = axs[i, j + 1]
                ax.plot(x, mu, c=MCOL[m], lw=1, label=f"{MNAME[m]} ({a:.3f})")
                ax.fill_between(x, np.clip(mu - sd, 0, 1),
                                np.clip(mu + sd, 0, 1), color=MCOL[m],
                                alpha=.08)
    titles = ["Golub 38/34 (A)", "Golub 5×5 CV (B)", "GSE7186 5×5 CV (C)"]
    for j in range(3):
        axs[0, j].plot([0, 1], [0, 1], ls=":", c="#999999", lw=.7)
        axs[0, j].set(xlabel="1 − Özgüllük (FPR)", ylabel="Duyarlılık (TPR)")
        axs[1, j].set(xlabel="Duyarlılık (Recall)", ylabel="Kesinlik")
        panel(axs[0, j], f"({'abc'[j]}) ROC – {titles[j]}")
        panel(axs[1, j], f"({'def'[j]}) PR – {titles[j]}")
        for i in range(2):
            axs[i, j].legend(frameon=False, fontsize=5, loc="lower right"
                             if i == 0 else "lower left")
            axs[i, j].set_xlim(-.02, 1.02)
            axs[i, j].set_ylim(-.02, 1.05)
    fig.tight_layout()
    savefig(fig, "fig07_roc_pr_egrileri")


def fig08(prA, pr):
    fig, axs = plt.subplots(3, 5, figsize=(W2, 4.4))
    rows = [("Golub 38/34", prA, 1), ("Golub 5×5 CV", pr["golub"], 5),
            ("GSE7186 5×5 CV", pr["gse7186"], 5)]
    for i, (nm, d, rep) in enumerate(rows):
        for j, m in enumerate(MODELS):
            g = d[d.model == m]
            cm = pd.crosstab(g.y, g.pred).reindex(index=[0, 1], columns=[0, 1],
                                                  fill_value=0).values / rep
            norm = cm / cm.sum(1, keepdims=True)
            ax = axs[i, j]
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]:.0f}" if rep == 1
                            else f"{cm[a, b]:.1f}", ha="center", va="center",
                            color="white" if norm[a, b] > .6 else "black",
                            fontsize=6.5)
            ax.set_xticks([0, 1], ["ALL", "AML"])
            ax.set_yticks([0, 1], ["ALL", "AML"])
            if i == 2:
                ax.set_xlabel("Tahmin")
            if j == 0:
                ax.set_ylabel(f"{nm}\nGerçek")
            if i == 0:
                ax.set_title(MNAME[m])
    fig.text(.5, -.01, "CV satırlarında sayılar 5 tekrarın ortalamasıdır "
             "(her tekrar tüm örnekleri bir kez test eder).", ha="center",
             fontsize=6)
    fig.tight_layout()
    savefig(fig, "fig08_karisiklik_matrisleri")


def _inner(ds):
    p = PROT[ds]
    d = pd.read_csv(OUT / ds / f"prot{p}_inner_cv_results.csv")
    P = pd.DataFrame([json.loads(s) for s in d["params"]])
    return pd.concat([d.reset_index(drop=True), P], axis=1)


def fig09():
    fig, axs = plt.subplots(2, 5, figsize=(W2, 4.4), layout="constrained")
    for i, ds in enumerate(["golub", "gse7186"]):
        d = _inner(ds)
        lr = d[d.model == "LR_EN"]
        for l1, ls in [(0.5, "-"), (1.0, "--")]:
            g = lr[lr["clf__l1_ratio"] == l1].groupby("clf__C")[
                "mean_inner_bacc"].agg(["mean", "std"])
            axs[i, 0].errorbar(g.index, g["mean"], g["std"], ls=ls, marker="o",
                               ms=2.5, lw=.9, capsize=1.5, c=MCOL["LR_EN"],
                               label=f"l1_ratio={l1}")
        axs[i, 0].set_xscale("log")
        axs[i, 0].set_xlabel("C")
        axs[i, 0].legend(frameon=False, fontsize=5)
        sv = d[d.model == "SVM"]
        lin = sv[sv["clf__kernel"] == "linear"].groupby("clf__C")[
            "mean_inner_bacc"].agg(["mean", "std"])
        axs[i, 1].errorbar(lin.index, lin["mean"], lin["std"], marker="o",
                           ms=2.5, lw=.9, capsize=1.5, c=MCOL["SVM"])
        axs[i, 1].set_xscale("log")
        axs[i, 1].set_xlabel("C (lineer)")
        rbf = sv[sv["clf__kernel"] == "rbf"].copy()
        rbf["clf__gamma"] = rbf["clf__gamma"].astype(str)
        H = rbf.pivot_table(index="clf__gamma", columns="clf__C",
                            values="mean_inner_bacc")
        im = axs[i, 2].imshow(H.values, cmap="viridis", vmin=.5, vmax=1,
                              aspect="auto")
        axs[i, 2].set_xticks(range(H.shape[1]), [f"{c:g}" for c in H.columns],
                             rotation=45)
        axs[i, 2].set_yticks(range(H.shape[0]), H.index)
        axs[i, 2].set_xlabel("C (RBF)")
        axs[i, 2].set_ylabel("gamma")
        rf = d[d.model == "RF"].copy()
        rf["clf__max_features"] = rf["clf__max_features"].astype(str)
        rf["clf__min_samples_leaf"] = rf["clf__min_samples_leaf"].astype(int)
        H2 = rf.pivot_table(index="clf__max_features",
                            columns="clf__min_samples_leaf",
                            values="mean_inner_bacc")
        axs[i, 3].imshow(H2.values, cmap="viridis", vmin=.5, vmax=1,
                         aspect="auto")
        axs[i, 3].set_xticks(range(H2.shape[1]), H2.columns)
        axs[i, 3].set_yticks(range(H2.shape[0]), H2.index)
        axs[i, 3].set_xlabel("min_samples_leaf")
        axs[i, 3].set_ylabel("max_features")
        for H_, ax in [(H, axs[i, 2]), (H2, axs[i, 3])]:
            for a in range(H_.shape[0]):
                for b in range(H_.shape[1]):
                    ax.text(b, a, f"{H_.values[a, b]:.2f}", ha="center",
                            va="center", fontsize=4.8, color="white"
                            if H_.values[a, b] < .8 else "black")
        ml = pd.read_csv(OUT / "bonus_dl" / f"{ds}_prot{PROT[ds]}_sensitivity.csv")
        H3 = ml.pivot_table(index="dropout", columns="weight_decay",
                            values="inner_bacc")
        axs[i, 4].imshow(H3.values, cmap="viridis", vmin=.5, vmax=1,
                         aspect="auto")
        for a in range(H3.shape[0]):
            for b in range(H3.shape[1]):
                axs[i, 4].text(b, a, f"{H3.values[a, b]:.2f}", ha="center",
                               va="center", fontsize=5.5, color="white"
                               if H3.values[a, b] < .8 else "black")
        axs[i, 4].set_xticks(range(H3.shape[1]), [f"{c:g}" for c in H3.columns])
        axs[i, 4].set_yticks(range(H3.shape[0]), H3.index)
        axs[i, 4].set_xlabel("weight_decay")
        axs[i, 4].set_ylabel("dropout")
        for j, t in enumerate(["LR-EN", "SVM lineer", "SVM RBF", "RF",
                               "MLP (B1)"]):
            panel(axs[i, j], f"({'abcdefghij'[5 * i + j]}) {t}")
        axs[i, 0].set_ylabel(f"{DSNAME[ds]}\nİç CV dengeli doğruluk")
        axs[i, 1].set_ylabel("")
    cb = fig.colorbar(im, ax=axs, fraction=.015, pad=.01)
    cb.set_label("İç CV dengeli doğruluk (ort.)")
    fig.suptitle("Üst satır: Golub (Protokol B), alt satır: GSE7186 (Protokol C);"
                 " değerler 25 dış kattaki iç CV ortalamalarıdır", fontsize=6.5)
    savefig(fig, "fig09_hiperparametre_duyarliligi")


def fig10(ks):
    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.9))
    j = 0
    for ds in ["golub", "gse7186"]:
        for metric in ["balanced_accuracy", "roc_auc"]:
            ax = axs[j]
            for m, nm in [("LR", "LR_EN"), ("SVM", "SVM"), ("RF", "RF")]:
                d = ks[(ks.dataset == ds) & (ks.model == m)]
                mu, sd = d[f"{metric}_mean"], d[f"{metric}_std"]
                ax.plot(d.k, mu, marker="o", ms=2.5, lw=.9, c=MCOL[nm],
                        label=MNAME[nm])
                ax.fill_between(d.k, mu - sd, np.minimum(mu + sd, 1.0),
                                color=MCOL[nm], alpha=.12, lw=0)
            ax.set_xscale("log")
            ax.set_xlabel("Seçilen gen sayısı k")
            ax.set_ylabel(METRIC_TR[metric])
            panel(ax, f"({'abcd'[j]}) {DSNAME[ds]}")
            ax.legend(frameon=False, fontsize=5, loc="lower right")
            j += 1
    fig.text(.5, -.02, "Çizgi: 25 dış kat ortalaması; gölge: ±1 std "
             "(üstten 1,0 ile sınırlı). Sabit hiperparametre: LR C=1, "
             "l1_ratio=0,5; lineer SVM C=0,1; RF 300 ağaç.", ha="center",
             fontsize=5.5)
    fig.tight_layout()
    savefig(fig, "fig10_k_performans")


def fig11(an):
    lr = pd.read_csv(OUT / "analysis" / "golub_lr_gene_importance.csv").head(20)
    rf = pd.read_csv(OUT / "analysis" / "golub_rf_gene_importance.csv").head(20)
    lg = pd.read_csv(OUT / "analysis" / "gse7186_lr_gene_importance.csv",
                     dtype={"probe": str}).head(20)
    clone = pd.read_csv(OUT / "gse7186" / "eda_discriminative_genes.csv",
                        dtype={"probe": str}).set_index("probe")["clone_id"]
    from common_utils import load_gpl4861
    gpl = load_gpl4861()["CLONE_ID"]
    lg["description"] = [str(gpl.get(p, clone.get(p, ""))) for p in lg.probe]
    ig, is_ = an["interpretability"]["golub"], an["interpretability"]["gse7186"]
    classic = set(ig.get("classic_overlap_lr_top20", []) +
                  ig.get("classic_overlap_rf_top20", []))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 3.2))

    def lab(r):
        d = str(r.get("description", ""))[:22] if "description" in r else ""
        return f"{r['probe']} {d}".strip()
    for ax, df, col, xl, title in [
            (axs[0], lr, "sel_freq_pct", "Seçilme sıklığı (%, 25 kat)",
             f"(a) Golub LR-EN (Jaccard={ig['lr_nonzero_jaccard_mean']:.2f})"),
            (axs[1], rf, "mean_impurity_imp", "Ort. impurity önemi",
             f"(b) Golub RF (Jaccard={ig['rf_top50_jaccard_mean']:.2f})"),
            (axs[2], lg, "sel_freq_pct", "Seçilme sıklığı (%, 25 kat)",
             f"(c) GSE7186 LR-EN (Jaccard={is_['lr_nonzero_jaccard_mean']:.2f})")]:
        df = df.iloc[::-1]
        if "mean_coef" in df:
            colors = [C_AML if c > 0 else C_ALL for c in df["mean_coef"]]
        else:
            colors = ["#009E73"] * len(df)
        ax.barh(range(len(df)), df[col], color=colors)
        labels = [lab(r) for _, r in df.iterrows()]
        ax.set_yticks(range(len(df)), labels, fontsize=4.6)
        for t, (_, r) in zip(ax.get_yticklabels(), df.iterrows()):
            if r["probe"] in classic:
                t.set_fontweight("bold")
        ax.set_xlabel(xl)
        panel(ax, title)
        if "mean_perm_auc_drop" in df:
            ax2 = ax.twiny()
            ax2.plot(df["mean_perm_auc_drop"], range(len(df)), "k.", ms=3)
            ax2.set_xlabel("Kat dışı perm. önemi (ΔAUC)", fontsize=5.5)
            ax2.tick_params(labelsize=5)
    fig.text(.01, -.01, "Turuncu: AML'de yüksek (pozitif katsayı), mavi: ALL'de "
             "yüksek; kalın etiket: sonvize.pdf'deki klasik Golub genleriyle "
             "örtüşme.", fontsize=5.5)
    fig.tight_layout()
    savefig(fig, "fig11_ozellik_onemi_kararlilik")


def fig12():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9))
    srcs = [("golub_protA", "(a) Golub 38/34 (A)"),
            ("golub_protB", "(b) Golub 5×5 CV (B)"),
            ("gse7186_protC", "(c) GSE7186 5×5 CV (C)")]
    for ax, (src, title) in zip(axs, srcs):
        js = json.loads((OUT / "bonus_dl" / f"{src}_loss_curves.json")
                        .read_text(encoding="utf-8"))
        curves = js["curves"] if isinstance(js, dict) else \
            [c for f in js for c in f["curves"]]
        n = max(len(c["train_loss"]) for c in curves)
        tr = np.full((len(curves), n), np.nan)
        va = np.full((len(curves), n), np.nan)
        for i, c in enumerate(curves):
            tr[i, :len(c["train_loss"])] = c["train_loss"]
            va[i, :len(c["val_loss"])] = c["val_loss"]
        ep = np.arange(1, n + 1)
        alive = np.sum(~np.isnan(va), 0)
        keep = alive >= max(3, .2 * len(curves))
        for M, col, nm in [(tr, "#0072B2", "eğitim"), (va, "#D55E00",
                                                       "iç doğrulama")]:
            mu, sd = np.nanmean(M, 0)[keep], np.nanstd(M, 0)[keep]
            ax.plot(ep[keep], mu, c=col, lw=1, label=nm)
            ax.fill_between(ep[keep], mu - sd, mu + sd, color=col, alpha=.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Ağırlıklı BCE kaybı")
        ax.legend(frameon=False)
        panel(ax, f"{title}, {len(curves)} iç eğri")
    fig.tight_layout()
    savefig(fig, "fig12_mlp_loss_egrileri")


def fig13(an):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0))
    for j, ds in enumerate(["golub", "gse7186"]):
        s = pd.DataFrame(an["rs1"][ds]["real_labels"])
        lab = [f"{r.model}\nk={r.k}" for r in s.itertuples()]
        x = np.arange(len(s))
        axs[j].bar(x - .2, s.bacc_leak_free, .4, color="#0072B2",
                   label="Sızıntısız")
        axs[j].bar(x + .2, s.bacc_leaky, .4, color="#D55E00",
                   label="Sızıntılı")
        axs[j].set_xticks(x, lab)
        axs[j].set_ylim(.5, 1.12)
        axs[j].set_yticks(np.arange(.5, 1.01, .1))
        axs[j].set_ylabel("Dengeli doğruluk (25 kat ort.)")
        axs[j].legend(frameon=False, loc="upper center", ncol=2)
        panel(axs[j], f"({'ab'[j]}) {DSNAME[ds]}, gerçek etiketler")
    for i, ds in enumerate(["golub", "gse7186"]):
        nl = pd.read_csv(OUT / "analysis" / f"{ds}_rs1_null_labels.csv")
        for k, (st, col) in enumerate([("leak_free", "#0072B2"),
                                       ("leaky", "#D55E00")]):
            v = nl[nl.setting == st].balanced_accuracy
            pos = i * 2.6 + k
            axs[2].boxplot([v], positions=[pos], widths=.6, patch_artist=True,
                           boxprops=dict(facecolor=col, alpha=.5),
                           showfliers=False)
            axs[2].scatter(np.full(len(v), pos), v, s=4, c=col, zorder=3)
    axs[2].axhline(.5, ls=":", c="#666666", lw=.7)
    axs[2].set_xticks([.5, 3.1], ["Golub", "GSE7186"])
    axs[2].set_ylabel("Dengeli doğruluk")
    panel(axs[2], "(c) Rastgele etiket kontrolü (10 perm.)")
    fig.tight_layout()
    savefig(fig, "fig13_rs1_sizinti")


def fig14(an, sm):
    r2 = an["rs2"]["balanced_accuracy"]
    fig, axs = plt.subplots(1, 2, figsize=(W2 * .75, 2.1))
    for m in MODELS:
        a, b = sm["golub"].loc[m], sm["gse7186"].loc[m]
        axs[0].errorbar(a.balanced_accuracy_mean, b.balanced_accuracy_mean,
                        xerr=a.balanced_accuracy_std,
                        yerr=b.balanced_accuracy_std, fmt="o", ms=4,
                        c=MCOL[m], capsize=1.5, label=MNAME[m])
    lo = min(axs[0].get_xlim()[0], axs[0].get_ylim()[0])
    axs[0].plot([lo, 1], [lo, 1], ls=":", c="#999999", lw=.7)
    axs[0].set(xlabel="Golub dengeli doğruluk (B)",
               ylabel="GSE7186 dengeli doğruluk (C)")
    axs[0].legend(frameon=False, fontsize=5)
    panel(axs[0], f"(a) Spearman ρ={r2['spearman_rho']:.2f} "
          f"(p={r2['spearman_p']:.2f})")
    for m in MODELS:
        axs[1].plot([0, 1], [r2["rank_golub"][m], r2["rank_gse7186"][m]],
                    "-o", c=MCOL[m], ms=4)
        axs[1].text(1.05, r2["rank_gse7186"][m], MNAME[m], va="center",
                    fontsize=5.5)
    axs[1].set_xticks([0, 1], ["Golub", "GSE7186"])
    axs[1].set_xlim(-.2, 1.6)
    axs[1].invert_yaxis()
    axs[1].set_ylabel("Sıra (1 = en iyi)")
    panel(axs[1], "(b) Yöntem sıralaması")
    fig.tight_layout()
    savefig(fig, "fig14_rs2_veri_setleri")


def fig15(fm, abl):
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4))
    w = .2
    for i, ds in enumerate(["golub", "gse7186"]):
        d = fm[ds].groupby("model")[["time_total_s", "time_refit_s"]].mean()
        d = d.loc[MODELS]
        x = np.arange(len(MODELS))
        axs[0].bar(x + (2 * i - 1.5) * w, d.time_total_s, w,
                   color=["#0072B2", "#E69F00"][i], alpha=.9,
                   label=f"{DSNAME[ds]} – ayar dahil")
        axs[0].bar(x + (2 * i - .5) * w, d.time_refit_s.clip(lower=1e-3), w,
                   color=["#0072B2", "#E69F00"][i], alpha=.4, hatch="///",
                   label=f"{DSNAME[ds]} – yalnız yeniden fit")
    axs[0].set_yscale("log")
    axs[0].set_xticks(range(len(MODELS)), [MNAME[m] for m in MODELS],
                      rotation=20)
    axs[0].set_ylabel("Süre / dış kat (s, log)")
    axs[0].set_ylim(top=axs[0].get_ylim()[1] * 30)
    axs[0].legend(frameon=False, fontsize=5, ncol=2, loc="upper left")
    panel(axs[0], "(a) Hesaplama maliyeti")
    VTR = {"no_clip_log2": "kırpma+log2 yok (ham)", "with_affx": "AFFX dahil",
           "expr_filter": "+ ifade filtresi", "no_var_filter":
           "varyans filtresi yok", "no_scaling": "ölçekleme yok",
           "impute_mean": "ortalama imput.", "impute_knn": "KNN imput.",
           "class_weight_none": "class_weight=None", "smote": "kat içi SMOTE",
           "sel_pca": "PCA (20 bileşen)", "sel_l1": "L1 seçimi (k=50)"}
    vs = [v for v in VTR if v in set(abl.variant)]
    y = np.arange(len(vs))
    for i, ds in enumerate(["golub", "gse7186"]):
        a = abl[abl.dataset == ds].set_index("variant")
        base = a.loc["base", "balanced_accuracy_mean"]
        delta = [a.loc[v, "balanced_accuracy_mean"] - base if v in a.index
                 else np.nan for v in vs]
        axs[1].barh(y + (i - .5) * .38, delta, .38,
                    color=["#0072B2", "#E69F00"][i],
                    label=f"{DSNAME[ds]} (temel={base:.3f})")
    axs[1].axvline(0, c="k", lw=.6)
    axs[1].set_yticks(y, [VTR[v] for v in vs])
    axs[1].invert_yaxis()
    axs[1].set_xlabel("Δ dengeli doğruluk (varyant − temel), LR k=50")
    axs[1].legend(frameon=False, fontsize=5)
    panel(axs[1], "(b) Ön işleme ablasyonu")
    fig.tight_layout()
    savefig(fig, "fig15_sure_ablasyon")


# ----------------------------------------------------------------------------
# Tablolar
# ----------------------------------------------------------------------------
def latex_table(df: pd.DataFrame, path, caption: str, label: str,
                bold_max: list[str] | None = None,
                bold_min: list[str] | None = None, fmt: str = "{:.3f}"):
    """IEEE uyumlu booktabs tablosu yazar; en iyi değerleri kalın yapar.
    Sütun değerleri 'ort ± std' metni ise karşılaştırma ortalama üzerinden."""
    def num(v):
        if isinstance(v, str) and "±" in v:
            return float(v.split("±")[0])
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan
    body = df.copy().astype(object)
    for cols, fn in [(bold_max or [], np.nanmax), (bold_min or [], np.nanmin)]:
        for c in cols:
            vals = df[c].map(num)
            best = fn(vals.values)
            for i in df.index:
                if np.isclose(vals[i], best):
                    body.loc[i, c] = f"\\textbf{{{df.loc[i, c]}}}"
    for c in body.columns:
        body[c] = body[c].map(lambda v: fmt.format(v) if isinstance(v, float)
                              else str(v).replace("_", r"\_")
                              .replace("%", r"\%").replace("±", r"$\pm$"))
    cols = " ".join(["l"] + ["c"] * (len(df.columns) - 1))
    lines = [r"\begin{table}[!t]", r"\centering", r"\caption{" + caption + "}",
             r"\label{" + label + "}", r"\scriptsize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{" + cols + "}", r"\toprule",
             " & ".join(str(c).replace("_", r"\_").replace("%", r"\%")
                        for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in body.values.tolist()]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    text = "\n".join(lines)
    # pdflatex (utf8 inputenc) için matematik sembolleri
    for a, b in [("×", r"$\times$"), ("Δ", r"$\Delta$"), ("ρ", r"$\rho$"),
                 ("≈", r"$\approx$"), ("→", r"$\rightarrow$")]:
        text = text.replace(a, b)
    path.write_text(text, encoding="utf-8")


def pm(mu, sd):
    return f"{mu:.3f} ± {sd:.3f}"


def tables(sg, ss, mA, sm, an, fm):
    TAB.mkdir(parents=True, exist_ok=True)
    # T1: veri setleri
    t1 = pd.DataFrame([
        ["Kaynak", "Kaggle crawford/gene-expression; DOI 10.1126/science.286.5439.531",
         "NCBI GEO GSE7186; DOI 10.1038/sj.leu.2404688"],
        ["Platform", "Affymetrix Hu6800 (HuGeneFL)", "GPL4861 Swegene cDNA (iki kanal)"],
        ["Ölçek", "Ham sinyal + P/A/M call", "Normalize log2 oran"],
        ["n", sg["n_samples"], ss["n_samples"]],
        ["p (modele giren)", f"{sg['n_probes'] - sg['quality']['n_affx_controls']}"
         f" (AFFX hariç)", ss["n_probes"]],
        ["Sınıflar", f"ALL {sg['class_distribution']['ALL']} / AML "
         f"{sg['class_distribution']['AML']}",
         f"B-ALL {ss['class_distribution']['B-ALL']} + T-ALL "
         f"{ss['class_distribution']['T-ALL']} / AML {ss['class_distribution']['AML']}"],
        ["Eksik (%)", f"{0.0:.2f}", f"{ss['quality']['pct_missing']:.2f}"],
        ["Negatif (%)", f"{sg['quality']['pct_negative']:.2f}",
         f"{ss['quality']['pct_negative']:.2f}"],
        ["Bölünme", "38/34 + 5×5 CV", "5×5 CV"]],
        columns=["Özellik", "Golub", "GSE7186"])
    t1.to_csv(TAB / "tab01_veri_setleri.csv", index=False)
    latex_table(t1, TAB / "tab01_veri_setleri.tex",
                "Veri setlerinin ham dosyalardan ölçülen özeti", "tab:data")
    # T2: ana metrik tablosu
    rows = []
    for _, r in mA.set_index("model").loc[MODELS].reset_index().iterrows():
        rows.append({"Protokol": "Golub 38/34", "Model": MNAME[r.model],
                     **{METRIC_TR[m]: f"{r[m]:.3f}" for m in METRICS}})
    for ds, nm in [("golub", "Golub 5×5"), ("gse7186", "GSE7186 5×5")]:
        s = sm[ds]
        for m in MODELS:
            rows.append({"Protokol": nm, "Model": MNAME[m],
                         **{METRIC_TR[k]: pm(s.loc[m, f"{k}_mean"],
                                             s.loc[m, f"{k}_std"])
                            for k in METRICS}})
    t2 = pd.DataFrame(rows)
    t2.to_csv(TAB / "tab02_ana_metrikler.csv", index=False)
    full = []
    for _, r in mA.iterrows():
        full.append({"protocol": "A", "model": r.model, **{
            f"{m}{s}": r[f"{m}{s}"] for m in METRICS
            for s in ["", "_ci_lo", "_ci_hi"]}})
    for ds, p in [("golub", "B"), ("gse7186", "C")]:
        for m in MODELS:
            full.append({"protocol": p, "model": m, **{
                f"{k}{s}": sm[ds].loc[m, f"{k}{t}"]
                for k in METRICS for s, t in
                [("", "_mean"), ("_std", "_std"), ("_ci_lo", "_ci_lo"),
                 ("_ci_hi", "_ci_hi")]}})
    pd.DataFrame(full).to_csv(TAB / "tab02_ana_metrikler_ci95.csv",
                              index=False)
    for nm, sub in t2.groupby("Protokol", sort=False):
        tag = {"Golub 38/34": "A", "Golub 5×5": "B", "GSE7186 5×5": "C"}[nm]
        cols = ["Model"] + [METRIC_TR[m] for m in METRICS]
        latex_table(sub[cols].reset_index(drop=True),
                    TAB / f"tab02_metrikler_prot{tag}.tex",
                    f"{nm}: zorunlu metrikler"
                    + ("" if tag == "A" else " (25 dış kat, ort. $\\pm$ std)"),
                    f"tab:metrics{tag}", bold_max=cols[1:])
    # T3: arama uzayı ve seçilen değerler
    space = json.loads((OUT / "golub" / "search_space.json").read_text("utf-8"))
    dlc = json.loads((OUT / "bonus_dl" / "config.json").read_text("utf-8"))
    pA = pd.read_csv(OUT / "golub" / "protA_best_params.csv").set_index("model")
    pA_dl = pd.read_csv(OUT / "bonus_dl" / "golub_protA_metrics.csv")
    pt = {ds: params_table(ds) for ds in ["golub", "gse7186"]}

    def mode(ds, model, key):
        d = pt[ds]
        vals = [json.loads(s).get(key) for s in d[d.model == model].best_params]
        vals = [str(v) for v in vals if v is not None]
        if not vals:
            return "-"
        vc = pd.Series(vals).value_counts()
        return f"{vc.index[0]} ({vc.iloc[0]}/25)"
    rows = []
    for model, grid in space.items():
        if grid is None:
            rows.append([MNAME[model], "(ayar yok)", "-", "-", "-", "-", "-"])
            continue
        grids = grid if isinstance(grid, list) else [grid]
        keys = []
        for g in grids:
            keys += [k for k in g if k not in keys]
        for k in keys:
            vals = sorted({str(v) for g in grids for v in g.get(k, [])})
            scale = "log" if k in ("clf__C", "clf__gamma") else "doğrusal/kat."
            a = json.loads(pA.loc[model, "best_params"]).get(k, "-")
            rows.append([MNAME[model], k.replace("clf__", "").replace(
                "select__", ""), ", ".join(vals), scale, str(a),
                mode("golub", model, k), mode("gse7186", model, k)])
    dla = json.loads(pA_dl.best_params.iloc[0])
    for k, v in dlc["grid"].items():
        rows.append(["MLP (B1)", k, ", ".join(map(str, v)),
                     "log" if k == "weight_decay" else "kat.", str(dla[k]),
                     mode("golub", "MLP", k), mode("gse7186", "MLP", k)])
    rows.append(["MLP (B1)", "epochs (early stop, iç kat)",
                 f"1–{dlc['max_epochs']}, patience={dlc['patience']}", "-",
                 str(dla["epochs"]), mode("golub", "MLP", "epochs"),
                 mode("gse7186", "MLP", "epochs")])
    t3 = pd.DataFrame(rows, columns=["Model", "Parametre", "Aralık", "Ölçek",
                                     "Seçilen (A)", "En sık (B)",
                                     "En sık (C)"])
    t3.to_csv(TAB / "tab03_arama_uzayi.csv", index=False)
    latex_table(t3, TAB / "tab03_arama_uzayi.tex",
                "Hiperparametre arama uzayı (GridSearch, iç 3-kat) ve seçilen "
                "değerler", "tab:hp")
    # T4: istatistiksel testler
    rows = []
    for ds in ["golub", "gse7186"]:
        pw = pd.read_csv(OUT / "analysis" / f"{ds}_pairwise_tests.csv")
        pw = pw[pw.metric == "balanced_accuracy"]
        for r in pw.itertuples():
            rows.append([DSNAME[ds], f"{MNAME[r.model_a]} – {MNAME[r.model_b]}",
                         f"{r.mean_diff:+.3f}", f"{r.wilcoxon_p:.4f}",
                         f"{r.wilcoxon_p_holm:.4f}", f"{r.rank_biserial:+.2f}",
                         f"{r.nb_p_holm:.4f}"])
    t4 = pd.DataFrame(rows, columns=["Veri", "Karşılaştırma", "ΔBAcc",
                                     "Wilcoxon p", "Holm p", "r_rb",
                                     "NB-t Holm p"])
    t4.to_csv(TAB / "tab04_istatistik_testleri.csv", index=False)
    latex_table(t4, TAB / "tab04_istatistik_testleri.tex",
                "Dengeli doğrulukta ikili Wilcoxon (Holm) ve Nadeau-Bengio "
                "düzeltmeli t-testi; Friedman p: Golub "
                f"{an['stats_golub']['balanced_accuracy']['friedman_p']:.3g}, "
                f"GSE7186 {an['stats_gse7186']['balanced_accuracy']['friedman_p']:.3g}",
                "tab:stats")
    # T5: RS1
    rows = []
    for ds in ["golub", "gse7186"]:
        for r in an["rs1"][ds]["real_labels"]:
            rows.append([DSNAME[ds], r["model"], r["k"], r["bacc_leak_free"],
                         r["bacc_leaky"], r["delta_bacc"], r["wilcoxon_p"]])
        nl = an["rs1"][ds]["null_labels_mean"]
        rows.append([DSNAME[ds], "LR (rastgele etiket)", 10,
                     nl["leak_free"]["balanced_accuracy"],
                     nl["leaky"]["balanced_accuracy"],
                     nl["leaky"]["balanced_accuracy"]
                     - nl["leak_free"]["balanced_accuracy"], np.nan])
    t5 = pd.DataFrame(rows, columns=["Veri", "Model", "k", "BAcc sızıntısız",
                                     "BAcc sızıntılı", "Δ", "Wilcoxon p"])
    t5.to_csv(TAB / "tab05_rs1_sizinti.csv", index=False)
    latex_table(t5.fillna("-"), TAB / "tab05_rs1_sizinti.tex",
                "RS1: sızıntılı ve sızıntısız öznitelik seçimi (aynı 25 kat)",
                "tab:rs1")
    # T6: ablasyon + k taraması
    abl = pd.read_csv(OUT / "analysis" / "preprocessing_ablation.csv")
    t6 = abl.assign(**{
        "BAcc": [pm(a, b) for a, b in zip(abl.balanced_accuracy_mean,
                                          abl.balanced_accuracy_std)],
        "ROC-AUC": [pm(a, b) for a, b in zip(abl.roc_auc_mean, abl.roc_auc_std)],
        "F1": [pm(a, b) for a, b in zip(abl.f1_mean, abl.f1_std)]})[
        ["dataset", "variant", "BAcc", "ROC-AUC", "F1"]]
    t6.to_csv(TAB / "tab06_onisleme_ablasyonu.csv", index=False)
    latex_table(t6, TAB / "tab06_onisleme_ablasyonu.tex",
                "Ön işleme ablasyonu (LR-EN, C=1, l1\\_ratio=0,5, k=50)",
                "tab:abl")
    ks = pd.read_csv(OUT / "analysis" / "k_sweep.csv")
    t7 = ks.pivot_table(index=["dataset", "model"], columns="k",
                        values="balanced_accuracy_mean").reset_index()
    t7.columns = [str(c) for c in t7.columns]
    t7.to_csv(TAB / "tab07_k_taramasi.csv", index=False)
    latex_table(t7, TAB / "tab07_k_taramasi.tex",
                "k taraması: dengeli doğruluk (25 kat ort.)", "tab:k")
    # T8: süre
    rows = []
    for ds in ["golub", "gse7186"]:
        d = fm[ds].groupby("model")[["time_total_s", "time_refit_s"]].agg(
            ["mean", "sum"])
        for m in MODELS:
            rows.append([DSNAME[ds], MNAME[m], d.loc[m, ("time_total_s", "mean")],
                         d.loc[m, ("time_refit_s", "mean")],
                         d.loc[m, ("time_total_s", "sum")]])
    t8 = pd.DataFrame(rows, columns=["Veri", "Model", "Ayar dahil (s/kat)",
                                     "Yalnız fit (s/kat)", "Toplam 25 kat (s)"])
    t8.to_csv(TAB / "tab08_calisma_suresi.csv", index=False)
    latex_table(t8, TAB / "tab08_calisma_suresi.tex",
                "Çalışma süresi (CPU; ayar dahil / hariç)", "tab:time",
                fmt="{:.2f}")
    # T9: önemli genler
    g = pd.read_csv(OUT / "analysis" / "golub_lr_gene_importance.csv").head(20)
    t9 = g[["probe", "description", "sel_freq_pct", "mean_coef",
            "mean_perm_auc_drop"]].copy()
    t9["description"] = t9["description"].astype(str).str[:40]
    t9.to_csv(TAB / "tab09_onemli_genler_golub.csv", index=False)
    latex_table(t9, TAB / "tab09_onemli_genler_golub.tex",
                "Golub LR-EN: katlar arası en sık seçilen 20 gen", "tab:genes")
    return len(list(TAB.glob("*.tex")))


# ----------------------------------------------------------------------------
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    Xg, yg, split, _ = load_golub()
    Xs, ys, sub = load_gse7186()
    golub, gse = (Xg, yg, split), (Xs, ys, sub)
    sg = json.loads((OUT / "golub" / "eda_summary.json").read_text("utf-8"))
    ss = json.loads((OUT / "gse7186" / "eda_summary.json").read_text("utf-8"))
    an = json.loads((OUT / "analysis" / "analysis_results.json")
                    .read_text("utf-8"))
    eg = pd.read_csv(OUT / "golub" / "eda_embeddings.csv")
    es = pd.read_csv(OUT / "gse7186" / "eda_embeddings.csv")
    fm = {ds: fold_metrics(ds) for ds in ["golub", "gse7186"]}
    pr = {ds: predictions(ds) for ds in ["golub", "gse7186"]}
    sm = {ds: pd.read_csv(OUT / "analysis" / f"{ds}_cv_summary.csv")
          .set_index("model") for ds in ["golub", "gse7186"]}
    mA, prA = protA()
    ks = pd.read_csv(OUT / "analysis" / "k_sweep.csv")
    abl = pd.read_csv(OUT / "analysis" / "preprocessing_ablation.csv")

    fig01(golub, gse)
    fig02()
    fig03(golub, gse, sg["descriptive"], ss["descriptive_log_ratio"]["all"])
    fig04(eg, es, sg, ss)
    fig05(golub, gse)
    fig06(fm)
    fig07(prA, pr)
    fig08(prA, pr)
    fig09()
    fig10(ks)
    fig11(an)
    fig12()
    fig13(an)
    fig14(an, sm)
    fig15(fm, abl)
    n_tex = tables(sg, ss, mA, sm, an, fm)

    # ---------------- results_summary.json (tek sayı kaynağı) ----------------
    A = mA.set_index("model")
    res = {
        "data": {"golub": {k: sg[k] for k in ["n_samples", "n_probes"]}
                 | {"quality": sg["quality"],
                    "class_distribution": sg["class_distribution"]},
                 "gse7186": {k: ss[k] for k in
                             ["n_samples", "n_probes", "n_normal_bm_removed",
                              "cross_platform_mapping_possible",
                              "gpl4861_n_spots"]}
                 | {"quality": ss["quality"],
                    "class_distribution": ss["class_distribution"]}},
        "protocol_A_golub_38_34": {m: {k: float(A.loc[m, k]) for k in
                                       METRICS + [f"{x}_ci_{s}" for x in
                                                  METRICS for s in
                                                  ["lo", "hi"]]}
                                   for m in MODELS},
        "protocol_B_golub_5x5": {m: {k: float(sm["golub"].loc[m, f"{k}_{s}"])
                                     for k in METRICS for s in
                                     ["mean", "std", "ci_lo", "ci_hi"]
                                     } for m in MODELS},
        "protocol_C_gse7186_5x5": {m: {k: float(
            sm["gse7186"].loc[m, f"{k}_{s}"]) for k in METRICS for s in
            ["mean", "std", "ci_lo", "ci_hi"]} for m in MODELS},
        "friedman": {ds: {m: an[f"stats_{ds}"][m]["friedman_p"]
                          for m in ["balanced_accuracy", "roc_auc", "f1"]}
                     for ds in ["golub", "gse7186"]},
        "rs1": an["rs1"], "rs2": an["rs2"],
        "interpretability": an["interpretability"],
        "n_figures": len(list(FIG.glob("fig*.png"))), "n_latex_tables": n_tex,
    }
    # metrik anahtarlarını düzleştir (ör. accuracy_mean)
    for p in ["protocol_B_golub_5x5", "protocol_C_gse7186_5x5"]:
        res[p] = {m: {f"{k}_{s}": float(
            sm["golub" if "golub" in p else "gse7186"].loc[m, f"{k}_{s}"])
            for k in METRICS for s in ["mean", "std", "ci_lo", "ci_hi"]}
            for m in MODELS}
    save_json(res, OUT / "results_summary.json")

    # ---------------- şekil yorumları ----------------
    b, c = res["protocol_B_golub_5x5"], res["protocol_C_gse7186_5x5"]
    best_b = max(MODELS[1:], key=lambda m: b[m]["balanced_accuracy_mean"])
    best_c = max(MODELS[1:], key=lambda m: c[m]["balanced_accuracy_mean"])
    r1 = pd.DataFrame(an["rs1"]["golub"]["real_labels"])
    nl = an["rs1"]["golub"]["null_labels_mean"]
    r2 = an["rs2"]["balanced_accuracy"]
    ig = an["interpretability"]["golub"]
    # --- veri güdümlü yorum parçaları (elle sayı yok) ---
    err = {}
    for ds in ["golub", "gse7186"]:
        d = pr[ds]
        ml = d[d.model.isin(["LR_EN", "SVM", "RF", "MLP"])]
        err[ds] = (int(((ml.y == 1) & (ml.pred == 0)).sum()),
                   int(((ml.y == 0) & (ml.pred == 1)).sum()),
                   int((d[d.model == "DT_baseline"].y != d[d.model ==
                                                           "DT_baseline"].pred).sum()))
    inner = _inner("golub")
    lrC = inner[inner.model == "LR_EN"].groupby("clf__C").mean_inner_bacc.mean()
    svC = inner[(inner.model == "SVM") & (inner.clf__kernel == "linear")] \
        .groupby("clf__C").mean_inner_bacc.mean()
    bestk = {(r.dataset, r.model): r.k for r in ks.loc[ks.groupby(
        ["dataset", "model"]).balanced_accuracy_mean.idxmax()].itertuples()}
    ep = {ds: float(np.median([json.loads(s)["epochs"] for s in params_table(
        ds).query("model == 'MLP'").best_params])) for ds in ["golub",
                                                              "gse7186"]}
    es_rate = {}
    for ds in ["golub", "gse7186"]:
        js = json.loads((OUT / "bonus_dl" / f"{ds}_prot{PROT[ds]}_loss_curves"
                         ".json").read_text(encoding="utf-8"))
        lens = [len(c["val_loss"]) for f in js for c in f["curves"]]
        es_rate[ds] = 100 * np.mean(np.array(lens) < 100)
    tmean = fm["gse7186"].groupby("model").time_total_s.mean()
    ab = abl.set_index(["dataset", "variant"]).balanced_accuracy_mean
    worst = {ds: min(((v, ab[(ds, v)] - ab[(ds, "base")]) for (d_, v) in ab.index
                      if d_ == ds and v != "base"), key=lambda t: t[1])
             for ds in ["golub", "gse7186"]}
    CAPTIONS.update({
        "fig06": (f"Golub 5×5 CV'de en yüksek ortalama dengeli doğruluk "
                  f"{MNAME[best_b]} ile elde edildi "
                  f"({b[best_b]['balanced_accuracy_mean']:.3f} ± "
                  f"{b[best_b]['balanced_accuracy_std']:.3f}); GSE7186'da "
                  f"{MNAME[best_c]} öndedir "
                  f"({c[best_c]['balanced_accuracy_mean']:.3f}). Kat dağılımı "
                  f"en geniş model Golub'da "
                  f"{MNAME[max(MODELS, key=lambda m: b[m]['balanced_accuracy_std'])]}"
                  f", GSE7186'da "
                  f"{MNAME[max(MODELS, key=lambda m: c[m]['balanced_accuracy_std'])]}"
                  "'dir."),
        "fig07": (f"Golub 38/34 testinde LR-EN ROC-AUC "
                  f"{res['protocol_A_golub_38_34']['LR_EN']['roc_auc']:.3f}, "
                  f"CV'de {b['LR_EN']['roc_auc_mean']:.3f}; azınlık sınıfı "
                  f"(AML) için PR-AUC Golub CV'de {b['LR_EN']['pr_auc_mean']:.3f}"
                  f", GSE7186'da {c['LR_EN']['pr_auc_mean']:.3f} olup ayrıştırma "
                  "gücü eşik seçiminden bağımsız olarak yüksektir."),
        "fig08": (f"5×5 CV'de (5 tekrar toplamı) LR-EN/SVM/RF/MLP Golub'da "
                  f"{err['golub'][0]} AML→ALL ve {err['golub'][1]} ALL→AML, "
                  f"GSE7186'da {err['gse7186'][0]} AML→ALL ve "
                  f"{err['gse7186'][1]} ALL→AML hatası yaptı; DT referansı tek "
                  f"başına sırasıyla {err['golub'][2]} ve {err['gse7186'][2]} "
                  "hata ile en zayıf modeldir."),
        "fig09": (f"Golub'da LR-EN iç CV dengeli doğruluğu C={lrC.index[0]:g} "
                  f"için {lrC.iloc[0]:.3f} (aşırı ceza → yüksek bias), en iyi "
                  f"C={lrC.idxmax():g} için {lrC.max():.3f}'tür; lineer SVM'de "
                  f"C aralığındaki ortalama değişim {svC.min():.3f}–"
                  f"{svC.max():.3f} arasındadır."),
        "fig10": ("k taramasında en yüksek dengeli doğruluk Golub'da LR/SVM/RF "
                  f"için k={bestk[('golub', 'LR')]}/{bestk[('golub', 'SVM')]}/"
                  f"{bestk[('golub', 'RF')]}, GSE7186'da "
                  f"k={bestk[('gse7186', 'LR')]}/{bestk[('gse7186', 'SVM')]}/"
                  f"{bestk[('gse7186', 'RF')]} ile elde edildi; az sayıda gen "
                  "yüksek başarım için yeterlidir."),
        "fig11": (f"LR-EN'in sıfır olmayan gen kümeleri katlar arasında ort. "
                  f"Jaccard {ig['lr_nonzero_jaccard_mean']:.2f} ile kısmen "
                  f"kararlıdır; ilk 20 genin "
                  f"{len(ig.get('classic_overlap_lr_top20', []))}'i "
                  "sonvize.pdf'deki klasik Golub genleriyle örtüşür."),
        "fig12": (f"İç doğrulama kaybı eğitim kaybını yakından izler; early "
                  f"stopping (patience=12) iç eğrilerin Golub'da %{es_rate['golub']:.0f}"
                  f", GSE7186'da %{es_rate['gse7186']:.0f}'inde 100 epoch'tan "
                  f"önce tetiklendi. Seçilen medyan epoch sayısı Golub'da "
                  f"{ep['golub']:.0f}, GSE7186'da {ep['gse7186']:.0f}'dir; "
                  "doğrulama kaybının artmaması, güçlü düzenlileştirme "
                  "(dropout + weight decay) altında belirgin ezberleme "
                  "olmadığını gösterir."),
        "fig13": (f"Rastgele etiketlerde sızıntılı seçim dengeli doğruluğu "
                  f"{nl['leaky']['balanced_accuracy']:.3f}'e şişirirken "
                  f"sızıntısız pipeline {nl['leak_free']['balanced_accuracy']:.3f}"
                  f" (şans düzeyi) verir; gerçek etiketlerde ortalama fark "
                  f"{r1.delta_bacc.mean():+.3f}'tür."),
        "fig14": (f"Yöntem sıralamasının iki veri seti arasındaki Spearman "
                  f"korelasyonu ρ={r2['spearman_rho']:.2f} (p="
                  f"{r2['spearman_p']:.2f}); 5 yöntemle test gücü düşüktür."),
        "fig15": (f"GSE7186'da dış kat başına ayar dahil süre en yüksek "
                  f"{MNAME[tmean.idxmax()]} ({tmean.max():.1f} s), en düşük "
                  f"{MNAME[tmean.idxmin()]} ({tmean.min():.2f} s) modelindedir. "
                  f"Ablasyonda en büyük düşüş Golub'da '{worst['golub'][0]}' "
                  f"({worst['golub'][1]:+.3f}), GSE7186'da "
                  f"'{worst['gse7186'][0]}' ({worst['gse7186'][1]:+.3f}) "
                  "varyantında görüldü."),
    })
    md = ["# Şekil yorumları (otomatik üretilmiştir; sayılar "
          "results_summary.json ile aynıdır)", ""]
    for k in sorted(CAPTIONS):
        md += [f"**{k}** — {CAPTIONS[k]}", ""]
    (FIG / "sekil_yorumlari.md").write_text("\n".join(md), encoding="utf-8")
    n_fig = len(list(FIG.glob("fig*.png")))
    assert n_fig == 15 and len(list(FIG.glob("fig*.pdf"))) == 15
    log.info("07 tamam: %d şekil, %d LaTeX tablo", n_fig, n_tex)


if __name__ == "__main__":
    main()
