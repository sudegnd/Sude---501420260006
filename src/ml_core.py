"""ML çekirdeği: model tanımları, arama uzayları ve Nested CV yürütücüsü.

03_golub_models.py ve 04_gse7186_models.py bu modülü kullanır; böylece iki veri
setinde aynı modeller, aynı arama uzayları, aynı dış katlar ve aynı çıktı şeması
kullanılır.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common_utils import (METRICS, OUT, _inf_to_nan, bootstrap_ci,
                          compute_metrics, inner_cv, make_pipeline,
                          outer_folds, save_json, selected_feature_mask,
                          summarize_folds)

K_GRID = [20, 50, 100, 250]
MODEL_ORDER = ["DT_baseline", "LR_EN", "SVM", "RF"]


def build_model(name: str, dataset: str, seed: int):
    """(pipeline, param_grid) döndürür.

    KRİTİK BLOK 5 — bias–variance etkisi:
      * LR: C küçüldükçe ceza artar -> katsayılar küçülür / sıfırlanır
        (yüksek bias, düşük varyans); l1_ratio=1 saf L1 (seyrek gen seçimi),
        0.5 Elastic Net (ilişkili genlerde kararlı seçim).
      * SVM: C büyüdükçe marjin daralır, eğitim hatası azalır, varyans artar;
        RBF'de gamma büyüdükçe karar sınırı yerelleşir (aşırı öğrenme riski).
      * RF: max_features küçüldükçe ağaçlar arası korelasyon -> varyans düşer;
        min_samples_leaf / max_depth model karmaşıklığını sınırlar (bias artar).
      * SelectKBest k: küçük k bias'ı, büyük k (p >> n) varyansı artırır.
    """
    if name == "DT_baseline":
        # Yönergedeki modül referansı: INF -> ortalama ile doldurma + karar
        # ağacı; ayar yok (başlangıç referansı, ayrı satırda raporlanır).
        pipe = Pipeline([
            ("inf2nan", FunctionTransformer(_inf_to_nan)),
            ("impute", SimpleImputer(strategy="mean")),
            ("clf", DecisionTreeClassifier(random_state=seed))])
        return pipe, None
    if name == "LR_EN":
        clf = LogisticRegression(solver="saga", l1_ratio=1.0,
                                 class_weight="balanced", max_iter=20000,
                                 tol=1e-4, random_state=seed)
        grid = {"select__k": K_GRID, "clf__C": np.logspace(-2, 2, 5).tolist(),
                "clf__l1_ratio": [0.5, 1.0]}
        return make_pipeline(dataset, clf, k=50), grid
    if name == "SVM":
        clf = SVC(kernel="linear", class_weight="balanced", random_state=seed)
        grid = [{"select__k": K_GRID, "clf__kernel": ["linear"],
                 "clf__C": np.logspace(-3, 1, 5).tolist()},
                {"select__k": K_GRID, "clf__kernel": ["rbf"],
                 "clf__C": np.logspace(-1, 3, 5).tolist(),
                 "clf__gamma": ["scale", 1e-4, 1e-3, 1e-2]}]
        return make_pipeline(dataset, clf, k=50), grid
    if name == "RF":
        clf = RandomForestClassifier(class_weight="balanced", n_jobs=1,
                                     random_state=seed)
        grid = {"clf__n_estimators": [200, 500],
                "clf__max_features": ["sqrt", "log2", 0.05],
                "clf__min_samples_leaf": [1, 3],
                "clf__max_depth": [None, 5]}
        # RF ölçeklemeye duyarsızdır; ön işleme yine aynı (adil karşılaştırma),
        # öznitelik seçimi yerine max_features ile rastgele alt uzay kullanır.
        return make_pipeline(dataset, clf, k=None), grid
    raise ValueError(name)


def model_score(est, X) -> np.ndarray:
    """ROC/PR için sürekli skor: SVC'de decision_function, diğerlerinde
    pozitif sınıf (AML) olasılığı."""
    if hasattr(est, "predict_proba") and not isinstance(
            est[-1] if isinstance(est, Pipeline) else est, SVC):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)


def search_space_json(grid) -> str:
    return json.dumps(grid, default=str)


def _fit(name, dataset, seed, Xtr, ytr):
    """İç döngü hiperparametre ayarı (GridSearchCV, 3-kat Stratified,
    balanced_accuracy) + en iyi ayarla dış eğitim katında yeniden fit."""
    pipe, grid = build_model(name, dataset, seed)
    t0 = time.perf_counter()
    if grid is None:
        pipe.fit(Xtr, ytr)
        total = time.perf_counter() - t0
        return pipe, {}, total, total, None
    gs = GridSearchCV(pipe, grid, scoring="balanced_accuracy",
                      cv=inner_cv(seed), n_jobs=-1, refit=True,
                      error_score="raise")
    gs.fit(Xtr, ytr)
    total = time.perf_counter() - t0
    cvres = pd.DataFrame({"params": [json.dumps(p, default=str)
                                     for p in gs.cv_results_["params"]],
                          "mean_inner_bacc": gs.cv_results_["mean_test_score"],
                          "std_inner_bacc": gs.cv_results_["std_test_score"]})
    return gs.best_estimator_, gs.best_params_, total, gs.refit_time_, cvres


def _feature_info(name, est, X_cols, Xte, yte, seed) -> dict:
    """Yorumlanabilirlik: seçilen genler, L1/EN katsayıları, RF önemleri ve
    dış test katında permütasyon önemi (kat dışı; ROC-AUC düşüşü).

    Tüm ön işleme adımları sütun bazlıdır (imputasyon, kırpma/log2, filtre,
    ölçekleme, SelectKBest); bu nedenle test katını son sınıflandırıcıya kadar
    bir kez dönüştürüp sütun permütasyonu yapmak, ham uzayda permütasyona
    eşdeğerdir ve çok daha hızlıdır.
    """
    if name not in ("LR_EN", "RF"):
        return {}
    mask = selected_feature_mask(est, len(X_cols))
    probes = np.asarray(X_cols)[mask]
    T = est[:-1].transform(Xte)
    clf = est[-1]
    assert T.shape[1] == len(probes)
    info = {"selected": probes.tolist()}
    if name == "LR_EN":
        coef = clf.coef_.ravel()
        info["coef"] = coef.tolist()
        info["n_iter"] = int(np.max(clf.n_iter_))
        info["converged"] = bool(np.max(clf.n_iter_) < clf.max_iter)
        cand = np.flatnonzero(coef != 0)
    else:
        imp = clf.feature_importances_
        top = np.argsort(imp)[::-1][:50]
        info["rf_top50"] = probes[top].tolist()
        info["rf_top50_imp"] = imp[top].tolist()
        cand = top
    rng = np.random.default_rng(seed)
    base = roc_auc_score(yte, clf.predict_proba(T)[:, 1]) \
        if len(np.unique(yte)) == 2 else np.nan
    pim = {}
    for j in cand:
        drops = []
        for _ in range(10):
            Tp = T.copy()
            Tp[:, j] = rng.permutation(Tp[:, j])
            drops.append(base - roc_auc_score(yte, clf.predict_proba(Tp)[:, 1]))
        pim[str(probes[j])] = float(np.mean(drops))
    info["perm_importance_auc_drop"] = pim
    return info


def run_protocol_A(X: pd.DataFrame, y: pd.Series, split: pd.Series, log):
    """Protokol A: ayar yalnız 38 eğitimde; 34 bağımsız test YALNIZ 1 kez."""
    dst = OUT / "golub"
    tr, te = (split == "train").values, (split == "test").values
    preds, mets, params, cvs = [], [], [], []
    for name in MODEL_ORDER:
        est, bp, t_tot, t_refit, cvres = _fit(name, "golub", 42,
                                              X.values[tr], y.values[tr])
        t0 = time.perf_counter()
        pred = est.predict(X.values[te])     # tek ve son kullanım
        score = model_score(est, X.values[te])
        t_pred = time.perf_counter() - t0
        m = compute_metrics(y.values[te], pred, score)
        ci = bootstrap_ci(y.values[te], pred, score)
        m.update({f"{k}_ci_lo": v[0] for k, v in ci.items()})
        m.update({f"{k}_ci_hi": v[1] for k, v in ci.items()})
        m.update({"model": name, "time_total_s": t_tot,
                  "time_refit_s": t_refit, "time_predict_s": t_pred})
        mets.append(m)
        preds.append(pd.DataFrame({"model": name, "id": X.index[te],
                                   "y": y.values[te], "pred": pred,
                                   "score": score}))
        params.append({"model": name, "protocol": "A",
                       "best_params": json.dumps(bp, default=str)})
        if cvres is not None:
            cvs.append(cvres.assign(model=name))
        log.info("[A] %-11s BAcc=%.3f AUC=%.3f (%.1fs)", name,
                 m["balanced_accuracy"], m["roc_auc"], t_tot)
    pd.DataFrame(mets).to_csv(dst / "protA_metrics.csv", index=False)
    pd.concat(preds).to_csv(dst / "protA_predictions.csv", index=False)
    pd.DataFrame(params).to_csv(dst / "protA_best_params.csv", index=False)
    pd.concat(cvs).to_csv(dst / "protA_inner_cv_results.csv", index=False)


def run_nested_cv(dataset: str, X: pd.DataFrame, y: pd.Series,
                  groups: pd.Series, log, protocol: str) -> None:
    """Protokol B/C: 5 tekrar x 5 kat dış Nested Stratified CV.

    KRİTİK BLOK 4: Dış döngü (outer_folds) yalnız yansız değerlendirme içindir;
    iç döngü (GridSearchCV, inner_cv) hiperparametreleri yalnız dış EĞİTİM
    katının içinde seçer. Dış test katı ne ayarda ne erken durdurmada kullanılır.
    Tüm modeller diske kaydedilmiş aynı dış kat indekslerini kullanır.
    """
    dst = OUT / dataset
    folds = outer_folds(y, dataset)
    Xv, yv = X.values, y.values
    preds, mets, params, cvs, feats = [], [], [], [], {}
    for name in MODEL_ORDER:
        feats[name] = []
        for fd in folds:
            tr, te = np.array(fd["train_idx"]), np.array(fd["test_idx"])
            assert len(np.intersect1d(tr, te)) == 0
            est, bp, t_tot, t_refit, cvres = _fit(name, dataset, fd["seed"],
                                                  Xv[tr], yv[tr])
            pred = est.predict(Xv[te])
            score = model_score(est, Xv[te])
            m = compute_metrics(yv[te], pred, score)
            key = {"model": name, "repeat": fd["repeat"], "fold": fd["fold"],
                   "seed": fd["seed"]}
            mets.append({**key, **m, "time_total_s": t_tot,
                         "time_refit_s": t_refit})
            preds.append(pd.DataFrame({**key, "id": X.index[te],
                                       "group": groups.values[te],
                                       "y": yv[te], "pred": pred,
                                       "score": score}))
            params.append({**key, "best_params": json.dumps(bp, default=str)})
            if cvres is not None:
                cvs.append(cvres.assign(**key))
            fi = _feature_info(name, est, X.columns, Xv[te], yv[te],
                               fd["seed"])
            if fi:
                feats[name].append({**key, **fi})
        dfm = pd.DataFrame(mets)
        dfm = dfm[dfm.model == name]
        log.info("[%s] %-11s BAcc=%.3f±%.3f AUC=%.3f (%.0fs)", protocol, name,
                 dfm.balanced_accuracy.mean(), dfm.balanced_accuracy.std(),
                 dfm.roc_auc.mean(), dfm.time_total_s.sum())
    fold_df = pd.DataFrame(mets)
    fold_df.to_csv(dst / f"prot{protocol}_fold_metrics.csv", index=False)
    summarize_folds(fold_df, ["model"]).to_csv(
        dst / f"prot{protocol}_summary.csv", index=False)
    pd.concat(preds).to_csv(dst / f"prot{protocol}_predictions.csv",
                            index=False)
    pd.DataFrame(params).to_csv(dst / f"prot{protocol}_best_params.csv",
                                index=False)
    pd.concat(cvs).to_csv(dst / f"prot{protocol}_inner_cv_results.csv",
                          index=False)
    save_json(feats, dst / f"prot{protocol}_feature_info.json")
    space = {}
    for name in MODEL_ORDER:
        _, g = build_model(name, dataset, 42)
        space[name] = g
    save_json(space, dst / "search_space.json")
    # Bütünlük kontrolü: her model 25 kat x tüm örnekler (5 tekrar)
    pr = pd.concat(preds)
    assert len(fold_df) == len(MODEL_ORDER) * len(folds)
    assert (pr.groupby("model").size() == 5 * len(y)).all()
    assert fold_df[METRICS].notna().all().all()
