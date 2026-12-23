"""Bonus B1: PyTorch MLP ile derin öğrenme ve ML yöntemleriyle adil kıyas.

Mimari: Linear(k,128)-LayerNorm-ReLU-Dropout-Linear(128,32)-LayerNorm-ReLU-
Dropout-Linear(32,1); AdamW + weight_decay; pozitif sınıf (AML) ağırlıklı
BCEWithLogitsLoss. Kat içi ön işleme + SelectKBest + StandardScaler.

Protokoller: A (Golub 38/34), B (Golub 5x5), C (GSE7186 5x5) — ML modelleriyle
BİREBİR aynı dış katlar (outputs/<veri>/outer_folds.json) ve aynı tohumlar.
Çıktılar: outputs/bonus_dl/ (metrikler, tahminler, hiperparametreler, süreler,
train/val loss eğrileri).
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

from common_utils import (OUT, SEEDS, bootstrap_ci, compute_metrics,
                          get_logger, inner_cv, load_golub, load_gse7186,
                          outer_folds, preprocessing_steps, save_json,
                          summarize_folds)

log = get_logger("05_bonus_dl")
DST = OUT / "bonus_dl"
MAX_EPOCHS, PATIENCE, BATCH, LR = 100, 12, 16, 1e-3
GRID = {"k": [50, 200], "dropout": [0.3, 0.5], "weight_decay": [1e-4, 1e-2]}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(torch.nn.Module):
    """Küçük örneklem için düzenlileştirilmiş iki gizli katmanlı MLP."""

    def __init__(self, d_in: int, dropout: float):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, 128), torch.nn.LayerNorm(128),
            torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(128, 32), torch.nn.LayerNorm(32),
            torch.nn.ReLU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def prep_pipeline(dataset: str, k: int) -> Pipeline:
    """ML modelleriyle aynı sızıntısız ön işleme + SelectKBest(f_classif)."""
    return Pipeline(preprocessing_steps(dataset)
                    + [("select", SelectKBest(f_classif, k=k))])


def train_mlp(Xtr, ytr, cfg, seed, Xval=None, yval=None, n_epochs=None):
    """MLP eğitir. Xval verilirse early stopping (patience=12) yapılır.

    KRİTİK BLOK 6: Early stopping için kullanılan doğrulama kümesi her zaman
    İÇ katın doğrulama parçasıdır; dış test katı burada hiç yer almaz. Dış
    eğitim katında son model, iç katlarda bulunan epoch sayısıyla (n_epochs)
    doğrulamasız eğitilir. pos_weight = n_ALL / n_AML (yalnız eğitim parçası).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    pos_w = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1),
                         dtype=torch.float32, device=DEVICE)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model = MLP(Xtr.shape[1], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=cfg["weight_decay"])
    hist = {"train_loss": [], "val_loss": []}
    best, best_ep, best_state, wait = np.inf, 0, None, 0
    epochs = n_epochs if n_epochs else MAX_EPOCHS
    if Xval is not None:
        Xv = torch.tensor(Xval, dtype=torch.float32, device=DEVICE)
        yv = torch.tensor(yval, dtype=torch.float32, device=DEVICE)
    for ep in range(1, epochs + 1):
        model.train()
        idx = rng.permutation(len(ytr))
        tot = 0.0
        for s in range(0, len(idx), BATCH):
            b = idx[s:s + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        hist["train_loss"].append(tot / len(ytr))
        if Xval is None:
            continue
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xv), yv).item()
        hist["val_loss"].append(vl)
        if vl < best - 1e-4:
            best, best_ep, wait = vl, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist, best_ep


def predict_proba(model, X) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        z = model(torch.tensor(X, dtype=torch.float32, device=DEVICE))
    return torch.sigmoid(z).cpu().numpy()


def fit_outer(dataset, Xtr, ytr, Xte, seed):
    """Bir dış katta: iç 3-kat ile config + epoch seçimi, sonra yeniden fit."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    res = []
    for ci, cfg in enumerate(configs):
        baccs, losses, eps, curves = [], [], [], []
        for itr, iva in inner_cv(seed).split(Xtr, ytr):
            prep = prep_pipeline(dataset, cfg["k"]).fit(Xtr[itr], ytr[itr])
            A, B = prep.transform(Xtr[itr]), prep.transform(Xtr[iva])
            m, h, be = train_mlp(A, ytr[itr], cfg, seed, B, ytr[iva])
            p = predict_proba(m, B)
            baccs.append(balanced_accuracy_score(ytr[iva], p >= 0.5))
            losses.append(min(h["val_loss"]))
            eps.append(be)
            curves.append(h)
        res.append({"cfg": cfg, "bacc": np.mean(baccs),
                    "val_loss": np.mean(losses),
                    "epochs": int(max(1, np.median(eps))), "curves": curves})
    # En iyi config: iç ortalama dengeli doğruluk (eşitlikte düşük val loss)
    best = sorted(res, key=lambda r: (-r["bacc"], r["val_loss"]))[0]
    t_tune = time.perf_counter() - t0
    t1 = time.perf_counter()
    prep = prep_pipeline(dataset, best["cfg"]["k"]).fit(Xtr, ytr)
    model, hist_full, _ = train_mlp(prep.transform(Xtr), ytr, best["cfg"],
                                    seed, n_epochs=best["epochs"])
    prob = predict_proba(model, prep.transform(Xte))
    t_refit = time.perf_counter() - t1
    sens = [{**r["cfg"], "inner_bacc": r["bacc"], "inner_val_loss":
             r["val_loss"], "epochs": r["epochs"]} for r in res]
    return {"prob": prob, "best": best["cfg"], "epochs": best["epochs"],
            "inner_bacc": best["bacc"], "curves": best["curves"],
            "sensitivity": sens, "time_total_s": t_tune + t_refit,
            "time_refit_s": t_refit}


def run_cv(dataset, X, y, groups, protocol):
    folds = outer_folds(y, dataset)   # 03/04 ile aynı kayıtlı katlar (assert)
    Xv, yv = X.values, y.values
    jobs = Parallel(n_jobs=-1)(
        delayed(fit_outer)(dataset, Xv[fd["train_idx"]], yv[fd["train_idx"]],
                           Xv[fd["test_idx"]], fd["seed"] + fd["fold"])
        for fd in folds)
    mets, preds, params, curves, sens = [], [], [], [], []
    for fd, r in zip(folds, jobs):
        te = np.array(fd["test_idx"])
        pred = (r["prob"] >= 0.5).astype(int)
        key = {"model": "MLP", "repeat": fd["repeat"], "fold": fd["fold"],
               "seed": fd["seed"]}
        mets.append({**key, **compute_metrics(yv[te], pred, r["prob"]),
                     "time_total_s": r["time_total_s"],
                     "time_refit_s": r["time_refit_s"]})
        preds.append(pd.DataFrame({**key, "id": X.index[te],
                                   "group": groups.values[te], "y": yv[te],
                                   "pred": pred, "score": r["prob"]}))
        params.append({**key, "best_params": json.dumps(
            {**r["best"], "epochs": r["epochs"]})})
        curves.append({**key, "curves": r["curves"]})
        sens += [{**key, **s} for s in r["sensitivity"]]
    fold_df = pd.DataFrame(mets)
    fold_df.to_csv(DST / f"{dataset}_prot{protocol}_fold_metrics.csv",
                   index=False)
    summarize_folds(fold_df, ["model"]).to_csv(
        DST / f"{dataset}_prot{protocol}_summary.csv", index=False)
    pd.concat(preds).to_csv(DST / f"{dataset}_prot{protocol}_predictions.csv",
                            index=False)
    pd.DataFrame(params).to_csv(
        DST / f"{dataset}_prot{protocol}_best_params.csv", index=False)
    pd.DataFrame(sens).to_csv(
        DST / f"{dataset}_prot{protocol}_sensitivity.csv", index=False)
    save_json(curves, DST / f"{dataset}_prot{protocol}_loss_curves.json")
    assert len(fold_df) == 25 and fold_df.roc_auc.notna().all()
    log.info("[%s] MLP %s BAcc=%.3f±%.3f AUC=%.3f", protocol, dataset,
             fold_df.balanced_accuracy.mean(), fold_df.balanced_accuracy.std(),
             fold_df.roc_auc.mean())


def run_protocol_A():
    X, y, split, _ = load_golub()
    tr, te = (split == "train").values, (split == "test").values
    r = fit_outer("golub", X.values[tr], y.values[tr], X.values[te], 42)
    yt = y.values[te]
    pred = (r["prob"] >= 0.5).astype(int)
    m = compute_metrics(yt, pred, r["prob"])
    ci = bootstrap_ci(yt, pred, r["prob"])
    m.update({f"{k}_ci_lo": v[0] for k, v in ci.items()})
    m.update({f"{k}_ci_hi": v[1] for k, v in ci.items()})
    m.update({"model": "MLP", "time_total_s": r["time_total_s"],
              "time_refit_s": r["time_refit_s"],
              "best_params": json.dumps({**r["best"], "epochs": r["epochs"]})})
    pd.DataFrame([m]).to_csv(DST / "golub_protA_metrics.csv", index=False)
    pd.DataFrame({"model": "MLP", "id": X.index[te], "y": yt, "pred": pred,
                  "score": r["prob"]}).to_csv(
        DST / "golub_protA_predictions.csv", index=False)
    save_json({"curves": r["curves"]}, DST / "golub_protA_loss_curves.json")
    log.info("[A] MLP BAcc=%.3f AUC=%.3f", m["balanced_accuracy"],
             m["roc_auc"])


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    log.info("Torch cihazı: %s (seeds=%s)", DEVICE, SEEDS)
    save_json({"grid": GRID, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
               "batch": BATCH, "lr": LR, "device": str(DEVICE),
               "architecture": "k-128-LN-ReLU-Drop-32-LN-ReLU-Drop-1"},
              DST / "config.json")
    run_protocol_A()
    X, y, split, _ = load_golub()
    run_cv("golub", X, y, split, "B")
    Xg, yg, sub = load_gse7186()
    run_cv("gse7186", Xg, yg, sub, "C")


if __name__ == "__main__":
    main()
