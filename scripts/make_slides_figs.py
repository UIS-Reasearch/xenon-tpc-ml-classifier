# scripts/make_slides_figs.py
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# repo imports
from src.simulation import make_dataset, DT
from src.features import features_from_waves, FEATURES
from src.models import (
    train_feature_models, train_pca_logreg
)

os.makedirs("figs", exist_ok=True)

# ---------- 0) Utils plotting ----------
def _save(fig, path, dpi=200, tight=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)

# ---------- 1) Slide: Signal Generation ----------
def plot_signals_overlay(waves: np.ndarray, labels: np.ndarray):
    # pick one per class
    classes = ["S1", "S2", "SE"]
    fig, ax = plt.subplots(figsize=(8, 3))
    t = np.arange(waves.shape[1]) * DT * 1e6  # us
    for c, col in zip(classes, ["C0", "C1", "C2"]):
        w = waves[labels == c][0]
        ax.plot(t, w, label=c, lw=1.5, color=col)
    ax.set_xlabel("Time [µs]"); ax.set_ylabel("Amplitude [a.u.]")
    ax.set_title("S1/S2/SE – example waveforms")
    ax.legend(frameon=False)
    _save(fig, "figs/signals_S1_S2_SE.png")

def plot_psd_per_class(waves: np.ndarray, labels: np.ndarray):
    classes = ["S1", "S2", "SE"]
    fig, ax = plt.subplots(figsize=(8, 3))
    n = waves.shape[1]
    freqs = np.fft.rfftfreq(n, d=DT) / 1e6  # MHz
    for c, col in zip(classes, ["C0", "C1", "C2"]):
        W = np.fft.rfft(waves[labels == c][:32])  # media su 32 esempi
        psd = (np.abs(W) ** 2).mean(axis=0)
        ax.plot(freqs, psd / psd.max(), label=c, lw=1.2, color=col)
    ax.set_xlim(0, freqs.max()); ax.set_xlabel("Frequency [MHz]"); ax.set_ylabel("Norm. PSD")
    ax.set_title("Average PSD per class")
    ax.legend(frameon=False)
    _save(fig, "figs/psd_per_class.png")

# ---------- 2) Slide: Feature Correlation ----------
def plot_feature_correlation(X: np.ndarray):
    corr = np.corrcoef(X, rowvar=False)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES))); ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=90); ax.set_yticklabels(FEATURES)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Feature Correlation")
    _save(fig, "figs/feature_correlation.png")

# ---------- 3) Slide: SVM decision regions ----------
def plot_svm_decision_2d(model, X_test, y_test, feat_ix=(0,2)):
    """feat_ix: indici feature (default: area vs fwhm)."""
    if isinstance(model, Pipeline):
        scaler = model.named_steps["scaler"]
        svm = model.named_steps["svm"]
        Xt = scaler.transform(X_test)
        n_features = Xt.shape[1]
    else:
        svm = model
        Xt = X_test
        n_features = Xt.shape[1]
    X2 = Xt[:, list(feat_ix)]
    x_min, x_max = X2[:,0].min()-.1, X2[:,0].max()+.1
    y_min, y_max = X2[:,1].min()-.1, X2[:,1].max()+.1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                         np.linspace(y_min, y_max, 500))
    grid = np.zeros((xx.size, n_features))
    grid[:, feat_ix[0]] = xx.ravel()
    grid[:, feat_ix[1]] = yy.ravel()
    preds = svm.predict(grid)
    labels = np.unique(np.concatenate([y_test, preds]))
    label_to_int = {lab: i for i, lab in enumerate(labels)}
    Z = np.vectorize(label_to_int.get)(preds).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(xx, yy, Z, alpha=.25, levels=np.arange(len(labels)+1)-0.5)
    for lab in np.unique(y_test):
        pts = X2[y_test == lab]
        ax.scatter(pts[:,0], pts[:,1], s=12, label=lab)
    ax.set_xlabel(FEATURES[feat_ix[0]]); ax.set_ylabel(FEATURES[feat_ix[1]])
    ax.set_title("SVM – Decision Regions")
    ax.legend(frameon=False, ncol=3)
    _save(fig, "figs/decision_svm.png")

# ---------- 3b) Slide: SVM hyper-parameters ----------
def plot_svm_param_heatmap(
    X: np.ndarray,
    y: np.ndarray,
    Cs: np.ndarray | None = None,
    gammas: np.ndarray | None = None,
    cv_splits: int = 4,
):
    if Cs is None:
        Cs = np.logspace(-1, 2, 6)
    if gammas is None:
        gammas = np.logspace(-2, 1, 6)

    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", class_weight="balanced")),
    ])
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=0)
    scores = np.zeros((len(gammas), len(Cs)))

    for i, gamma in enumerate(gammas):
        for j, C in enumerate(Cs):
            pipe = clone(base_pipe)
            pipe.set_params(svm__gamma=gamma, svm__C=C)
            cv_scores = cross_val_score(pipe, X, y, cv=cv)
            scores[i, j] = cv_scores.mean()

    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(scores, origin="lower", aspect="auto", vmin=scores.min(), vmax=scores.max())
    ax.set_xticks(range(len(Cs)))
    ax.set_xticklabels([f"{c:.2g}" for c in Cs], rotation=45, ha="right")
    ax.set_yticks(range(len(gammas)))
    ax.set_yticklabels([f"{g:.2g}" for g in gammas])
    ax.set_xlabel("C")
    ax.set_ylabel("gamma")
    ax.set_title("SVM – CV accuracy vs hyper-parameters")
    fig.colorbar(im, ax=ax, label="Mean accuracy")
    for i in range(len(gammas)):
        for j in range(len(Cs)):
            ax.text(j, i, f"{scores[i, j]:.2f}", ha="center", va="center", fontsize=8)
    _save(fig, "figs/svm_param_heatmap.png")

# ---------- 4) Slide: HGB ROC (one-vs-rest) ----------
def plot_roc_hgb_ovr(hgb_model, X_test, y_test, classes):
    # HGB ha predict_proba; SVM no (a meno di probability=True)
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_test, classes=classes)
    y_score = hgb_model.predict_proba(X_test)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        ax.plot(fpr, tpr, label=f"{c} (AUC={auc(fpr, tpr):.2f})")
    ax.plot([0,1],[0,1], ls="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("HGB – ROC (one-vs-rest)")
    ax.legend(frameon=False)
    _save(fig, "figs/roc_hgb.png")

# ---------- 4b) Slide: HGB training dynamics ----------
def plot_hgb_training_curve(hgb_model):
    if not hasattr(hgb_model, "train_score_"):
        return
    train_scores = np.array(hgb_model.train_score_)
    if train_scores.ndim == 2:
        # multi-class returns per-class losses; average
        train_scores = train_scores.mean(axis=1)
    iterations = np.arange(1, len(train_scores) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(iterations, train_scores, marker="o", lw=1.5)
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Training loss")
    ax.set_title("HGB – Training loss per iteration")
    ax.grid(alpha=0.3)
    _save(fig, "figs/hgb_training_curve.png")

# ---------- 5) Slide: PCA scatter ----------
def plot_pca_scatter(X: np.ndarray, y: np.ndarray):
    pca = PCA(n_components=2, random_state=0).fit(X)
    X2 = pca.transform(X)
    fig, ax = plt.subplots(figsize=(6.5,5))
    for lab in np.unique(y):
        pts = X2[y==lab]
        ax.scatter(pts[:,0], pts[:,1], s=10, label=lab)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("PCA 2D – features")
    ax.legend(frameon=False)
    _save(fig, "figs/pca_scatter.png")

# ---------- 5b) Slide: PCA explained variance ----------
def plot_pca_variance(pca: PCA):
    evr = pca.explained_variance_ratio_
    components = np.arange(1, len(evr) + 1)
    cum = np.cumsum(evr)
    fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
    ax1.bar(components, evr, color="C0", alpha=0.7, label="Individual variance")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio", color="C0")
    ax1.tick_params(axis="y", labelcolor="C0")

    ax2 = ax1.twinx()
    ax2.plot(components, cum, color="C1", marker="o", label="Cumulative variance")
    ax2.set_ylabel("Cumulative explained variance", color="C1")
    ax2.tick_params(axis="y", labelcolor="C1")
    ax2.set_ylim(0, 1.05)

    ax1.set_title("PCA – explained variance")
    fig.tight_layout()
    _save(fig, "figs/pca_explained_variance.png", tight=False)

# ---------- 6) Slide: bar accuracy per modello ----------
def plot_bar_accuracy(res: dict, pca_res: dict|None):
    names, accs = [], []
    for key, label in [("svm","SVM"),("rf","RF"),("hgb","HGB")]:
        if key in res:
            names.append(label); accs.append(res[key]["acc"])
    if pca_res is not None and "pca_acc" in pca_res:
        names.append("PCA+LogReg"); accs.append(pca_res["pca_acc"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(names, accs)
    ax.set_ylim(0.0, 1.0); ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy")
    for i, v in enumerate(accs):
        ax.text(i, v+0.01, f"{v:.3f}", ha="center", va="bottom")
    _save(fig, "figs/bar_accuracy_models.png")

# ---------- 6b) Slide: RF feature importance ----------
def plot_rf_feature_importance(rf_model):
    importances = rf_model.feature_importances_
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.bar(range(len(order)), importances[order], color="C2")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(np.array(FEATURES)[order], rotation=45, ha="right")
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest – feature importances")
    _save(fig, "figs/rf_feature_importance.png")

# ---------- MAIN ----------
def main():
    # 1) dataset (hard mode per mostrare robustezza)
    waves, labels = make_dataset(n_per_class=200, hard_mode=True, hard_level="medium", mix_prob=0.25, seed=42)
    X = features_from_waves(waves)

    # 2) immagini: segnali
    plot_signals_overlay(waves, labels)
    plot_psd_per_class(waves, labels)

    # 3) immagini: feature
    plot_feature_correlation(X)
    plot_pca_scatter(X, labels)
    plot_svm_param_heatmap(X, labels)

    # 4) train modelli sulle feature (usa le tue funzioni; salva CM già in figs/)
    res = train_feature_models(X, labels, test_size=0.25, seed=7)
    # 5) SVM decision regions (scegli area vs fwhm = [0,2]); usa X_test della tua funzione
    plot_svm_decision_2d(res["svm"]["model"], res["X_test"], res["y_test"], feat_ix=(0,2))

    # 6) ROC per HGB
    plot_roc_hgb_ovr(res["hgb"]["model"], res["X_test"], res["y_test"], classes=res["classes"])
    plot_hgb_training_curve(res["hgb"]["model"])
    plot_rf_feature_importance(res["rf"]["model"])

    # 7) PCA+LogReg sulle waveform (per la slide dedicata)
    pca_res = train_pca_logreg(waves, labels, test_size=0.25, seed=7, n_components=40)
    plot_pca_variance(pca_res["pca"])

    # 8) Bar chart finale accuracies
    plot_bar_accuracy(res, pca_res)

    print("Figures saved to figs/:")
    print("\n".join(sorted(os.listdir("figs"))))

if __name__ == "__main__":
    main()
