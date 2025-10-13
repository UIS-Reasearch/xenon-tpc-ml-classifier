# scripts/make_slides_figs.py
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
    import pandas as pd
    corr = pd.DataFrame(X, columns=FEATURES).corr()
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
    # se pipeline, estrai scaler+svm:
    if isinstance(model, Pipeline):
        clf = model
        Xt = clf.named_steps["scaler"].transform(X_test)
    else:
        clf = model
        Xt = X_test
    X2 = Xt[:, list(feat_ix)]
    x_min, x_max = X2[:,0].min()-.1, X2[:,0].max()+.1
    y_min, y_max = X2[:,1].min()-.1, X2[:,1].max()+.1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500),
                         np.linspace(y_min, y_max, 500))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    cs = ax.contourf(xx, yy, Z, alpha=.25)
    for lab in np.unique(y_test):
        pts = X2[y_test == lab]
        ax.scatter(pts[:,0], pts[:,1], s=12, label=lab)
    ax.set_xlabel(FEATURES[feat_ix[0]]); ax.set_ylabel(FEATURES[feat_ix[1]])
    ax.set_title("SVM – Decision Regions")
    ax.legend(frameon=False, ncol=3)
    _save(fig, "figs/decision_svm.png")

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

    # 4) train modelli sulle feature (usa le tue funzioni; salva CM già in figs/)
    res = train_feature_models(X, labels, test_size=0.25, seed=7)
    # 5) SVM decision regions (scegli area vs fwhm = [0,2]); usa X_test della tua funzione
    plot_svm_decision_2d(res["svm"]["model"], res["X_test"], res["y_test"], feat_ix=(0,2))

    # 6) ROC per HGB
    plot_roc_hgb_ovr(res["hgb"]["model"], res["X_test"], res["y_test"], classes=res["classes"])

    # 7) PCA+LogReg sulle waveform (per la slide dedicata)
    pca_res = train_pca_logreg(waves, labels, test_size=0.25, seed=7, n_components=40)

    # 8) Bar chart finale accuracies
    plot_bar_accuracy(res, pca_res)

    print("Figures saved to figs/:")
    print("\n".join(sorted(os.listdir("figs"))))

if __name__ == "__main__":
    main()
