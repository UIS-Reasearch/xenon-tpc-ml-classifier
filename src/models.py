

from __future__ import annotations
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------
# Helpers: plotting
# --------------------------

def _plot_cm(cm: np.ndarray, classes: list[str], title: str, fname: str):
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45)
    plt.yticks(ticks, classes)
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.tight_layout()
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    plt.savefig(fname, dpi=160)
    plt.close()

# --------------------------
# 1) Modelli sulle feature
# --------------------------

def train_feature_models(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 7
) -> Dict[str, Any]:
    """
    Allena RF / HGB / SVM su feature interpretabili.
    Ritorna dict con metriche, cm, modelli, e salva le figure.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    classes = sorted(list(np.unique(y_test)))
    results: Dict[str, Any] = {}

    # Random Forest
    rf = RandomForestClassifier(n_estimators=400, random_state=0, class_weight="balanced_subsample")
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    rf_cm = confusion_matrix(y_test, rf_pred, labels=classes)
    results["rf"] = dict(
        model=rf, acc=rf_acc, cm=rf_cm, report=classification_report(y_test, rf_pred, zero_division=0)
    )
    _plot_cm(rf_cm, classes, "RF – Confusion Matrix", "figs/cm_rf.png")

    # HistGradientBoosting
    hgb = HistGradientBoostingClassifier(random_state=0, learning_rate=0.15)
    hgb.fit(X_train, y_train)
    hgb_pred = hgb.predict(X_test)
    hgb_acc = accuracy_score(y_test, hgb_pred)
    hgb_cm = confusion_matrix(y_test, hgb_pred, labels=classes)
    results["hgb"] = dict(
        model=hgb, acc=hgb_acc, cm=hgb_cm, report=classification_report(y_test, hgb_pred, zero_division=0)
    )
    _plot_cm(hgb_cm, classes, "HGB – Confusion Matrix", "figs/cm_hgb.png")

    # SVM RBF (con scaler)
    svm_clf = Pipeline([("scaler", StandardScaler()), ("svm", SVC(kernel="rbf", C=8.0, gamma="scale", class_weight="balanced"))])
    svm_clf.fit(X_train, y_train)
    svm_pred = svm_clf.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred)
    svm_cm = confusion_matrix(y_test, svm_pred, labels=classes)
    results["svm"] = dict(
        model=svm_clf, acc=svm_acc, cm=svm_cm, report=classification_report(y_test, svm_pred, zero_division=0)
    )
    _plot_cm(svm_cm, classes, "SVM RBF – Confusion Matrix", "figs/cm_svm.png")

    results["classes"] = classes
    results["X_test"] = X_test
    results["y_test"] = y_test
    return results

# --------------------------
# 2) PCA + Logistic Regression sulle waveform
# --------------------------

def train_pca_logreg(
    waves: np.ndarray, labels: np.ndarray, test_size: float = 0.25, seed: int = 7, n_components: int = 40
) -> Dict[str, Any]:
    """
    Riduce waveform (N, NS) a (N, n_components) via PCA, poi LogisticRegression multinomiale.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        waves, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    pca = PCA(n_components=n_components, random_state=0)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    logreg = LogisticRegression(max_iter=1000, solver="lbfgs")  # multinomial di default moderno
    logreg.fit(X_train_pca, y_train)
    y_pred = logreg.predict(X_test_pca)

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred, labels=sorted(np.unique(y_test)))
    rep = classification_report(y_test, y_pred, zero_division=0)

    _plot_cm(cm, sorted(np.unique(y_test)), "PCA+LogReg – Confusion Matrix", "figs/cm_pca_logreg.png")

    return dict(
        pca=pca, logreg=logreg, pca_acc=acc, pca_cm=cm, pca_report=rep,
        X_test_pca=X_test_pca, y_test=y_test
    )

# --------------------------
# Salvataggi comodi
# --------------------------

def save_everything(results: Dict[str, Any]):
    """
    Salva:
      - modelli .joblib in models/
      - report.txt con tutte le metriche in reports/
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # feature-based models
    if "rf" in results:
        joblib.dump(results["rf"]["model"], "models/rf_model.joblib")
    if "hgb" in results:
        joblib.dump(results["hgb"]["model"], "models/hgb_model.joblib")
    if "svm" in results:
        joblib.dump(results["svm"]["model"], "models/svm_model.joblib")

    # waveform PCA+LogReg
    if "pca" in results and "logreg" in results:
        joblib.dump(results["pca"], "models/pca_transform.joblib")
        joblib.dump(results["logreg"], "models/logreg_model.joblib")

    # testo report
    with open("reports/report.txt", "w") as f:
        if "rf" in results:
            f.write(f"RF acc: {results['rf']['acc']:.4f}\n{results['rf']['report']}\n")
        if "hgb" in results:
            f.write(f"HGB acc: {results['hgb']['acc']:.4f}\n{results['hgb']['report']}\n")
        if "svm" in results:
            f.write(f"SVM acc: {results['svm']['acc']:.4f}\n{results['svm']['report']}\n")
        if "pca_acc" in results:
            f.write(f"PCA+LogReg acc: {results['pca_acc']:.4f}\n{results['pca_report']}\n")