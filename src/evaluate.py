import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

import src.config as cfg

N_SPLITS = getattr(cfg, "N_SPLITS", 5)
RANDOM_STATE = getattr(cfg, "RANDOM_STATE", 42)


def get_cv_splitter():
    """Tüm ekip üyeleri için birebir aynı 5-katlı tabakalı CV bölünmesini döndürür."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def find_optimal_threshold(y_true: np.ndarray, oof_probs: np.ndarray, min_recall: float = 0.60) -> float:
    """OOF olasılıkları üzerinde Recall >= min_recall kısıtı altında F1-Skorunu maksimize eden eşiği bulur."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, oof_probs)
    precisions = precisions[:-1]
    recalls = recalls[:-1]

    f1_scores = np.where(
        (precisions + recalls) > 0,
        2 * (precisions * recalls) / (precisions + recalls),
        0.0,
    )

    valid_mask = recalls >= min_recall
    if np.any(valid_mask):
        best_idx = np.argmax(np.where(valid_mask, f1_scores, -1.0))
    else:
        best_idx = np.argmax(f1_scores)

    return float(thresholds[best_idx])


def evaluate_cv(
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    model_name: str,
    optimize_threshold: bool = True,
    min_recall: float = 0.60,
):
    """Stratified 5-Fold CV üzerinde modeli eğitir, OOF olasılıklarını toplar ve metrikleri döndürür."""
    cv = get_cv_splitter()
    oof_probs = np.zeros(len(y), dtype=np.float64)
    train_pr_aucs, val_pr_aucs, val_roc_aucs = [], [], []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_va, y_va = X.iloc[val_idx], y[val_idx]

        clf = clone(pipeline)
        clf.fit(X_tr, y_tr)

        tr_probs = clf.predict_proba(X_tr)[:, 1]
        va_probs = clf.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = va_probs

        train_pr_aucs.append(average_precision_score(y_tr, tr_probs))
        val_pr_aucs.append(average_precision_score(y_va, va_probs))
        val_roc_aucs.append(roc_auc_score(y_va, va_probs))
        print(f"[{model_name}] Fold {fold}/{N_SPLITS} | Val PR-AUC: {val_pr_aucs[-1]:.4f} | Val ROC-AUC: {val_roc_aucs[-1]:.4f}")

    best_thr = find_optimal_threshold(y, oof_probs, min_recall=min_recall) if optimize_threshold else 0.50

    fold_recalls, fold_precisions, fold_f1s = [], [], []
    for _, val_idx in cv.split(X, y):
        y_va = y[val_idx]
        preds = (oof_probs[val_idx] >= best_thr).astype(int)
        fold_recalls.append(recall_score(y_va, preds, zero_division=0))
        fold_precisions.append(precision_score(y_va, preds, zero_division=0))
        fold_f1s.append(f1_score(y_va, preds, zero_division=0))

    summary = {
        "Model": model_name,
        "Train_PR_AUC": f"{np.mean(train_pr_aucs):.4f}",
        "Val_PR_AUC": f"{np.mean(val_pr_aucs):.4f} ± {np.std(val_pr_aucs):.4f}",
        "Val_ROC_AUC": f"{np.mean(val_roc_aucs):.4f} ± {np.std(val_roc_aucs):.4f}",
        "Threshold": round(best_thr, 4),
        "Recall": f"{np.mean(fold_recalls):.4f} ± {np.std(fold_recalls):.4f}",
        "Precision": f"{np.mean(fold_precisions):.4f} ± {np.std(fold_precisions):.4f}",
        "F1_Score": f"{np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}",
    }
    return summary, oof_probs, best_thr


def plot_confusion_matrix_oof(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    threshold: float,
    model_name: str,
    save_filename: str,
):
    """OOF tahminleri için sayısal ve yüzdelik Karmaşıklık Matrisi çizer ve kaydeder."""
    y_pred = (oof_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]:,}\n(%{cm_pct[i, j]:.1f})"

    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        cm, annot=annot, fmt="", cmap="Blues", cbar=False,
        xticklabels=["Tahmin: Fully Paid (0)", "Tahmin: Charged Off (1)"],
        yticklabels=["Gerçek: Fully Paid (0)", "Gerçek: Charged Off (1)"],
        ax=ax,
    )
    ax.set_title(f"{model_name} — OOF Karmaşıklık Matrisi (Eşik = {threshold:.3f})")
    plt.tight_layout()

    save_path = cfg.ROOT_DIR / "results" / "figures" / save_filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.show()