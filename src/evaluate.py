"""
FET445 isNaN — Ortak değerlendirme protokolü (sorumlu: Emrullah Yıldız).

İki üyenin tüm modelleri bu dosyadaki fonksiyonlarla değerlendirilir; böylece
karşılaştırma adildir: aynı 5 kat, aynı metrikler, aynı eşik seçme kuralı.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from src import config as C

# Ortak metrikler (birincil: PR-AUC)
PRIMARY_METRIC = "pr_auc"


def get_cv():
    """Tüm modeller için ortak 5 katlı katmanlı CV (sabit tohum = aynı katlar)."""
    return StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)


def threshold_metrics(y_true, proba, threshold):
    """Verilen eşikte sınıf 1 için F1, duyarlılık (recall) ve kesinlik (precision)."""
    pred = (proba >= threshold).astype(int)
    return {"f1": f1_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "precision": precision_score(y_true, pred, zero_division=0)}


def prob_metrics(y_true, proba):
    """Eşikten bağımsız metrikler: PR-AUC, ROC-AUC ve kalibrasyon (Brier, Log-Loss)."""
    proba = np.clip(proba, 1e-7, 1 - 1e-7)
    return {"pr_auc": average_precision_score(y_true, proba),
            "roc_auc": roc_auc_score(y_true, proba),
            "brier": brier_score_loss(y_true, proba),
            "log_loss": log_loss(y_true, proba)}


def best_f1_threshold(y_true, proba):
    """F1'i en yüksek yapan eşiği bulur. YALNIZCA eğitim/OOF tahminleriyle çağrılmalıdır."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))           # son nokta bir eşiğe karşılık gelmez
    return float(thresholds[i])


def count_selected_features(fitted_pipe):
    """Pipeline'da öznitelik seçici varsa seçilen, yoksa modele giren öznitelik sayısı."""
    if "select" in fitted_pipe.named_steps:
        return int(fitted_pipe.named_steps["select"].get_support().sum())
    return int(len(fitted_pipe.named_steps["prep"].get_feature_names_out()))


def evaluate_model(pipe, X, y, model_name, subset_name, optimize_threshold=True, owner=""):
    """Bir Pipeline'ı ortak 5 katlı CV ile değerlendirir.

    Her katta: Pipeline yalnızca eğitim kısmında fit edilir -> doğrulama kısmı tahmin edilir.
    Döndürür: (özet satırı dict, OOF olasılıkları np.ndarray)
      * Train PR-AUC: her katın eğitim kısmındaki skor (aşırı öğrenme farkı için)
      * CV metrikleri: katlar boyunca ortalama ± ss
      * Eşik: OOF tahminlerinde F1'i en yüksek yapan değer (Dummy için sabit 0,50)
    """
    y = np.asarray(y)
    oof = np.zeros(len(y), dtype=float)
    folds, n_feats = [], []
    t0 = time.perf_counter()
    for k, (tr_idx, va_idx) in enumerate(get_cv().split(X, y)):
        model = clone(pipe)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        p_tr = model.predict_proba(X.iloc[tr_idx])[:, 1]
        p_va = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = p_va
        n_feats.append(count_selected_features(model))
        folds.append({"fold": k, "train_pr_auc": average_precision_score(y[tr_idx], p_tr),
                      **prob_metrics(y[va_idx], p_va)})
    fit_time = time.perf_counter() - t0

    threshold = best_f1_threshold(y, oof) if optimize_threshold else 0.5
    for f, (_, va_idx) in zip(folds, get_cv().split(X, y)):
        f.update(threshold_metrics(y[va_idx], oof[va_idx], threshold))
    folds = pd.DataFrame(folds)

    row = {"uye": owner, "model": model_name, "oznitelik_alt_kumesi": subset_name,
           "oznitelik_sayisi": float(np.mean(n_feats)), "esik": threshold, "sure_sn": fit_time}
    for m in ["train_pr_auc", "pr_auc", "roc_auc", "f1", "recall", "precision", "brier", "log_loss"]:
        row[f"{m}_mean"] = folds[m].mean()
        row[f"{m}_std"] = folds[m].std(ddof=1)
    row["overfit_gap_pr_auc"] = row["train_pr_auc_mean"] - row["pr_auc_mean"]
    return row, oof


def format_cv_table(rows):
    """Ham sonuç satırlarından 'ortalama ± ss' biçimli rapor tablosu üretir."""
    df = pd.DataFrame(rows)
    pm = lambda m: df[f"{m}_mean"].map("{:.4f}".format) + " ± " + df[f"{m}_std"].map("{:.4f}".format)
    return pd.DataFrame({
        "Model": df["model"],
        "Öznitelik Alt Kümesi (Sayı)": df["oznitelik_alt_kumesi"] + " ("
                                       + df["oznitelik_sayisi"].round(1).astype(str) + ")",
        "Train PR-AUC": df["train_pr_auc_mean"].map("{:.4f}".format),
        "CV PR-AUC": pm("pr_auc"),
        "CV ROC-AUC": pm("roc_auc"),
        "CV F1": pm("f1"),
        "CV Recall": pm("recall"),
        "CV Brier": pm("brier"),
        "Eşik": df["esik"].map("{:.3f}".format),
        "Süre (sn)": df["sure_sn"].round(1),
    })


def save_results(rows, name):
    """Ham CV sonuçlarını results/metrics/<name>.csv olarak kaydeder."""
    path = C.METRICS_DIR / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def save_oof(oof, name):
    """OOF olasılıklarını results/oof_predictions/<name>.npy olarak kaydeder (git dışı)."""
    C.OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.OOF_DIR / f"{name}.npy", oof.astype(np.float32))


def save_params(params, name):
    """Ayarlanmış hiperparametreleri results/best_params/<name>.json olarak kaydeder."""
    C.PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
    with open(C.PARAMS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)


def load_params(name):
    """Kaydedilmiş hiperparametreleri okur (Notebook 5 elle kopyalamadan buradan alır)."""
    with open(C.PARAMS_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)



def scale_to_full(params, frac=C.TUNE_SAMPLE_FRAC):
    """Ayar örnekleminde bulunan, örneklem büyüklüğüne bağlı hiperparametreleri tam eğitim kümesine aktarır.

    Ayar katları tam eğitim katlarının `frac` katı büyüklüğündedir. Kaybı satırlar üzerinden TOPLAYAN
    amaç fonksiyonlarında aynı düzenlileştirme / yaprak büyüklüğü etkisini korumak için:
      * C (LogisticRegression, L1/L2)                    -> C x frac
      * min_samples_leaf, min_child_samples (satır sayısı) -> / frac
      * min_child_weight, l2_regularization, reg_alpha, reg_lambda (toplam tabanlı) -> / frac
    Diğer parametreler (derinlik, öğrenme oranı, ağaç sayısı, örnekleme oranları, ccp_alpha) değişmez.
    """
    out = {}
    for key, value in params.items():
        name = key.split("__")[-1]
        if name == "C":
            value = value * frac
        elif name in ("min_samples_leaf", "min_child_samples"):
            value = int(round(value / frac))
        elif name in ("min_child_weight", "l2_regularization", "reg_alpha", "reg_lambda"):
            value = value / frac
        out[key] = value
    return out