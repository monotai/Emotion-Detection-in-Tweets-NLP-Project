import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

LABEL_NAMES = ["anger", "joy", "optimism", "sadness"]


def compute_scores(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }


def fit_and_eval(
    approach: str,
    stage: str,
    config_name: str,
    model,
    X_tr,
    y_tr,
    X_va,
    y_va,
    spec: dict | None = None,
    **extra,
) -> tuple[object, dict]:
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_time = round(time.time() - t0, 2)
    preds = model.predict(X_va)
    row = {
        "approach": approach,
        "stage": stage,
        "config": config_name,
        **compute_scores(y_va, preds),
        "fit_time": fit_time,
        **extra,
        "spec": spec,
    }
    return model, row


def bootstrap_macro_f1(
    y_true: np.ndarray,
    preds_list: list[np.ndarray],
    n_boot: int = 500,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.array(
        [[f1_score(y_true[i], p[i], average="macro") for i in idx] for p in preds_list]
    )


def top_words_multiclass(model, feature_names, n: int = 12) -> pd.DataFrame | None:
    feature_names = np.array(feature_names)
    if hasattr(model, "coef_"):
        W = model.coef_
    elif hasattr(model, "feature_log_prob_"):
        W = model.feature_log_prob_ - model.feature_log_prob_.mean(axis=0)
    else:
        return None
    return pd.DataFrame(
        {LABEL_NAMES[k]: feature_names[np.argsort(W[k])[::-1][:n]] for k in range(W.shape[0])}
    )
