"""Train RF / XGBoost / SVM / KNN, pick the best on validation macro-F1, save bundle + report."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from nids import config
from nids.ml import evaluate as ev
from nids.ml.preprocess import Splits

log = logging.getLogger(__name__)

ALL_MODELS = ["RF", "XGB", "SVM", "KNN"]


def build_model(name: str):
    rs = config.RANDOM_STATE
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=rs, min_samples_leaf=1)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=10, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
            tree_method="hist", objective="multi:softprob", num_class=len(config.CLASSES),
            n_jobs=-1, random_state=rs, eval_metric="mlogloss",
        )
    if name == "SVM":
        # SVC has no native probabilities; calibrate (replaces deprecated probability=True).
        svc = SVC(kernel="rbf", C=10, gamma="scale", random_state=rs)
        return Pipeline([("scale", StandardScaler()), ("clf", CalibratedClassifierCV(svc, cv=3, ensemble=False))])
    if name == "KNN":
        return Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))])
    raise ValueError(f"Unknown model {name}")


def _single_thread_inference(model) -> None:
    """Train in parallel, predict single-threaded: thread start-up dominates small live batches."""
    est = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if "n_jobs" in est.get_params():
        est.set_params(n_jobs=1)


def _stratified_cap(X: pd.DataFrame, y: np.ndarray, cap: int | None) -> tuple[pd.DataFrame, np.ndarray]:
    if not cap or len(X) <= cap:
        return X, y
    from sklearn.model_selection import train_test_split
    X_s, _, y_s, _ = train_test_split(X, y, train_size=cap, stratify=y, random_state=config.RANDOM_STATE)
    return X_s, y_s


def train_all(
    s: Splits,
    models: list[str] = ALL_MODELS,
    out_models: Path = config.MODELS_DIR,
    out_reports: Path = config.REPORTS_DIR,
    svm_max_train: int = 50_000,
    max_eval_rows: int | None = 200_000,
    dataset_note: str = "CICIDS 2017",
) -> dict:
    out_models.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)
    X_test, y_test = _stratified_cap(s.X_test, s.y_test, max_eval_rows)
    X_val, y_val = _stratified_cap(s.X_val, s.y_val, max_eval_rows)

    results, val_f1, fitted = {}, {}, {}
    for name in models:
        model = build_model(name)
        X_tr, y_tr = (_stratified_cap(s.X_train, s.y_train, svm_max_train) if name == "SVM" else (s.X_train, s.y_train))
        log.info("Training %s on %d rows", name, len(X_tr))
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        _single_thread_inference(model)

        val_f1[name] = float(f1_score(y_val, model.predict(X_val), average="macro"))
        m = ev.evaluate(model, X_test, y_test)
        m["train_seconds"] = train_s
        m["val_macro_f1"] = val_f1[name]
        m["latency"] = ev.latency(model, X_test)
        results[name] = m
        fitted[name] = model
        log.info("%s: val macro-F1 %.4f | test acc %.4f macro-F1 %.4f FPR %.4f",
                 name, val_f1[name], m["accuracy"], m["macro_f1"], m["false_positive_rate"])

        joblib.dump(model, out_models / f"{name}.joblib")
        ev.plot_confusion(m["confusion_matrix"], f"{name} confusion matrix (test)", out_reports / f"cm_{name}.png")
        ev.plot_roc(y_test, m["_proba"], f"{name} ROC (one-vs-rest, test)", out_reports / f"roc_{name}.png")

    best = max(val_f1, key=val_f1.get)
    bundle = {
        "name": best,
        "pipeline": fitted[best],
        "features": list(config.FEATURES),
        "classes": list(config.CLASSES),
        "metrics": {k: v for k, v in results[best].items() if not k.startswith("_")},
        "dataset": dataset_note,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump(bundle, out_models / "model.joblib")
    report = ev.write_report(results, best, out_reports, dataset_note)
    log.info("Best model: %s -> %s ; report: %s", best, out_models / "model.joblib", report)
    return {"best": best, "results": results, "report": report}
