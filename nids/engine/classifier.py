"""Loads the trained model bundle once and classifies feature vectors."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nids import config


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


class FlowClassifier:
    def __init__(self, model_path: str | Path = config.MODELS_DIR / "model.joblib") -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}. Run `python -m nids train` first.")
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.features: list[str] = bundle["features"]
        self.classes: list[str] = bundle["classes"]
        self.name: str = bundle.get("name", "?")
        self.dataset: str = bundle.get("dataset", "?")
        self.metrics: dict = bundle.get("metrics", {})
        missing = set(self.features) - set(config.FEATURES)
        if missing:
            raise ValueError(f"Model expects features the extractor does not produce: {sorted(missing)}")

    def predict(self, rows: list[dict[str, float]]) -> list[Prediction]:
        if not rows:
            return []
        X = pd.DataFrame(rows, columns=self.features).astype(np.float64)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        proba = self.pipeline.predict_proba(X)
        idx = proba.argmax(axis=1)
        return [Prediction(self.classes[i], float(proba[r, i])) for r, i in enumerate(idx)]
