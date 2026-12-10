"""CICIDS 2017 loading and preprocessing.

Order matters to avoid leakage: clean -> dedupe -> stratified split -> balance TRAIN only.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from nids import config

log = logging.getLogger(__name__)


@dataclass
class Splits:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def _normalise_label(raw: str) -> str:
    # CICIDS ships "Web Attack \x96 Brute Force" etc. with a broken dash; normalise whitespace.
    return " ".join(str(raw).replace("\x96", "-").replace("�", "-").split())


def load_cicids(data_dir: Path, sample_frac: float | None = None) -> pd.DataFrame:
    """Read every CICIDS CSV in data_dir, keep only FEATURES + Label."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {data_dir}. Download MachineLearningCSV.zip from "
            "https://www.unb.ca/cic/datasets/ids-2017.html and extract it there."
        )
    frames = []
    for f in files:
        log.info("Reading %s", f.name)
        try:
            df = pd.read_csv(f, low_memory=False, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(f, low_memory=False, encoding="latin-1")
        df.columns = [c.strip() for c in df.columns]
        missing = [c for c in config.FEATURES + ["Label"] if c not in df.columns]
        if missing:
            raise ValueError(f"{f.name} is missing columns: {missing}")
        df = df[config.FEATURES + ["Label"]]
        if sample_frac:
            df = df.sample(frac=sample_frac, random_state=config.RANDOM_STATE)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw labels to project classes; drop rows whose label is out of scope."""
    labels = df["Label"].map(_normalise_label).map(config.LABEL_MAP)
    dropped = labels.isna().sum()
    if dropped:
        log.info("Dropping %d rows with out-of-scope labels", dropped)
    out = df.loc[labels.notna()].copy()
    out["Label"] = labels[labels.notna()]
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric, drop NaN/inf rows and exact duplicates."""
    out = df.copy()
    out[config.FEATURES] = out[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    out[config.FEATURES] = out[config.FEATURES].replace([np.inf, -np.inf], np.nan)
    before = len(out)
    out = out.dropna(subset=config.FEATURES + ["Label"])
    after_na = len(out)
    out = out.drop_duplicates()
    log.info("clean: %d rows -> %d (NaN/inf) -> %d (dedup)", before, after_na, len(out))
    return out.reset_index(drop=True)


def encode(labels: pd.Series) -> np.ndarray:
    return labels.map(config.CLASS_TO_ID).to_numpy(dtype=np.int64)


def split(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15) -> Splits:
    """Stratified 70/15/15 split."""
    X = df[config.FEATURES].astype(np.float64)
    y = encode(df["Label"])
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=val_size + test_size, stratify=y, random_state=config.RANDOM_STATE
    )
    rel_test = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=config.RANDOM_STATE
    )
    return Splits(X_train, y_train, X_val, y_val, X_test, y_test)


def balance(
    X: pd.DataFrame,
    y: np.ndarray,
    max_per_class: int = 200_000,
    min_per_class: int = 20_000,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Undersample majority classes to max_per_class, SMOTE minorities up to min_per_class.

    Must only ever be called on the training split.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    counts = pd.Series(y).value_counts().to_dict()
    under = {c: min(n, max_per_class) for c, n in counts.items()}
    X_u, y_u = RandomUnderSampler(sampling_strategy=under, random_state=config.RANDOM_STATE).fit_resample(X, y)

    counts = pd.Series(y_u).value_counts().to_dict()
    over = {c: min_per_class for c, n in counts.items() if n < min_per_class}
    if over:
        k = max(1, min(5, min(counts[c] for c in over) - 1))
        X_u, y_u = SMOTE(sampling_strategy=over, k_neighbors=k, random_state=config.RANDOM_STATE).fit_resample(X_u, y_u)
    log.info("balance: %s", pd.Series(y_u).map(dict(enumerate(config.CLASSES))).value_counts().to_dict())
    return X_u, np.asarray(y_u)


def prepare(df: pd.DataFrame, do_balance: bool = True, **balance_kw) -> Splits:
    df = clean(map_labels(df))
    s = split(df)
    if do_balance:
        s.X_train, s.y_train = balance(s.X_train, s.y_train, **balance_kw)
    return s
