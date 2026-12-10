import numpy as np
import pandas as pd

from nids import config
from nids.ml import preprocess as pp


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    labels = ["BENIGN"] * (n // 2) + ["DoS Hulk"] * (n // 8) + ["DDoS"] * (n // 8) + ["PortScan"] * (n // 8) + ["SSH-Patator"] * (n // 8)
    df = pd.DataFrame(rng.random((len(labels), len(config.FEATURES))) * 100, columns=config.FEATURES)
    df["Label"] = labels
    return df


def test_label_mapping_and_out_of_scope_dropped():
    df = frame()
    df.loc[0, "Label"] = "Web Attack \x96 Brute Force"
    df.loc[1, "Label"] = "Bot"
    df.loc[2, "Label"] = "FTP-Patator"
    out = pp.map_labels(df)
    assert set(out["Label"]) == set(config.CLASSES)
    assert len(out) == len(df) - 2
    assert out.loc[2, "Label"] == "BruteForce"


def test_clean_drops_inf_nan_and_duplicates():
    df = pp.map_labels(frame())
    df.loc[0, "Flow Bytes/s"] = np.inf
    df.loc[1, "Flow Packets/s"] = np.nan
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    out = pp.clean(df)
    assert len(out) == len(df) - 3
    assert np.isfinite(out[config.FEATURES].to_numpy()).all()


def test_split_is_stratified_and_disjoint():
    df = pp.clean(pp.map_labels(frame(800)))
    s = pp.split(df)
    n = len(df)
    assert abs(len(s.X_train) / n - 0.70) < 0.02
    assert abs(len(s.X_test) / n - 0.15) < 0.02
    assert set(s.X_train.index).isdisjoint(s.X_test.index)
    assert set(s.X_val.index).isdisjoint(s.X_test.index)
    for part in (s.y_train, s.y_val, s.y_test):
        assert set(part) == set(range(len(config.CLASSES)))


def test_balance_only_changes_training_counts():
    df = pp.clean(pp.map_labels(frame(800)))
    s = pp.split(df)
    test_before = len(s.X_test)
    Xb, yb = pp.balance(s.X_train, s.y_train, max_per_class=100, min_per_class=150)
    counts = pd.Series(yb).value_counts()
    assert counts.max() <= 150 and counts.min() >= 100
    assert len(s.X_test) == test_before
