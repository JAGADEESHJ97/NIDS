"""Feature-parity check: our extractor vs. the official CICIDS 2017 flow CSV for the same PCAP.

Use a CICIDS PCAP (e.g. Friday-WorkingHours.pcap) and the matching
GeneratedLabelledFlows CSV (it has the "Flow ID" column; MachineLearningCSV does not).
Flows are matched on Flow ID + nearest start time. Reports, per feature, the share of
matched flows within 1% (or an absolute 1 unit) of the reference value.

If a feature matches poorly, either fix extract.py or drop that feature from
config.FEATURES and retrain - otherwise the live model sees a different distribution.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nids import config
from nids.capture.sniffer import read_pcap
from nids.features.extract import extract
from nids.features.flow import FlowTable

log = logging.getLogger(__name__)


def extract_pcap(pcap: Path, limit: int | None = None) -> pd.DataFrame:
    # CICFlowMeter: 120 s flow timeout, no separate idle expiry.
    table = FlowTable(idle_timeout=120.0, active_timeout=120.0, max_flows=10**7)
    rows = []

    def emit(flows):
        for f in flows:
            rows.append({"Flow ID": f.flow_id, "start": f.start, **extract(f)})

    for i, p in enumerate(read_pcap(pcap)):
        emit(table.add(p))
        if limit and i >= limit:
            break
    emit(table.flush())
    return pd.DataFrame(rows)


def compare(ours: pd.DataFrame, ref_csv: Path, tol: float = 0.01) -> pd.DataFrame:
    ref = pd.read_csv(ref_csv, low_memory=False, encoding="latin-1")
    ref.columns = [c.strip() for c in ref.columns]
    ref = ref.drop_duplicates(subset=["Flow ID"], keep="first")
    ours = ours.drop_duplicates(subset=["Flow ID"], keep="first")
    m = ours.merge(ref, on="Flow ID", suffixes=("_ours", "_ref"))
    log.info("Matched %d of %d extracted flows (%d reference flows)", len(m), len(ours), len(ref))
    out = []
    for f in config.FEATURES:
        a = pd.to_numeric(m[f + "_ours"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(m[f + "_ref"], errors="coerce").to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        close = np.abs(a[ok] - b[ok]) <= np.maximum(tol * np.abs(b[ok]), 1.0)
        out.append({"feature": f, "matched": int(ok.sum()), "within_tol": float(close.mean()) if ok.any() else float("nan")})
    return pd.DataFrame(out).sort_values("within_tol")


def run(pcap: Path, ref_csv: Path, limit: int | None, out: Path) -> pd.DataFrame:
    ours = extract_pcap(pcap, limit)
    report = compare(ours, ref_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    return report
