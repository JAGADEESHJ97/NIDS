"""Central configuration: class labels, feature schema, paths and runtime thresholds.

The feature list is the contract between offline training (CICIDS 2017 CSV columns)
and the live extractor (nids.features.extract). Every name here must be computable
from raw packets, and must match the CICIDS 2017 column name after whitespace strip.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DB_PATH = ROOT / "data" / "nids.sqlite3"

# Fixed class order -> integer encoding (BENIGN=0, DoS=1, DDoS=2, PortScan=3, BruteForce=4)
CLASSES: list[str] = ["BENIGN", "DoS", "DDoS", "PortScan", "BruteForce"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Raw CICIDS 2017 labels -> project classes. Labels not listed are dropped.
LABEL_MAP: dict[str, str] = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
}

# Flow features (CICFlowMeter definitions; times in microseconds, lengths = L4 payload bytes).
FEATURES: list[str] = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]

# Flow table timeouts (seconds). CICFlowMeter uses a 120 s flow timeout; the idle
# timeout is shorter so the live demo surfaces alerts quickly.
FLOW_IDLE_TIMEOUT = 15.0
FLOW_ACTIVE_TIMEOUT = 120.0
FLOW_TABLE_MAX = 100_000

# Alerting
MIN_ALERT_CONFIDENCE = 0.60   # attack predictions below this are counted as "suspicious", not alerted
ALERT_DEDUP_WINDOW = 30.0     # seconds: same (src_ip, label) within window -> one alert, count++
ALERT_QUEUE_SIZE = 500
BASE_SEVERITY = {"DDoS": "critical", "DoS": "high", "BruteForce": "high", "PortScan": "medium"}

RANDOM_STATE = 42
