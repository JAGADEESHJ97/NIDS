# NIDS — Network Intrusion Detection System using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-model-green) ![Flask](https://img.shields.io/badge/Flask-dashboard-lightgrey) ![Scapy](https://img.shields.io/badge/Scapy-packet%20capture-yellow)

Real-time, flow-based intrusion detection. Packets are captured with Scapy, grouped into
bidirectional flows, converted into CICIDS 2017-compatible features, classified by a trained
model (Random Forest / XGBoost / SVM / KNN), and surfaced on a Flask + Chart.js dashboard.

Classes: `BENIGN`, `DoS`, `DDoS`, `PortScan`, `BruteForce`.

```
packets ──► capture ──► flow table ──► feature extract ──► classifier ──► alert engine ──► dashboard
           (Scapy /     (5-tuple,      (37 CICFlowMeter    (joblib       (SQLite +        (Flask API,
            PCAP)        FIN/RST/       features)           bundle)       dedup, severity)  Chart.js)
                         timeouts)
```

## Dashboard

![NIDS dashboard](docs/dashboard.png)

## Results (CICIDS 2017 test set)

| Model | Accuracy | Macro-F1 | Detection rate | False positive rate | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (selected)** | **99.93%** | **99.80%** | **99.97%** | **0.08%** | **1.000** |
| Random Forest | 99.89% | 99.73% | 99.91% | 0.11% | 0.9999 |
| KNN | 98.84% | 96.46% | 99.79% | 1.35% | 0.9984 |
| SVM (RBF) | 95.05% | 87.41% | 99.66% | 5.87% | 0.9900 |

Macro-F1 is the headline metric because BENIGN is about 80% of the data. The best model is picked by validation macro-F1. In replay tests the full pipeline processed about 3,400 packets/s (150 flows/s) on a laptop CPU with no dropped packets.

<img src="docs/confusion_matrix_xgb.png" alt="XGBoost confusion matrix" width="480">

## Project layout

| Path | Module |
|---|---|
| `nids/config.py` | Class labels, CICIDS label map, **feature contract**, timeouts, alert thresholds |
| `nids/ml/preprocess.py` | Load CICIDS CSVs → map labels → clean (NaN/inf, dedupe) → stratified 70/15/15 split → balance **train only** (undersample + SMOTE) |
| `nids/ml/train.py` | Trains RF, XGB, SVM, KNN; picks best by validation macro-F1; saves `models/model.joblib` |
| `nids/ml/evaluate.py` | Accuracy, per-class P/R/F1, macro-F1, FPR, detection rate, ROC-AUC, confusion matrix, latency; writes `reports/` |
| `nids/capture/sniffer.py` | Live sniffing (Scapy `AsyncSniffer`), streaming PCAP reader, real-time replayer |
| `nids/features/flow.py` | Bidirectional flow table (FIN/RST termination, idle + active timeouts, capacity eviction) |
| `nids/features/extract.py` | Flow → feature vector using CICFlowMeter definitions |
| `nids/engine/classifier.py` | Loads model bundle once, batch `predict_proba` |
| `nids/engine/alerts.py` | SQLite alert log, (src, attack) de-duplication, severity, rolling traffic stats |
| `nids/pipeline.py` | Threads: capture → queue → processor → alerts/stats |
| `nids/web/` | Flask app, JSON API, dashboard (traffic chart, attack pie, alert feed, summary cards) |
| `nids/sim/traffic.py` | Synthetic traffic generator (smoke tests, demo PCAP, `--demo` mode) |
| `nids/tools/parity.py` | Compares our features to the official CICIDS flow CSV for the same PCAP |
| `tests/` | pytest suite (unit + end-to-end) |

## Setup

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
```
```bash
pip install -r requirements.txt
```

**Live capture only:** on Windows install [Npcap](https://npcap.com/) (tick "WinPcap API-compatible mode") and run the terminal as Administrator. On Linux run with `sudo` or grant `cap_net_raw`.

## 1. Get the dataset

Download **MachineLearningCSV.zip** from the [CICIDS 2017 page](https://www.unb.ca/cic/datasets/ids-2017.html) and extract the 8 CSV files into `data/raw/`.

## 2. Train and compare models

```bash
python -m nids train
```

Faster first run (20% sample, tree models only):

```bash
python -m nids train --sample-frac 0.2 --models RF XGB
```

Outputs:
- `models/model.joblib` — best model bundle (pipeline + feature order + class order + metrics)
- `models/{RF,XGB,SVM,KNN}.joblib` — every trained model
- `reports/model_comparison.md`, `reports/metrics.json`, `reports/cm_*.png`, `reports/roc_*.png`

SVM is trained on a 50k stratified sample (`--svm-max-train`) because RBF-SVM scales quadratically. Evaluation uses up to 200k stratified test rows (`--max-eval-rows`).

No dataset yet? `python -m nids train --synthetic 2000` trains on generated traffic so you can try the whole system. That model is **for demos only**.

## 3. Run detection + dashboard

```bash
python -m nids interfaces
```
```bash
python -m nids run --iface "Wi-Fi"
```

Then open http://127.0.0.1:5000.

Other sources:

```bash
python -m nids run --pcap capture.pcap --speed 1
```
```bash
python -m nids run --demo
```

`--speed 0` replays a PCAP as fast as possible. `--demo` feeds endless synthetic traffic (no admin rights needed).

### API

| Endpoint | Returns |
|---|---|
| `GET /api/stats` | packets, bytes, flows, threats, suspicious, uptime, per-label counts, model, source |
| `GET /api/traffic?seconds=120` | per-second packets / bytes / threats |
| `GET /api/alerts?limit=50` | recent alerts (in-memory feed) |
| `GET /api/alerts/history?label=DoS&limit=200` | alerts from SQLite |
| `GET /api/attack_breakdown` | flow counts per attack class |

## 4. Validate feature parity (important)

A model can score 99% on the CSVs and still fail live if our extractor computes features differently from CICFlowMeter. Check with one day of CICIDS PCAP plus the matching **GeneratedLabelledFlows** CSV:

```bash
python -m nids parity --pcap Friday-WorkingHours.pcap --csv Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

Features with a low `within_tol` share should be fixed in `extract.py` or removed from `config.FEATURES` (then retrain).

## 5. Attack simulation (isolated lab only)

Run attacks **only** against machines you own, on a host-only / isolated virtual network (e.g. a Kali VM attacking an Ubuntu VM; NIDS sniffing the host-only adapter).

| Class | Example tool |
|---|---|
| PortScan | `nmap -sS -p 1-10000 <victim>` |
| DoS | `hping3 -S --flood -p 80 <victim>`, `slowhttptest`, HULK |
| DDoS | the same flood from several VMs at once |
| BruteForce | `hydra -l user -P wordlist.txt ftp://<victim>` / `ssh://<victim>` |

Record per-attack detection rate and the false positives seen during normal browsing.

## Tests

```bash
python -m pytest -q
```

The end-to-end test trains on synthetic data, writes a mixed-traffic PCAP, replays it through the real pipeline, and checks that every attack class is detected and every API endpoint responds.

## Design notes

- **No leakage:** balancing (SMOTE/undersampling) runs after the split, on the training set only. Exact duplicates are removed before splitting.
- **Headline metric is macro-F1.** BENIGN is about 80% of CICIDS, so plain accuracy is inflated.
- **Zero-duration flows:** CICFlowMeter emits `Infinity` for rates. Those rows are dropped in training; live flows get rate 0 instead.
- **Flow timeouts:** live mode uses a 15 s idle timeout (faster alerts) and a 120 s active timeout. The parity tool uses CICFlowMeter's 120 s.
- **Alert de-duplication:** repeated (source IP, attack) detections within 30 s update a single alert's count instead of flooding the feed. Attack predictions below 60% confidence count as "suspicious" and do not raise an alert.
- **Latency:** models are trained multi-threaded but predict single-threaded. A single `predict_proba` call costs a few ms of fixed scikit-learn overhead, so the pipeline classifies finished flows in batches (≈0.03 ms/flow for RF). The report lists both numbers.
- **Out of scope:** blocking traffic (IPS), TLS payload inspection.
