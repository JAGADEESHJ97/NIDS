"""Command-line entry point: python -m nids <command>."""
from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

from nids import config


def cmd_train(a: argparse.Namespace) -> int:
    from nids.ml.preprocess import load_cicids, prepare
    from nids.ml.train import train_all

    if a.synthetic:
        from nids.sim.traffic import synthetic_dataset
        df = synthetic_dataset(n_per_class=a.synthetic)
        note = f"SYNTHETIC ({a.synthetic} flows/class) - demo only, not CICIDS 2017"
        balance_kw = {"max_per_class": a.synthetic, "min_per_class": min(a.synthetic, 1000)}
    else:
        df = load_cicids(Path(a.data_dir), a.sample_frac)
        note = "CICIDS 2017" + (f" (sample_frac={a.sample_frac})" if a.sample_frac else "")
        balance_kw = {"max_per_class": a.max_per_class, "min_per_class": a.min_per_class}
    splits = prepare(df, do_balance=not a.no_balance, **balance_kw)
    res = train_all(splits, models=a.models, svm_max_train=a.svm_max_train,
                    max_eval_rows=a.max_eval_rows, dataset_note=note)
    best = res["results"][res["best"]]
    print(f"\nBest: {res['best']}  acc={best['accuracy']:.4f}  macro-F1={best['macro_f1']:.4f}  "
          f"FPR={best['false_positive_rate']:.4f}\nReport: {res['report']}")
    return 0


def _demo_stream():
    from nids.sim.traffic import mixed_stream
    start = 1_700_000_000.0
    for seed in itertools.count():
        yield from mixed_stream(duration=60.0, start=start + seed * 60.0, flows_per_sec=15.0, seed=seed)


def cmd_run(a: argparse.Namespace) -> int:
    from nids.engine.alerts import AlertStore, TrafficStats
    from nids.engine.classifier import FlowClassifier
    from nids.pipeline import Pipeline
    from nids.web.app import create_app

    clf = FlowClassifier(a.model)
    alerts = AlertStore(a.db)
    stats = TrafficStats()
    pipe = Pipeline(clf, alerts, stats)

    if a.pcap:
        from nids.capture.sniffer import read_pcap
        pipe.start_replay(read_pcap(a.pcap), speed=a.speed, label=f"pcap:{Path(a.pcap).name}")
    elif a.demo:
        pipe.start_replay(_demo_stream(), speed=1.0, label="demo (synthetic)")
    else:
        pipe.start_live(a.iface, a.bpf)

    info = lambda: {"model": clf.name, "dataset": clf.dataset, "source": pipe.source_label, "dropped": pipe.dropped}
    app = create_app(alerts, stats, info)
    print(f"Dashboard: http://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)
    finally:
        pipe.stop()
        alerts.close()
    return 0


def cmd_interfaces(_: argparse.Namespace) -> int:
    from nids.capture.sniffer import list_interfaces
    for name in list_interfaces():
        print(name)
    return 0


def cmd_make_pcap(a: argparse.Namespace) -> int:
    from nids.tools.make_pcap import write_demo_pcap
    n = write_demo_pcap(a.out, duration=a.duration, flows_per_sec=a.rate)
    print(f"Wrote {n} packets to {a.out}")
    return 0


def cmd_parity(a: argparse.Namespace) -> int:
    from nids.tools.parity import run
    report = run(Path(a.pcap), Path(a.csv), a.limit, Path(a.out))
    print(report.to_string(index=False))
    print(f"\nSaved: {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nids", description="ML-based Network Intrusion Detection System")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train and compare models")
    t.add_argument("--data-dir", default=str(config.DATA_DIR))
    t.add_argument("--sample-frac", type=float, default=None, help="subsample each CSV (e.g. 0.2) for faster runs")
    t.add_argument("--models", nargs="+", default=["RF", "XGB", "SVM", "KNN"], choices=["RF", "XGB", "SVM", "KNN"])
    t.add_argument("--max-per-class", type=int, default=200_000)
    t.add_argument("--min-per-class", type=int, default=20_000)
    t.add_argument("--svm-max-train", type=int, default=50_000)
    t.add_argument("--max-eval-rows", type=int, default=200_000)
    t.add_argument("--no-balance", action="store_true")
    t.add_argument("--synthetic", type=int, metavar="N", help="train on N synthetic flows/class instead of CICIDS (smoke test)")
    t.set_defaults(fn=cmd_train)

    r = sub.add_parser("run", help="run detection + dashboard")
    src = r.add_mutually_exclusive_group()
    src.add_argument("--iface", help="network interface to sniff (needs admin + Npcap/libpcap)")
    src.add_argument("--pcap", help="replay a PCAP file instead of live capture")
    src.add_argument("--demo", action="store_true", help="feed endless synthetic traffic (no capture needed)")
    r.add_argument("--speed", type=float, default=1.0, help="PCAP replay speed (0 = as fast as possible)")
    r.add_argument("--bpf", default="ip or ip6")
    r.add_argument("--model", default=str(config.MODELS_DIR / "model.joblib"))
    r.add_argument("--db", default=str(config.DB_PATH))
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=5000)
    r.set_defaults(fn=cmd_run)

    sub.add_parser("interfaces", help="list capture interfaces").set_defaults(fn=cmd_interfaces)

    m = sub.add_parser("make-pcap", help="write a synthetic mixed-traffic PCAP")
    m.add_argument("--out", default=str(config.ROOT / "data" / "demo.pcap"))
    m.add_argument("--duration", type=float, default=30.0)
    m.add_argument("--rate", type=float, default=20.0, help="flows per second")
    m.set_defaults(fn=cmd_make_pcap)

    pr = sub.add_parser("parity", help="compare our features to CICIDS reference CSV for a PCAP")
    pr.add_argument("--pcap", required=True)
    pr.add_argument("--csv", required=True, help="GeneratedLabelledFlows CSV for the same day")
    pr.add_argument("--limit", type=int, default=2_000_000, help="max packets to read")
    pr.add_argument("--out", default=str(config.REPORTS_DIR / "parity.csv"))
    pr.set_defaults(fn=cmd_parity)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
