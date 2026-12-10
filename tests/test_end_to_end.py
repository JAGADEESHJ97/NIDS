"""Train on synthetic data, then push a synthetic PCAP through the real pipeline and web API."""
import pytest

from nids import config
from nids.capture.sniffer import read_pcap
from nids.engine.alerts import AlertStore, TrafficStats
from nids.engine.classifier import FlowClassifier
from nids.ml.preprocess import prepare
from nids.ml.train import train_all
from nids.pipeline import Pipeline
from nids.sim.traffic import synthetic_dataset
from nids.tools.make_pcap import write_demo_pcap
from nids.web.app import create_app


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    df = synthetic_dataset(n_per_class=300)
    s = prepare(df, max_per_class=300, min_per_class=200)
    res = train_all(s, models=["RF", "XGB", "KNN", "SVM"], out_models=d / "models", out_reports=d / "reports",
                    svm_max_train=1000, max_eval_rows=None, dataset_note="synthetic-test")
    assert (d / "reports" / "model_comparison.md").exists()
    assert res["results"][res["best"]]["macro_f1"] > 0.9
    return d / "models" / "model.joblib"


def test_classifier_bundle(model_path):
    clf = FlowClassifier(model_path)
    assert clf.classes == config.CLASSES and clf.features == config.FEATURES
    assert clf.predict([]) == []


def test_pcap_through_pipeline_and_api(model_path, tmp_path):
    pcap = tmp_path / "demo.pcap"
    n = write_demo_pcap(pcap, duration=10, flows_per_sec=20, seed=3)
    assert n > 100
    assert sum(1 for _ in read_pcap(pcap)) == n

    alerts, stats = AlertStore(":memory:"), TrafficStats()
    pipe = Pipeline(FlowClassifier(model_path), alerts, stats)
    pipe.start_replay(read_pcap(pcap), speed=0)
    assert pipe.wait_source(timeout=60)
    pipe.stop()

    s = stats.summary()
    assert s["packets"] == n and s["flows"] > 100
    detected = {k for k, v in s["by_label"].items() if v and k != "BENIGN"}
    assert {"PortScan", "DoS", "DDoS", "BruteForce"} <= detected
    assert s["threats"] > 0 and alerts.history()

    app = create_app(alerts, stats, lambda: {"model": "x", "source": "test"})
    c = app.test_client()
    assert c.get("/").status_code == 200
    st = c.get("/api/stats").get_json()
    assert st["packets"] == n and st["model"] == "x"
    assert isinstance(c.get("/api/traffic").get_json(), list)
    assert c.get("/api/alerts?limit=5").get_json()
    assert set(c.get("/api/attack_breakdown").get_json()) == set(config.CLASSES) - {"BENIGN"}
    assert c.get("/api/alerts/history?label=Nope").status_code == 400
