from nids.engine.alerts import AlertStore, TrafficStats, severity_for


def store(**kw):
    return AlertStore(":memory:", **kw)


def rec(s, ts, src="1.2.3.4", label="PortScan", conf=0.95):
    return s.record(ts=ts, src_ip=src, dst_ip="10.0.0.10", dst_port=22, proto=6, label=label, confidence=conf)


def test_benign_and_low_confidence_not_alerted():
    s = store(min_confidence=0.6)
    assert s.record(ts=0, src_ip="a", dst_ip="b", dst_port=1, proto=6, label="BENIGN", confidence=0.99) is None
    assert rec(s, 0, conf=0.5) is None
    assert s.history() == []


def test_dedup_within_window_then_new_alert_after():
    s = store(dedup_window=30)
    a1 = rec(s, 100)
    a2 = rec(s, 110)
    assert a1.id == a2.id and a2.count == 2
    a3 = rec(s, 200)
    assert a3.id != a1.id
    other = rec(s, 201, src="9.9.9.9")
    assert other.id not in (a1.id, a3.id)
    hist = s.history()
    assert len(hist) == 3 and {h["count"] for h in hist} == {2, 1}
    assert len(s.history(label="PortScan")) == 3 and s.history(label="DoS") == []


def test_severity_mapping():
    assert severity_for("DDoS", 0.99) == "critical"
    assert severity_for("DDoS", 0.65) == "high"
    assert severity_for("PortScan", 0.9) == "medium"


def test_traffic_stats_counts():
    st = TrafficStats()
    for _ in range(5):
        st.on_packet(100)
    st.on_flow("BENIGN", 0.9, False)
    st.on_flow("DoS", 0.9, True)
    st.on_flow("DoS", 0.4, False)
    s = st.summary()
    assert s["packets"] == 5 and s["bytes"] == 500 and s["flows"] == 3
    assert s["threats"] == 1 and s["suspicious"] == 1 and s["by_label"]["DoS"] == 2
    assert sum(p["packets"] for p in st.series()) == 5
