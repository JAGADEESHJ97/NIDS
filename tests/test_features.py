import math

import pytest

from nids import config
from nids.capture.packet import ACK, FIN, PSH, RST, SYN, TCP, UDP, PacketInfo
from nids.features.extract import extract
from nids.features.flow import FlowTable, flow_key

T0 = 1_000.0


def pk(dt, src, dst, sp, dp, n=0, flags=0, win=0, proto=TCP):
    return PacketInfo(T0 + dt, src, dst, sp, dp, proto, n, n + 54, flags, win)


def tcp_session():
    c, s = "10.0.0.1", "10.0.0.2"
    return [
        pk(0.000, c, s, 5000, 80, 0, SYN, 64240),
        pk(0.001, s, c, 80, 5000, 0, SYN | ACK, 65160),
        pk(0.002, c, s, 5000, 80, 0, ACK, 64240),
        pk(0.010, c, s, 5000, 80, 100, PSH | ACK, 64240),
        pk(0.020, s, c, 80, 5000, 1000, ACK, 65160),
        pk(0.030, s, c, 80, 5000, 500, PSH | ACK, 65160),
        pk(0.100, c, s, 5000, 80, 0, FIN | ACK, 64240),
    ]


def run(packets, **kw):
    t = FlowTable(**kw)
    done = []
    for p in packets:
        done += t.add(p)
    return done, t


def test_flow_key_is_direction_agnostic():
    a = pk(0, "1.1.1.1", "2.2.2.2", 10, 20)
    b = pk(0, "2.2.2.2", "1.1.1.1", 20, 10)
    assert flow_key(a) == flow_key(b)


def test_fin_terminates_and_direction_from_first_packet():
    done, table = run(tcp_session())
    assert len(done) == 1 and len(table) == 0
    f = done[0]
    assert (f.src, f.dport) == ("10.0.0.1", 80)
    assert len(f.fwd) == 4 and len(f.bwd) == 3


def test_feature_values_match_cicflowmeter_definitions():
    (f,), _ = run(tcp_session())
    x = extract(f)
    assert list(x) == config.FEATURES
    assert x["Destination Port"] == 80
    assert x["Flow Duration"] == pytest.approx(100_000)          # 0.1 s in µs
    assert x["Total Fwd Packets"] == 4 and x["Total Backward Packets"] == 3
    assert x["Total Length of Fwd Packets"] == 100
    assert x["Total Length of Bwd Packets"] == 1500
    assert x["Fwd Packet Length Max"] == 100 and x["Fwd Packet Length Min"] == 0
    assert x["Fwd Packet Length Mean"] == pytest.approx(25)
    assert x["Fwd Packet Length Std"] == pytest.approx(50)       # sample std of [0,0,0,100]
    assert x["Bwd Packet Length Mean"] == pytest.approx(500)
    assert x["Flow Bytes/s"] == pytest.approx(1600 / 0.1)
    assert x["Flow Packets/s"] == pytest.approx(70)
    assert x["Flow IAT Max"] == pytest.approx(70_000)
    assert x["Flow IAT Min"] == pytest.approx(1_000)
    assert x["Flow IAT Mean"] == pytest.approx(100_000 / 6)
    assert x["Fwd IAT Total"] == pytest.approx(100_000)
    assert x["Bwd IAT Total"] == pytest.approx(29_000)
    assert x["SYN Flag Count"] == 2 and x["FIN Flag Count"] == 1
    assert x["ACK Flag Count"] == 6 and x["PSH Flag Count"] == 2
    assert x["Init_Win_bytes_forward"] == 64240
    assert x["Init_Win_bytes_backward"] == 65160
    assert x["Max Packet Length"] == 1000


def test_rst_terminates_portscan_probe():
    done, _ = run([pk(0, "a", "b", 40000, 22, 0, SYN, 1024), pk(0.0001, "b", "a", 22, 40000, 0, RST | ACK)])
    (f,) = done
    x = extract(f)
    assert x["RST Flag Count"] == 1 and x["Init_Win_bytes_backward"] == 0


def test_idle_timeout_splits_flow_and_expire():
    p1 = pk(0, "a", "b", 1, 53, 40, proto=UDP)
    p2 = pk(20, "a", "b", 1, 53, 40, proto=UDP)
    done, t = run([p1, p2], idle_timeout=5, active_timeout=120)
    assert len(done) == 1 and len(t) == 1
    assert len(t.expire(T0 + 100)) == 1 and len(t) == 0


def test_zero_duration_flow_has_finite_rates_and_udp_window_minus_one():
    t = FlowTable()
    t.add(pk(0, "a", "b", 1, 53, 40, proto=UDP))
    (f,) = t.flush()
    x = extract(f)
    assert all(math.isfinite(v) for v in x.values())
    assert x["Flow Bytes/s"] == 0
    assert x["Init_Win_bytes_forward"] == -1 and x["Init_Win_bytes_backward"] == -1


def test_table_capacity_evicts_oldest():
    t = FlowTable(max_flows=2)
    t.add(pk(0, "a", "b", 1, 2, proto=UDP))
    t.add(pk(1, "a", "b", 3, 4, proto=UDP))
    out = t.add(pk(2, "a", "b", 5, 6, proto=UDP))
    assert len(out) == 1 and out[0].sport == 1 and len(t) == 2


def test_ethernet_padding_is_not_counted_as_payload():
    from scapy.layers.inet import IP, TCP as STCP
    from scapy.layers.l2 import Ether
    from nids.capture.sniffer import parse

    macs = {"src": "02:00:00:00:00:01", "dst": "02:00:00:00:00:02"}
    ip = IP(src="10.0.0.1", dst="10.0.0.2")
    # A bare SYN frame is 54 bytes; Ethernet pads it to 60. Re-dissect so Scapy sees the pad bytes.
    syn = Ether(bytes(Ether(**macs) / ip / STCP(sport=1234, dport=80, flags="S")) + bytes(6))
    syn.time = 1.0
    info = parse(syn)
    assert info is not None and info.payload_len == 0 and info.wire_len == 60

    data = Ether(bytes(Ether(**macs) / ip / STCP(sport=1234, dport=80, flags="PA") / (b"x" * 20)))
    data.time = 1.0
    assert parse(data).payload_len == 20
