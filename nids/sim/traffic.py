"""Synthetic packet-sequence generator for each class.

Used for: smoke-testing the training pipeline without the 1 GB dataset, building a
demo PCAP, and the dashboard's --demo mode. These patterns are simplified caricatures
of each attack; a model trained on them is NOT a substitute for CICIDS 2017 training.
"""
from __future__ import annotations

import random
from collections.abc import Iterator

import pandas as pd

from nids import config
from nids.capture.packet import ACK, FIN, PSH, RST, SYN, TCP, UDP, PacketInfo
from nids.features.extract import extract
from nids.features.flow import FlowTable

VICTIM = "10.0.0.10"


def _ip(rng: random.Random, net: str = "192.168.1") -> str:
    return f"{net}.{rng.randint(2, 254)}"


def _hdr(proto: int) -> int:
    return 54 if proto == TCP else 42


def _pk(ts, src, dst, sp, dp, n=0, flags=0, win=0, proto=TCP) -> PacketInfo:
    return PacketInfo(ts, src, dst, sp, dp, proto, n, n + _hdr(proto), flags, win)


def _handshake(t, c, s, cp, sp, win_c, win_s, rng):
    yield _pk(t, c, s, cp, sp, flags=SYN, win=win_c); t += rng.uniform(1e-4, 5e-3)
    yield _pk(t, s, c, sp, cp, flags=SYN | ACK, win=win_s); t += rng.uniform(1e-4, 2e-3)
    yield _pk(t, c, s, cp, sp, flags=ACK, win=win_c)


def benign(t: float, rng: random.Random) -> list[PacketInfo]:
    c, s = _ip(rng), _ip(rng, "172.16.0")
    cp = rng.randint(30000, 65000)
    if rng.random() < 0.3:  # DNS
        q = rng.randint(30, 80)
        return [_pk(t, c, s, cp, 53, q, proto=UDP), _pk(t + rng.uniform(5e-3, 0.08), s, c, 53, cp, rng.randint(80, 400), proto=UDP)]
    sp = rng.choice([80, 443, 443, 8080, 22])
    win_c, win_s = rng.choice([64240, 65535, 29200]), rng.choice([65160, 28960, 65535])
    out = list(_handshake(t, c, s, cp, sp, win_c, win_s, rng))
    t = out[-1].ts
    for _ in range(rng.randint(2, 15)):
        t += rng.uniform(0.01, 0.6)
        out.append(_pk(t, c, s, cp, sp, rng.randint(80, 900), PSH | ACK, win_c))
        for _ in range(rng.randint(1, 6)):
            t += rng.uniform(1e-3, 0.05)
            out.append(_pk(t, s, c, sp, cp, rng.randint(400, 1460), ACK, win_s))
    t += rng.uniform(0.05, 2.0)
    out.append(_pk(t, c, s, cp, sp, flags=FIN | ACK, win=win_c))
    return out


def dos(t: float, rng: random.Random) -> list[PacketInfo]:
    """HTTP flood (Hulk-like): one big randomised GET per connection, tiny/no reply, abrupt close."""
    c = _ip(rng, "205.174.165")
    cp = rng.randint(1024, 65000)
    out = list(_handshake(t, c, VICTIM, cp, 80, 29200, 28960, rng))
    t = out[-1].ts + rng.uniform(1e-5, 5e-4)
    out.append(_pk(t, c, VICTIM, cp, 80, rng.randint(300, 600), PSH | ACK, 229))
    if rng.random() < 0.6:
        t += rng.uniform(1e-3, 0.02)
        out.append(_pk(t, VICTIM, c, 80, cp, rng.randint(0, 20), ACK, 235))
    t += rng.uniform(1e-4, 1e-2)
    out.append(_pk(t, c, VICTIM, cp, 80, flags=RST | ACK, win=0))
    return out


def ddos(t: float, rng: random.Random) -> list[PacketInfo]:
    """LOIC-like: many distinct sources, repeated small pushes, server keeps quiet."""
    c = _ip(rng, f"10.{rng.randint(1, 250)}.{rng.randint(0, 255)}")
    cp = rng.randint(1024, 65000)
    out = list(_handshake(t, c, VICTIM, cp, 80, 8192, 29200, rng))
    t = out[-1].ts
    for _ in range(rng.randint(2, 5)):
        t += rng.uniform(1e-4, 3e-3)
        out.append(_pk(t, c, VICTIM, cp, 80, rng.choice([0, 6, 20]), PSH | ACK, 256))
    t += rng.uniform(0.5, 3.0)
    out.append(_pk(t, VICTIM, c, 80, cp, 0, FIN | ACK, 229))
    return out


def portscan(t: float, rng: random.Random) -> list[PacketInfo]:
    """SYN scan probe: SYN -> RST/ACK (closed) or SYN/ACK + RST (open)."""
    c, cp, dp = "172.16.0.1", rng.randint(40000, 60000), rng.randint(1, 10000)
    out = [_pk(t, c, VICTIM, cp, dp, flags=SYN, win=1024)]
    t += rng.uniform(2e-5, 3e-4)
    if rng.random() < 0.9:
        out.append(_pk(t, VICTIM, c, dp, cp, flags=RST | ACK, win=0))
    else:
        out.append(_pk(t, VICTIM, c, dp, cp, flags=SYN | ACK, win=29200))
        out.append(_pk(t + 1e-5, c, VICTIM, cp, dp, flags=RST, win=0))
    return out


def bruteforce(t: float, rng: random.Random) -> list[PacketInfo]:
    """FTP/SSH password guessing: banner, USER/PASS exchanges, failure, close."""
    c, sp = "172.16.0.1", rng.choice([21, 22])
    cp = rng.randint(30000, 60000)
    out = list(_handshake(t, c, VICTIM, cp, sp, 29200, 28960, rng))
    t = out[-1].ts + rng.uniform(1e-3, 0.01)
    out.append(_pk(t, VICTIM, c, sp, cp, rng.randint(20, 40), PSH | ACK, 227))
    for _ in range(rng.randint(1, 3)):
        for n_c, n_s in ((rng.randint(10, 20), rng.randint(30, 40)), (rng.randint(12, 24), rng.randint(20, 30))):
            t += rng.uniform(5e-4, 5e-3)
            out.append(_pk(t, c, VICTIM, cp, sp, n_c, PSH | ACK, 229))
            t += rng.uniform(0.5, 3.0) if n_s < 31 else rng.uniform(1e-3, 0.01)
            out.append(_pk(t, VICTIM, c, sp, cp, n_s, PSH | ACK, 227))
    t += rng.uniform(1e-3, 0.01)
    out.append(_pk(t, c, VICTIM, cp, sp, flags=FIN | ACK, win=229))
    return out


GENERATORS = {"BENIGN": benign, "DoS": dos, "DDoS": ddos, "PortScan": portscan, "BruteForce": bruteforce}
# Representative raw CICIDS label per class, so synthetic rows pass through map_labels().
RAW_LABEL = {"BENIGN": "BENIGN", "DoS": "DoS Hulk", "DDoS": "DDoS", "PortScan": "PortScan", "BruteForce": "FTP-Patator"}


def synthetic_dataset(n_per_class: int = 2000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """CICIDS-shaped DataFrame (FEATURES + raw Label) built by running generated flows through the real extractor."""
    rng = random.Random(seed)
    rows = []
    for cls, gen in GENERATORS.items():
        for _ in range(n_per_class):
            table = FlowTable()
            flows = []
            for p in gen(1_700_000_000.0, rng):
                flows += table.add(p)
            flows += table.flush()
            for f in flows:
                rows.append({**extract(f), "Label": RAW_LABEL[cls]})
    return pd.DataFrame(rows)


def mixed_stream(
    duration: float = 60.0,
    start: float = 1_700_000_000.0,
    flows_per_sec: float = 20.0,
    attack_mix: dict[str, float] | None = None,
    seed: int = 7,
) -> Iterator[PacketInfo]:
    """Time-ordered packet stream: mostly benign with bursts of each attack."""
    rng = random.Random(seed)
    mix = attack_mix or {"BENIGN": 0.7, "PortScan": 0.1, "DoS": 0.08, "DDoS": 0.07, "BruteForce": 0.05}
    names, weights = zip(*mix.items())
    pkts: list[PacketInfo] = []
    t = start
    while t < start + duration:
        t += rng.expovariate(flows_per_sec)
        pkts += GENERATORS[rng.choices(names, weights)[0]](t, rng)
    pkts.sort(key=lambda p: p.ts)
    yield from pkts
