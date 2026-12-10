"""Write a synthetic mixed-traffic PCAP (benign + each attack type) for offline testing."""
from __future__ import annotations

from pathlib import Path

from nids.capture.packet import TCP, PacketInfo
from nids.sim.traffic import mixed_stream


def to_scapy(p: PacketInfo):
    from scapy.layers.inet import IP, TCP as STCP, UDP as SUDP
    from scapy.layers.l2 import Ether
    from scapy.packet import Raw

    l4 = STCP(sport=p.sport, dport=p.dport, flags=p.flags, window=p.window) if p.proto == TCP else SUDP(sport=p.sport, dport=p.dport)
    # Fixed MACs: Ether() with no src would make Scapy resolve a local interface (fails without Npcap).
    pkt = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / IP(src=p.src, dst=p.dst) / l4
    if p.payload_len:
        pkt = pkt / Raw(b"\x00" * p.payload_len)
    pkt.time = p.ts
    return pkt


def write_demo_pcap(path: str | Path, duration: float = 30.0, flows_per_sec: float = 20.0, seed: int = 7) -> int:
    from scapy.utils import PcapWriter

    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with PcapWriter(str(path), sync=False) as w:
        for p in mixed_stream(duration=duration, flows_per_sec=flows_per_sec, seed=seed):
            w.write(to_scapy(p))
            n += 1
    return n
