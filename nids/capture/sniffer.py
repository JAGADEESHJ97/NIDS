"""Packet sources: live interface (Scapy sniff) and PCAP files.

Live capture needs libpcap/Npcap and admin/root privileges.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from nids.capture.packet import TCP, UDP, PacketInfo

log = logging.getLogger(__name__)


def parse(pkt) -> PacketInfo | None:
    """Scapy packet -> PacketInfo. Returns None for non-IPv4/IPv6 TCP/UDP traffic."""
    from scapy.layers.inet import IP, TCP as STCP, UDP as SUDP
    from scapy.layers.inet6 import IPv6

    if IP in pkt:
        ip = pkt[IP]
    elif IPv6 in pkt:
        ip = pkt[IPv6]
    else:
        return None
    ts = float(pkt.time)
    wire = len(pkt)
    if STCP in pkt:
        l4 = pkt[STCP]
        return PacketInfo(ts, ip.src, ip.dst, int(l4.sport), int(l4.dport), TCP,
                          _payload_len(l4), wire, int(l4.flags), int(l4.window))
    if SUDP in pkt:
        l4 = pkt[SUDP]
        return PacketInfo(ts, ip.src, ip.dst, int(l4.sport), int(l4.dport), UDP, _payload_len(l4), wire)
    return None


def _payload_len(l4) -> int:
    """Transport payload bytes, excluding link-layer padding.

    Ethernet pads frames to 60 bytes, and Scapy stores the pad bytes as a Padding layer under TCP/UDP.
    Counting them would give a bare SYN a 6-byte "payload" on real captures, unlike CICFlowMeter.
    """
    from scapy.packet import Padding

    pad = l4.getlayer(Padding)
    return len(bytes(l4.payload)) - (len(pad.load) if pad is not None else 0)


def read_pcap(path: str | Path) -> Iterator[PacketInfo]:
    """Stream a PCAP/PCAPNG file without loading it into memory."""
    from scapy.utils import PcapReader

    with PcapReader(str(path)) as reader:
        for pkt in reader:
            info = parse(pkt)
            if info is not None:
                yield info


def list_interfaces() -> list[str]:
    from scapy.all import conf
    return [str(i.name) for i in conf.ifaces.values()]


class LiveSniffer:
    """Background Scapy sniffer pushing PacketInfo into a callback."""

    def __init__(self, iface: str | None, on_packet: Callable[[PacketInfo], None], bpf: str | None = "ip or ip6") -> None:
        self.iface, self.on_packet, self.bpf = iface, on_packet, bpf
        self._sniffer = None

    def _handle(self, pkt) -> None:
        try:
            info = parse(pkt)
        except Exception:  # malformed packet must never kill capture
            log.debug("parse failed", exc_info=True)
            return
        if info is not None:
            self.on_packet(info)

    def start(self) -> None:
        from scapy.all import AsyncSniffer

        self._sniffer = AsyncSniffer(iface=self.iface, filter=self.bpf, prn=self._handle, store=False)
        self._sniffer.start()
        log.info("Sniffing on %s (filter=%r)", self.iface or "default interface", self.bpf)

    def stop(self) -> None:
        if self._sniffer is not None and self._sniffer.running:
            self._sniffer.stop()


class PcapReplayer(threading.Thread):
    """Feed a PCAP (or any PacketInfo iterator) into the pipeline, optionally in real time.

    speed=0 -> as fast as possible; speed=1 -> original timing; timestamps are
    rebased to "now" so the dashboard timeline looks live.
    """

    def __init__(self, source: Iterator[PacketInfo], on_packet: Callable[[PacketInfo], None],
                 speed: float = 1.0, on_done: Callable[[], None] | None = None) -> None:
        super().__init__(daemon=True, name="pcap-replay")
        self.source, self.on_packet, self.speed, self.on_done = source, on_packet, speed, on_done
        self._stop = threading.Event()

    def run(self) -> None:
        first_ts = wall0 = None
        for p in self.source:
            if self._stop.is_set():
                break
            if first_ts is None:
                first_ts, wall0 = p.ts, time.time()
            offset = p.ts - first_ts
            if self.speed > 0:
                delay = wall0 + offset / self.speed - time.time()
                if delay > 0 and self._stop.wait(delay):
                    break
                p.ts = wall0 + offset / self.speed
            else:
                p.ts = wall0 + offset
            self.on_packet(p)
        if self.on_done:
            self.on_done()

    def stop(self) -> None:
        self._stop.set()
