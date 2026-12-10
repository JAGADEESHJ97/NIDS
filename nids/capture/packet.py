"""Scapy-independent packet record passed between capture and flow layers."""
from __future__ import annotations

from dataclasses import dataclass

TCP, UDP = 6, 17

# TCP flag bits
FIN, SYN, RST, PSH, ACK, URG = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20


@dataclass(slots=True)
class PacketInfo:
    ts: float            # epoch seconds
    src: str
    dst: str
    sport: int
    dport: int
    proto: int           # 6 = TCP, 17 = UDP
    payload_len: int     # L4 payload bytes (CICFlowMeter "packet length")
    wire_len: int = 0    # full frame length, used for traffic-volume stats
    flags: int = 0       # TCP flag bitmask
    window: int = 0      # TCP window size

    def has(self, flag: int) -> bool:
        return bool(self.flags & flag)
