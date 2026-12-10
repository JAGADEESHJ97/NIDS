"""Flow -> CICIDS 2017-compatible feature vector.

Definitions follow CICFlowMeter-V3 (the tool that produced CICIDS 2017):
  * packet length = transport-layer payload bytes
  * times (duration, IAT) in microseconds
  * std = sample standard deviation (n-1), 0 when fewer than 2 values
  * Init_Win_bytes_* = TCP window of the first packet in that direction, -1 if none

One deliberate deviation: CICFlowMeter emits Infinity for rates when duration == 0.
Those rows are dropped at training time, so live flows with zero duration get rate 0
rather than an out-of-distribution value.
"""
from __future__ import annotations

import math

from nids import config
from nids.capture.packet import ACK, FIN, PSH, RST, SYN, TCP
from nids.features.flow import Flow


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))


def _iats(ts: list[float]) -> list[float]:
    return [(b - a) * 1e6 for a, b in zip(ts, ts[1:])]


def extract(flow: Flow) -> dict[str, float]:
    fwd_len = [p.payload_len for p in flow.fwd]
    bwd_len = [p.payload_len for p in flow.bwd]
    all_pk = flow.packets
    all_len = [p.payload_len for p in all_pk]

    duration_us = (flow.last - flow.start) * 1e6
    dur_s = duration_us / 1e6
    total_bytes = sum(all_len)

    flow_iat = _iats([p.ts for p in all_pk])
    fwd_iat = _iats(sorted(p.ts for p in flow.fwd))
    bwd_iat = _iats(sorted(p.ts for p in flow.bwd))

    def rate(x: float) -> float:
        return x / dur_s if dur_s > 0 else 0.0

    def flag_count(bit: int) -> int:
        return sum(1 for p in all_pk if p.flags & bit)

    def init_win(pkts) -> int:
        return pkts[0].window if pkts and flow.proto == TCP else -1

    feats = {
        "Destination Port": flow.dport,
        "Flow Duration": duration_us,
        "Total Fwd Packets": len(flow.fwd),
        "Total Backward Packets": len(flow.bwd),
        "Total Length of Fwd Packets": sum(fwd_len),
        "Total Length of Bwd Packets": sum(bwd_len),
        "Fwd Packet Length Max": max(fwd_len, default=0),
        "Fwd Packet Length Min": min(fwd_len, default=0),
        "Fwd Packet Length Mean": _mean(fwd_len),
        "Fwd Packet Length Std": _std(fwd_len),
        "Bwd Packet Length Max": max(bwd_len, default=0),
        "Bwd Packet Length Min": min(bwd_len, default=0),
        "Bwd Packet Length Mean": _mean(bwd_len),
        "Bwd Packet Length Std": _std(bwd_len),
        "Flow Bytes/s": rate(total_bytes),
        "Flow Packets/s": rate(len(all_pk)),
        "Flow IAT Mean": _mean(flow_iat),
        "Flow IAT Std": _std(flow_iat),
        "Flow IAT Max": max(flow_iat, default=0.0),
        "Flow IAT Min": min(flow_iat, default=0.0),
        "Fwd IAT Total": sum(fwd_iat),
        "Fwd IAT Mean": _mean(fwd_iat),
        "Bwd IAT Total": sum(bwd_iat),
        "Bwd IAT Mean": _mean(bwd_iat),
        "Fwd Packets/s": rate(len(flow.fwd)),
        "Bwd Packets/s": rate(len(flow.bwd)),
        "Min Packet Length": min(all_len, default=0),
        "Max Packet Length": max(all_len, default=0),
        "Packet Length Mean": _mean(all_len),
        "Packet Length Std": _std(all_len),
        "FIN Flag Count": flag_count(FIN),
        "SYN Flag Count": flag_count(SYN),
        "RST Flag Count": flag_count(RST),
        "PSH Flag Count": flag_count(PSH),
        "ACK Flag Count": flag_count(ACK),
        "Init_Win_bytes_forward": init_win(flow.fwd),
        "Init_Win_bytes_backward": init_win(flow.bwd),
    }
    # Guard the contract: exactly the configured features, in order.
    return {k: float(feats[k]) for k in config.FEATURES}
