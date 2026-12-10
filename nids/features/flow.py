"""Bidirectional flow table keyed by 5-tuple.

Direction follows CICFlowMeter: the source of the first packet seen is "forward".
A flow finishes on FIN or RST, after FLOW_IDLE_TIMEOUT without packets, or once it
has been open FLOW_ACTIVE_TIMEOUT seconds.

Not thread-safe by design: a single processing thread owns the table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from nids import config
from nids.capture.packet import FIN, RST, TCP, PacketInfo

FlowKey = tuple[str, int, str, int, int]


def flow_key(p: PacketInfo) -> FlowKey:
    """Direction-agnostic key: endpoints sorted so both directions map to one flow."""
    a, b = (p.src, p.sport), (p.dst, p.dport)
    lo, hi = (a, b) if a <= b else (b, a)
    return (lo[0], lo[1], hi[0], hi[1], p.proto)


@dataclass
class Flow:
    src: str
    sport: int
    dst: str
    dport: int
    proto: int
    start: float
    last: float
    fwd: list[PacketInfo] = field(default_factory=list)
    bwd: list[PacketInfo] = field(default_factory=list)
    terminated: bool = False

    @classmethod
    def from_first(cls, p: PacketInfo) -> "Flow":
        return cls(p.src, p.sport, p.dst, p.dport, p.proto, p.ts, p.ts)

    def is_forward(self, p: PacketInfo) -> bool:
        return p.src == self.src and p.sport == self.sport

    def add(self, p: PacketInfo) -> None:
        (self.fwd if self.is_forward(p) else self.bwd).append(p)
        self.last = max(self.last, p.ts)
        if p.proto == TCP and (p.has(FIN) or p.has(RST)):
            self.terminated = True

    @property
    def packets(self) -> list[PacketInfo]:
        return sorted(self.fwd + self.bwd, key=lambda x: x.ts)

    @property
    def flow_id(self) -> str:
        return f"{self.src}-{self.dst}-{self.sport}-{self.dport}-{self.proto}"


class FlowTable:
    def __init__(
        self,
        idle_timeout: float = config.FLOW_IDLE_TIMEOUT,
        active_timeout: float = config.FLOW_ACTIVE_TIMEOUT,
        max_flows: int = config.FLOW_TABLE_MAX,
    ) -> None:
        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.max_flows = max_flows
        self._flows: dict[FlowKey, Flow] = {}

    def __len__(self) -> int:
        return len(self._flows)

    def add(self, p: PacketInfo) -> list[Flow]:
        """Add a packet; return any flows completed as a result."""
        done: list[Flow] = []
        key = flow_key(p)
        flow = self._flows.get(key)
        if flow is not None and (p.ts - flow.start > self.active_timeout or p.ts - flow.last > self.idle_timeout):
            done.append(self._flows.pop(key))
            flow = None
        if flow is None:
            if len(self._flows) >= self.max_flows:
                done.append(self._evict_oldest())
            flow = Flow.from_first(p)
            self._flows[key] = flow
        flow.add(p)
        if flow.terminated:
            done.append(self._flows.pop(key))
        return done

    def expire(self, now: float) -> list[Flow]:
        """Pop flows that are idle or past the active timeout as of `now`."""
        stale = [
            k for k, f in self._flows.items()
            if now - f.last > self.idle_timeout or now - f.start > self.active_timeout
        ]
        return [self._flows.pop(k) for k in stale]

    def flush(self) -> list[Flow]:
        flows = list(self._flows.values())
        self._flows.clear()
        return flows

    def _evict_oldest(self) -> Flow:
        key = min(self._flows, key=lambda k: self._flows[k].last)
        return self._flows.pop(key)
