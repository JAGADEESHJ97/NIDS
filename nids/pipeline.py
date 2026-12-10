"""Glue: packet source -> flow table -> feature extraction -> classifier -> alerts/stats.

Threads:
  * capture thread (Scapy AsyncSniffer or PcapReplayer) -> enqueues PacketInfo
  * processor thread -> owns the FlowTable, classifies finished flows in small batches
  * Flask (main thread) -> reads AlertStore / TrafficStats
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Iterator

from nids.capture.packet import PacketInfo
from nids.engine.alerts import AlertStore, TrafficStats
from nids.engine.classifier import FlowClassifier
from nids.features.extract import extract
from nids.features.flow import Flow, FlowTable

log = logging.getLogger(__name__)

_DONE = object()


class Pipeline:
    def __init__(self, classifier: FlowClassifier, alerts: AlertStore, stats: TrafficStats | None = None,
                 flow_table: FlowTable | None = None, queue_size: int = 200_000, batch_size: int = 64) -> None:
        self.classifier = classifier
        self.alerts = alerts
        self.stats = stats or TrafficStats()
        self.table = flow_table or FlowTable()
        self.batch_size = batch_size
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._source_done = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True, name="flow-processor")
        self._source = None
        self.dropped = 0
        self.source_label = "idle"

    # ---- packet ingress (called from capture thread) ----
    def submit(self, p: PacketInfo) -> None:
        self.stats.on_packet(p.wire_len)
        try:
            self._q.put_nowait(p)
        except queue.Full:
            self.dropped += 1

    def source_finished(self) -> None:
        self._q.put(_DONE)

    # ---- lifecycle ----
    def start_live(self, iface: str | None, bpf: str | None = "ip or ip6") -> None:
        from nids.capture.sniffer import LiveSniffer
        self._source = LiveSniffer(iface, self.submit, bpf)
        self.source_label = f"live:{iface or 'default'}"
        self._worker.start()
        self._source.start()

    def start_replay(self, packets: Iterator[PacketInfo], speed: float = 1.0, label: str = "replay") -> None:
        from nids.capture.sniffer import PcapReplayer
        self._source = PcapReplayer(packets, self.submit, speed, on_done=self.source_finished)
        self.source_label = label
        self._worker.start()
        self._source.start()

    def stop(self) -> None:
        if self._source is not None:
            self._source.stop()
        self._stop.set()
        self._q.put(_DONE)
        self._worker.join(timeout=5)

    def wait_source(self, timeout: float | None = None) -> bool:
        return self._source_done.wait(timeout)

    # ---- processing (single thread owns the flow table) ----
    def _run(self) -> None:
        pending: list[Flow] = []
        clock = 0.0
        last_expire = time.monotonic()
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                item = None
            if item is _DONE:
                pending += self.table.flush()
                self._classify(pending)
                pending = []
                self._source_done.set()
                if self._stop.is_set():
                    break
                continue
            if item is not None:
                clock = max(clock, item.ts)
                pending += self.table.add(item)
            if time.monotonic() - last_expire >= 1.0:
                pending += self.table.expire(max(clock, time.time()))
                last_expire = time.monotonic()
            if pending and (len(pending) >= self.batch_size or item is None or self._q.empty()):
                self._classify(pending)
                pending = []

    def _classify(self, flows: list[Flow]) -> None:
        if not flows:
            return
        try:
            preds = self.classifier.predict([extract(f) for f in flows])
        except Exception:
            log.exception("Classification failed for %d flows", len(flows))
            return
        for f, pr in zip(flows, preds):
            alert = self.alerts.record(
                ts=f.last, src_ip=f.src, dst_ip=f.dst, dst_port=f.dport, proto=f.proto,
                label=pr.label, confidence=pr.confidence,
                details={"flow_id": f.flow_id, "fwd_pkts": len(f.fwd), "bwd_pkts": len(f.bwd),
                         "duration_ms": round((f.last - f.start) * 1e3, 3)},
            ) if pr.label != "BENIGN" else None
            self.stats.on_flow(pr.label, pr.confidence, alerted=alert is not None)
