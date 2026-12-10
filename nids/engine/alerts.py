"""Alert engine (SQLite persistence + in-memory feed) and live traffic statistics."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from nids import config

SEVERITY_ORDER = ["low", "medium", "high", "critical"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    last_ts     REAL NOT NULL,
    src_ip      TEXT NOT NULL,
    dst_ip      TEXT NOT NULL,
    dst_port    INTEGER,
    proto       INTEGER,
    label       TEXT NOT NULL,
    confidence  REAL NOT NULL,
    severity    TEXT NOT NULL,
    count       INTEGER NOT NULL DEFAULT 1,
    details     TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
CREATE INDEX IF NOT EXISTS idx_alerts_label ON alerts(label);
"""


def severity_for(label: str, confidence: float) -> str:
    base = config.BASE_SEVERITY.get(label, "medium")
    i = SEVERITY_ORDER.index(base)
    if confidence < 0.75:
        i = max(0, i - 1)
    return SEVERITY_ORDER[i]


@dataclass
class Alert:
    id: int
    ts: float
    last_ts: float
    src_ip: str
    dst_ip: str
    dst_port: int
    proto: int
    label: str
    confidence: float
    severity: str
    count: int = 1
    details: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)


class AlertStore:
    """Thread-safe: writes come from the processing thread, reads from Flask threads."""

    def __init__(
        self,
        db_path: str | Path = config.DB_PATH,
        dedup_window: float = config.ALERT_DEDUP_WINDOW,
        min_confidence: float = config.MIN_ALERT_CONFIDENCE,
        queue_size: int = config.ALERT_QUEUE_SIZE,
    ) -> None:
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.dedup_window = dedup_window
        self.min_confidence = min_confidence
        self.recent: deque[Alert] = deque(maxlen=queue_size)
        self._open: dict[tuple[str, str], Alert] = {}  # (src_ip, label) -> alert being aggregated

    def record(self, *, ts: float, src_ip: str, dst_ip: str, dst_port: int, proto: int,
               label: str, confidence: float, details: dict | None = None) -> Alert | None:
        """Record an attack prediction. Returns the new/updated alert, or None if below threshold."""
        if label == "BENIGN" or confidence < self.min_confidence:
            return None
        sev = severity_for(label, confidence)
        with self._lock:
            key = (src_ip, label)
            cur = self._open.get(key)
            if cur is not None and ts - cur.last_ts <= self.dedup_window:
                cur.count += 1
                cur.last_ts = ts
                if confidence > cur.confidence:
                    cur.confidence, cur.severity = confidence, sev
                self._db.execute(
                    "UPDATE alerts SET count=?, last_ts=?, confidence=?, severity=? WHERE id=?",
                    (cur.count, cur.last_ts, cur.confidence, cur.severity, cur.id),
                )
                self._db.commit()
                return cur
            c = self._db.execute(
                "INSERT INTO alerts (ts,last_ts,src_ip,dst_ip,dst_port,proto,label,confidence,severity,count,details)"
                " VALUES (?,?,?,?,?,?,?,?,?,1,?)",
                (ts, ts, src_ip, dst_ip, dst_port, proto, label, confidence, sev, json.dumps(details or {})),
            )
            self._db.commit()
            alert = Alert(c.lastrowid, ts, ts, src_ip, dst_ip, dst_port, proto, label, confidence, sev, 1, details or {})
            self._prune_open(ts)
            self._open[key] = alert
            self.recent.append(alert)
            return alert

    def latest(self, limit: int = 100) -> list[dict]:
        """Most recently active alerts from the in-memory feed (newest first)."""
        with self._lock:
            items = [a.to_json() for a in self.recent]
        return sorted(items, key=lambda a: a["last_ts"], reverse=True)[:limit]

    def _prune_open(self, now: float) -> None:
        if len(self._open) > 10_000:
            self._open = {k: a for k, a in self._open.items() if now - a.last_ts <= self.dedup_window}

    def history(self, limit: int = 500, label: str | None = None) -> list[dict]:
        q = "SELECT id,ts,last_ts,src_ip,dst_ip,dst_port,proto,label,confidence,severity,count,details FROM alerts"
        args: tuple = ()
        if label:
            q += " WHERE label=?"
            args = (label,)
        q += " ORDER BY last_ts DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(q, args + (limit,)).fetchall()
        cols = ["id", "ts", "last_ts", "src_ip", "dst_ip", "dst_port", "proto", "label", "confidence", "severity", "count", "details"]
        out = [dict(zip(cols, r)) for r in rows]
        for r in out:
            r["details"] = json.loads(r["details"] or "{}")
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()


class TrafficStats:
    """Rolling counters for the dashboard; one bucket per wall-clock second."""

    def __init__(self, window_seconds: int = 300) -> None:
        self.started = time.time()
        self._lock = threading.Lock()
        self.packets = self.bytes = self.flows = self.threats = self.suspicious = 0
        self.by_label: Counter[str] = Counter()
        self._series: deque[list] = deque(maxlen=window_seconds)  # [sec, packets, bytes, threats]

    def _bucket(self, now: float) -> list:
        sec = int(now)
        if not self._series or self._series[-1][0] != sec:
            # fill gaps so the chart has a continuous x-axis
            if self._series:
                for s in range(self._series[-1][0] + 1, min(sec, self._series[-1][0] + self._series.maxlen)):
                    self._series.append([s, 0, 0, 0])
            self._series.append([sec, 0, 0, 0])
        return self._series[-1]

    def on_packet(self, wire_len: int) -> None:
        with self._lock:
            self.packets += 1
            self.bytes += wire_len
            b = self._bucket(time.time())
            b[1] += 1
            b[2] += wire_len

    def on_flow(self, label: str, confidence: float, alerted: bool) -> None:
        with self._lock:
            self.flows += 1
            self.by_label[label] += 1
            if label != "BENIGN":
                if alerted:
                    self.threats += 1
                    self._bucket(time.time())[3] += 1
                else:
                    self.suspicious += 1

    def summary(self) -> dict:
        with self._lock:
            return {
                "packets": self.packets, "bytes": self.bytes, "flows": self.flows,
                "threats": self.threats, "suspicious": self.suspicious,
                "uptime_seconds": int(time.time() - self.started),
                "by_label": dict(self.by_label),
            }

    def series(self, seconds: int = 120) -> list[dict]:
        with self._lock:
            self._bucket(time.time())
            data = list(self._series)[-seconds:]
        return [{"t": s, "packets": p, "bytes": b, "threats": th} for s, p, b, th in data]
