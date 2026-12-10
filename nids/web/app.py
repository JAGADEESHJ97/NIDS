"""Flask dashboard + JSON API."""
from __future__ import annotations

from collections.abc import Callable

from flask import Flask, jsonify, render_template, request

from nids import config
from nids.engine.alerts import AlertStore, TrafficStats


def create_app(alerts: AlertStore, stats: TrafficStats, info: Callable[[], dict] | None = None) -> Flask:
    """`info` returns extra status fields (model name, capture source, dropped packets)."""
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html", classes=[c for c in config.CLASSES if c != "BENIGN"])

    @app.get("/api/stats")
    def api_stats():
        return jsonify({**stats.summary(), **(info() if info else {})})

    @app.get("/api/traffic")
    def api_traffic():
        seconds = min(max(int(request.args.get("seconds", 120)), 10), 300)
        return jsonify(stats.series(seconds))

    @app.get("/api/alerts")
    def api_alerts():
        limit = min(max(int(request.args.get("limit", 50)), 1), 500)
        return jsonify(alerts.latest(limit))

    @app.get("/api/alerts/history")
    def api_history():
        limit = min(max(int(request.args.get("limit", 200)), 1), 5000)
        label = request.args.get("label") or None
        if label is not None and label not in config.CLASSES:
            return jsonify({"error": f"unknown label {label!r}"}), 400
        return jsonify(alerts.history(limit, label))

    @app.get("/api/attack_breakdown")
    def api_breakdown():
        by = stats.summary()["by_label"]
        return jsonify({c: by.get(c, 0) for c in config.CLASSES if c != "BENIGN"})

    return app
