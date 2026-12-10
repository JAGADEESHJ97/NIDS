(() => {
  const POLL_MS = 2000;
  const COLORS = { DoS: "#f0883e", DDoS: "#f85149", PortScan: "#d29922", BruteForce: "#a371f7" };
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => Number(n).toLocaleString();
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const uptime = (s) => { const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`; };
  const hhmmss = (t) => new Date(t * 1000).toLocaleTimeString();
  const PROTO = { 6: "TCP", 17: "UDP" };

  Chart.defaults.color = "#8b949e";
  Chart.defaults.borderColor = "#2a313c";

  const traffic = new Chart($("traffic"), {
    type: "line",
    data: { labels: [], datasets: [
      { label: "packets/s", data: [], borderColor: "#58a6ff", backgroundColor: "rgba(88,166,255,.12)", fill: true, tension: .25, pointRadius: 0, yAxisID: "y" },
      { label: "threats/s", data: [], borderColor: "#f85149", backgroundColor: "#f85149", tension: .25, pointRadius: 0, yAxisID: "y1" },
    ] },
    options: { animation: false, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { beginAtZero: true, position: "left" },
                y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false } } } },
  });

  const classes = window.NIDS_CLASSES;
  const breakdown = new Chart($("breakdown"), {
    type: "doughnut",
    data: { labels: classes, datasets: [{ data: classes.map(() => 0), backgroundColor: classes.map((c) => COLORS[c] || "#6e7681"), borderWidth: 0 }] },
    options: { maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
  });

  let seen = new Set();

  async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + " " + r.status); return r.json(); }

  async function tick() {
    try {
      const [stats, series, alerts, br] = await Promise.all([
        getJSON("/api/stats"), getJSON("/api/traffic?seconds=120"), getJSON("/api/alerts?limit=100"), getJSON("/api/attack_breakdown"),
      ]);
      $("live-dot").classList.add("on");
      $("c-packets").textContent = fmt(stats.packets);
      $("c-flows").textContent = fmt(stats.flows);
      $("c-threats").textContent = fmt(stats.threats);
      $("c-susp").textContent = fmt(stats.suspicious);
      $("c-uptime").textContent = uptime(stats.uptime_seconds);
      $("meta").textContent = `source: ${stats.source ?? "?"} · model: ${stats.model ?? "?"} (${stats.dataset ?? "?"})` +
        (stats.dropped ? ` · dropped: ${fmt(stats.dropped)}` : "");

      traffic.data.labels = series.map((p) => hhmmss(p.t));
      traffic.data.datasets[0].data = series.map((p) => p.packets);
      traffic.data.datasets[1].data = series.map((p) => p.threats);
      traffic.update();

      breakdown.data.datasets[0].data = classes.map((c) => br[c] || 0);
      breakdown.update();

      renderAlerts(alerts);
    } catch (e) {
      $("live-dot").classList.remove("on");
      $("meta").textContent = "disconnected – retrying…";
    }
  }

  function renderAlerts(alerts) {
    $("alert-count").textContent = alerts.length ? `${alerts.length} recent` : "";
    if (!alerts.length) return;
    const fresh = new Set();
    $("alerts").innerHTML = alerts.map((a) => {
      const key = `${a.id}:${a.count}`;
      fresh.add(key);
      const cls = seen.size && !seen.has(key) ? "flash" : "";
      return `<tr class="${cls}">
        <td>${hhmmss(a.last_ts)}</td>
        <td><span class="sev ${esc(a.severity)}">${esc(a.severity)}</span></td>
        <td>${esc(a.label)}</td>
        <td>${esc(a.src_ip)}</td>
        <td>${esc(a.dst_ip)}:${esc(a.dst_port)} ${PROTO[a.proto] || ""}</td>
        <td>${(a.confidence * 100).toFixed(1)}%</td>
        <td>${fmt(a.count)}</td></tr>`;
    }).join("");
    seen = fresh;
  }

  tick();
  setInterval(tick, POLL_MS);
})();
