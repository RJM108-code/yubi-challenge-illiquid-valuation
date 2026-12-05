"""Lightweight zero-dependency interactive web UI & JSON API for live valuation & calibration."""

from __future__ import annotations

import json
import threading
from datetime import date, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from illiquid_valuation.benchmarks import run_benchmark_suite
from illiquid_valuation.engine import IlliquidValuationEngine
from illiquid_valuation.schemas import (
    BondStructure,
    DayCountConvention,
    IlliquidInstrument,
    LiquidityTier,
    RatingBucket,
    Seniority,
)
from illiquid_valuation.simulator import simulate_market_dataset


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>YubiVal — Illiquid Asset Valuation &amp; Uncertainty Calibration</title>
<style>
  :root {
    --bg: #0b1020; --card: #121a30; --border: #223055; --text: #e8edf8;
    --muted: #93a3c7; --accent: #4f8cff; --ok: #29cc8f; --warn: #ffb020;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0e1528; }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .sub { font-size: 12px; color: var(--muted); }
  main { max-width: 1260px; margin: 22px auto; padding: 0 20px; display: grid; grid-template-columns: 360px 1fr; gap: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .card h2 { margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  input, select { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #0b1122; color: var(--text); font-size: 13px; }
  button { width: 100%; margin-top: 12px; padding: 10px 14px; border: 0; border-radius: 8px; background: var(--accent); color: white; font-weight: 600; cursor: pointer; font-size: 13px; }
  button:hover { opacity: 0.92; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  .kpi { background: #0d1427; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .bar-wrap { height: 10px; background: #091020; border-radius: 6px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; border-radius: 6px; }
  .row-flex { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
  .pill { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; background: rgba(41,204,143,0.14); color: var(--ok); border: 1px solid rgba(41,204,143,0.35); }
  .warn-pill { background: rgba(255,176,32,0.14); color: var(--warn); border-color: rgba(255,176,32,0.35); }
  svg { width: 100%; height: 220px; background: #0a1020; border-radius: 8px; border: 1px solid var(--border); }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } .kpis { grid-template-columns: repeat(2,1fr); } .row-flex { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>YubiVal — Illiquid Fixed-Income Valuation &amp; Conformal Uncertainty Engine</h1>
    <div class="sub">Nelson-Siegel-Svensson Curve &bull; Hybrid Structural/ML OAS &bull; Empirical-Bayes Mondrian Conformal Calibration</div>
  </div>
  <span class="pill" id="statusPill">Engine Ready</span>
</header>
<main>
  <section class="card">
    <h2>Instrument Parameters</h2>
    <div class="grid2">
      <div><label>Market Regime</label><select id="regime"><option value="normal">Normal</option><option value="credit_crunch">Credit Crunch</option><option value="inverted_curve">Inverted Curve</option><option value="liquidity_freeze">Liquidity Freeze</option></select></div>
      <div><label>Rating</label><select id="rating"><option>AAA</option><option>AA</option><option selected>A</option><option>BBB</option><option>BB</option><option>B_OR_BELOW</option></select></div>
      <div><label>Structure</label><select id="structure"><option value="bullet">Bullet</option><option value="amortizing">Amortizing</option><option value="zero_coupon">Zero Coupon</option><option value="callable">Callable</option><option value="puttable">Puttable</option></select></div>
      <div><label>Liquidity Tier</label><select id="liquidity_tier"><option value="tier_1_liquid">Tier 1 Liquid</option><option value="tier_2_semi_liquid">Tier 2 Semi-Liquid</option><option value="tier_3_illiquid" selected>Tier 3 Illiquid</option><option value="tier_4_distressed_stale">Tier 4 Stale</option></select></div>
      <div><label>Sector</label><select id="sector"><option>Financials</option><option selected>NBFC</option><option>Infrastructure</option><option>Energy</option><option>Manufacturing</option><option>Technology</option><option>RealEstate</option></select></div>
      <div><label>Seniority</label><select id="seniority"><option value="secured">Secured</option><option value="senior_unsecured" selected>Senior Unsecured</option><option value="subordinated">Subordinated</option></select></div>
      <div><label>Tenor (Years)</label><input id="tenor" type="number" step="0.5" min="0.5" max="20" value="4.5" /></div>
      <div><label>Coupon (%)</label><input id="coupon" type="number" step="0.25" min="0" max="25" value="8.65" /></div>
      <div><label>Days Since Trade</label><input id="staleness" type="number" step="1" min="0" max="365" value="42" /></div>
      <div><label>Bid-Ask Proxy (bps)</label><input id="bidask" type="number" step="5" min="5" max="500" value="65" /></div>
      <div><label>Leverage (Debt/EBITDA)</label><input id="leverage" type="number" step="0.2" min="0.2" max="15" value="3.8" /></div>
      <div><label>Interest Coverage</label><input id="coverage" type="number" step="0.2" min="0.2" max="25" value="4.2" /></div>
    </div>
    <button onclick="priceInstrument()">Run Valuation &amp; Uncertainty Calibration</button>
    <div id="flagsBox" style="margin-top:10px;"></div>
  </section>

  <section>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Clean Price (Point)</div><div class="val" id="kClean">--</div></div>
      <div class="kpi"><div class="lbl">Spread / OAS (bps)</div><div class="val" id="kSpread">--</div></div>
      <div class="kpi"><div class="lbl">YTM / Eff. Duration</div><div class="val" id="kYtm">--</div></div>
      <div class="kpi"><div class="lbl">90% Price Interval</div><div class="val" id="kIv90">--</div></div>
    </div>

    <div class="card">
      <h2>Calibrated Confidence Intervals (Spread &amp; Clean Price)</h2>
      <table>
        <thead><tr><th>Confidence</th><th>Spread Low (bps)</th><th>Spread High (bps)</th><th>Clean Low</th><th>Clean High</th><th>Width (bps)</th></tr></thead>
        <tbody id="ivRows"></tbody>
      </table>
    </div>

    <div class="row-flex">
      <div class="card">
        <h2>Uncertainty Attribution</h2>
        <div id="uncBars"></div>
      </div>
      <div class="card">
        <h2>Out-of-Sample Calibration Curve</h2>
        <svg id="calSvg" viewBox="0 0 400 220"></svg>
      </div>
    </div>
  </section>
</main>
<script>
async function priceInstrument() {
  document.getElementById('statusPill').textContent = 'Computing...';
  const payload = {
    regime: document.getElementById('regime').value,
    rating: document.getElementById('rating').value,
    structure: document.getElementById('structure').value,
    liquidity_tier: document.getElementById('liquidity_tier').value,
    sector: document.getElementById('sector').value,
    seniority: document.getElementById('seniority').value,
    tenor_years: parseFloat(document.getElementById('tenor').value),
    coupon_pct: parseFloat(document.getElementById('coupon').value),
    days_since_last_trade: parseFloat(document.getElementById('staleness').value),
    bid_ask_proxy_bps: parseFloat(document.getElementById('bidask').value),
    leverage_ratio: parseFloat(document.getElementById('leverage').value),
    interest_coverage: parseFloat(document.getElementById('coverage').value)
  };
  const res = await fetch('/api/price', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  const data = await res.json();
  const val = data.valuation;

  document.getElementById('kClean').textContent = val.point_clean_price.toFixed(3);
  document.getElementById('kSpread').textContent = val.point_spread_bps.toFixed(1) + ' bps';
  document.getElementById('kYtm').textContent = (val.point_ytm * 100).toFixed(2) + '% / ' + val.risk.effective_duration.toFixed(2) + 'y';
  const iv90 = val.intervals['90%'];
  document.getElementById('kIv90').textContent = '[' + iv90.clean_price_low.toFixed(2) + ', ' + iv90.clean_price_high.toFixed(2) + ']';

  const tbody = document.getElementById('ivRows');
  tbody.innerHTML = '';
  Object.keys(val.intervals).sort((a,b)=>parseInt(a)-parseInt(b)).forEach(k => {
    const iv = val.intervals[k];
    tbody.innerHTML += `<tr><td>${k}</td><td>${iv.spread_low_bps.toFixed(1)}</td><td>${iv.spread_high_bps.toFixed(1)}</td><td>${iv.clean_price_low.toFixed(3)}</td><td>${iv.clean_price_high.toFixed(3)}</td><td>${(iv.spread_high_bps-iv.spread_low_bps).toFixed(1)}</td></tr>`;
  });

  const u = val.uncertainty;
  const maxU = Math.max(u.epistemic_std_bps, u.aleatoric_std_bps, u.staleness_std_bps, u.total_scale_bps, 1);
  const bars = [
    ['Epistemic (Model & OOD)', u.epistemic_std_bps, '#4f8cff'],
    ['Aleatoric (Microstructure)', u.aleatoric_std_bps, '#29cc8f'],
    ['Staleness Diffusion', u.staleness_std_bps, '#ffb020'],
    ['Total Calibrated Scale', u.total_scale_bps, '#a855f7']
  ];
  document.getElementById('uncBars').innerHTML = bars.map(([name, v, col]) =>
    `<div style="margin-bottom:10px;"><div style="display:flex;justify-content:space-between;font-size:12px;"><span>${name}</span><span>${v.toFixed(1)} bps</span></div><div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, (v/maxU)*100)}%;background:${col};"></div></div></div>`
  ).join('') + `<div class="sub">Mahalanobis OOD: ${u.mahalanobis_ood_distance.toFixed(2)} &bull; Effective Cal N: ${u.effective_calibration_n.toFixed(1)}</div>`;

  document.getElementById('flagsBox').innerHTML = (val.flags || []).map(f => `<span class="pill warn-pill" style="margin:2px;">${f}</span>`).join('');
  drawCalibrationCurve(data.calibration.levels);
  document.getElementById('statusPill').textContent = 'Calibrated (ECE ' + (data.calibration.expected_calibration_error * 100).toFixed(2) + '%)';
}

function drawCalibrationCurve(levels) {
  const svg = document.getElementById('calSvg');
  const pad = 32, w = 400 - 2*pad, h = 220 - 2*pad;
  const x = v => pad + v * w;
  const y = v => pad + (1 - v) * h;
  let pts = levels.map(l => `${x(l.nominal_coverage)},${y(l.empirical_coverage)}`).join(' ');
  let dots = levels.map(l => `<circle cx="${x(l.nominal_coverage)}" cy="${y(l.empirical_coverage)}" r="4" fill="#29cc8f" />`).join('');
  svg.innerHTML = `
    <line x1="${x(0.45)}" y1="${y(0.45)}" x2="${x(1.0)}" y2="${y(1.0)}" stroke="#4f8cff" stroke-dasharray="4 4" stroke-width="1.5"/>
    <polyline fill="none" stroke="#29cc8f" stroke-width="2.2" points="${pts}" />
    ${dots}
    <text x="${pad}" y="18" fill="#93a3c7" font-size="11">Empirical vs Nominal Coverage (Ideal = dashed)</text>
    <text x="${x(0.5)}" y="210" fill="#93a3c7" font-size="10">Nominal Coverage</text>
  `;
}
window.onload = priceInstrument;
</script>
</body>
</html>
"""


class _EngineCache:
    """Thread-safe lazy cache of regime-fitted engines and calibration reports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[str, tuple[IlliquidValuationEngine, Dict[str, Any]]] = {}

    def get(self, regime: str) -> tuple[IlliquidValuationEngine, Dict[str, Any]]:
        with self._lock:
            if regime not in self._cache:
                from illiquid_valuation.metrics import evaluate_calibration

                ds = simulate_market_dataset(regime=regime, n_train=240, n_test=160, seed=42)
                eng = IlliquidValuationEngine.fit_from_market(
                    market=ds.market,
                    instruments=ds.train_instruments,
                    prints=ds.train_prints,
                    seed=42,
                )
                outs = eng.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)
                cal = evaluate_calibration(
                    regime, ds.test_instruments, outs, ds.test_true_spreads_bps, ds.test_true_dirty_prices
                ).model_dump(mode="json")
                self._cache[regime] = (eng, cal)
            return self._cache[regime]


_ENGINE_CACHE = _EngineCache()


def serve_dashboard(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Start interactive HTTP dashboard and valuation REST API."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                raw = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "engine": "YubiVal-1.0.0"})
                return

            if self.path == "/api/benchmark":
                report = run_benchmark_suite(n_train=180, n_test=120, seed=42)
                self._send_json(HTTPStatus.OK, report)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path != "/api/price":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            regime = str(req.get("regime", "normal"))
            eng, cal = _ENGINE_CACHE.get(regime)
            val_date = eng.state.market.valuation_date

            structure = BondStructure(req.get("structure", "bullet"))
            tenor_days = max(int(round(float(req.get("tenor_years", 4.5)) * 365.25)), 90)
            coupon_rate = 0.0 if structure == BondStructure.ZERO_COUPON else float(req.get("coupon_pct", 8.5)) / 100.0
            freq = 0 if structure == BondStructure.ZERO_COUPON else 2
            mat_date = val_date + timedelta(days=tenor_days)

            inst = IlliquidInstrument(
                instrument_id="LIVE-CUSTOM-001",
                issuer_id="LIVE-ISSUER",
                issue_date=val_date - timedelta(days=180),
                maturity_date=mat_date,
                coupon_rate=coupon_rate,
                coupon_frequency=freq,
                face_value=100.0,
                day_count=DayCountConvention.ACT_365F,
                structure=structure,
                seniority=Seniority(req.get("seniority", "senior_unsecured")),
                rating=RatingBucket(req.get("rating", "A")),
                sector=str(req.get("sector", "NBFC")),
                liquidity_tier=LiquidityTier(req.get("liquidity_tier", "tier_3_illiquid")),
                amortization_periods=6 if structure == BondStructure.AMORTIZING else 0,
                call_date=(val_date + timedelta(days=tenor_days // 2)) if structure == BondStructure.CALLABLE else None,
                call_price=101.0 if structure == BondStructure.CALLABLE else None,
                put_date=(val_date + timedelta(days=tenor_days // 2)) if structure == BondStructure.PUTTABLE else None,
                put_price=99.5 if structure == BondStructure.PUTTABLE else None,
                leverage_ratio=float(req.get("leverage_ratio", 3.5)),
                interest_coverage=float(req.get("interest_coverage", 4.2)),
                days_since_last_trade=float(req.get("days_since_last_trade", 30.0)),
                bid_ask_proxy_bps=float(req.get("bid_ask_proxy_bps", 55.0)),
            )

            out = eng.value(inst, use_own_print=False)
            self._send_json(
                HTTPStatus.OK,
                {"valuation": out.model_dump(mode="json"), "calibration": cal},
            )

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"YubiVal dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
