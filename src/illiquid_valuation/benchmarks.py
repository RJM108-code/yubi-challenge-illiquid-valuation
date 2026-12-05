"""End-to-end multi-regime calibration and latency/throughput benchmark harness."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from illiquid_valuation.engine import IlliquidValuationEngine
from illiquid_valuation.metrics import evaluate_calibration
from illiquid_valuation.simulator import simulate_market_dataset


def run_benchmark_suite(
    output_path: Path | None = None,
    n_train: int = 260,
    n_test: int = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute multi-regime out-of-sample valuation, calibration, adversarial resilience,
    and single/batch latency benchmarks.
    """
    regimes = [
        ("normal", 0.0),
        ("credit_crunch", 0.0),
        ("inverted_curve", 0.0),
        ("liquidity_freeze", 0.0),
        ("adversarial_poisoned_12pct", 0.12),
    ]

    regime_reports: List[Dict[str, Any]] = []
    latency_summary: Dict[str, float] = {}

    for idx, (reg_key, poison_rate) in enumerate(regimes):
        sim_name = "normal" if reg_key.startswith("adversarial") else reg_key
        ds = simulate_market_dataset(
            regime=sim_name,
            n_train=n_train,
            n_test=n_test,
            seed=seed + idx * 17,
            adversarial_poison_rate=poison_rate,
        )

        t0 = time.perf_counter()
        engine = IlliquidValuationEngine.fit_from_market(
            market=ds.market,
            instruments=ds.train_instruments,
            prints=ds.train_prints,
            seed=seed + idx,
        )
        fit_ms = (time.perf_counter() - t0) * 1000.0

        # Measure per-instrument single-call latency on first 60 test assets during normal regime
        if reg_key == "normal":
            single_lat_ms: List[float] = []
            for inst in ds.test_instruments[:60]:
                ts0 = time.perf_counter()
                engine.value(inst, use_own_print=False)
                single_lat_ms.append((time.perf_counter() - ts0) * 1000.0)

            tb0 = time.perf_counter()
            outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)
            batch_ms = (time.perf_counter() - tb0) * 1000.0
            latency_summary = {
                "fit_calibrate_ms": round(fit_ms, 2),
                "single_p50_ms": round(float(np.percentile(single_lat_ms, 50)), 3),
                "single_p95_ms": round(float(np.percentile(single_lat_ms, 95)), 3),
                "single_p99_ms": round(float(np.percentile(single_lat_ms, 99)), 3),
                "batch_total_ms": round(batch_ms, 2),
                "batch_throughput_assets_per_sec": round(len(ds.test_instruments) / max(batch_ms / 1000.0, 1e-6), 1),
            }
        else:
            outputs = engine.value_batch(ds.test_instruments, use_own_print=False, max_workers=4)

        report = evaluate_calibration(
            regime_name=reg_key,
            instruments=ds.test_instruments,
            outputs=outputs,
            true_spreads_bps=ds.test_true_spreads_bps,
            true_dirty_prices=ds.test_true_dirty_prices,
        )

        rep_dict = report.model_dump(mode="json")
        rep_dict["fit_time_ms"] = round(fit_ms, 2)
        rep_dict["sanitized_audit_flag_count"] = len(engine.state.audit_flags)
        regime_reports.append(rep_dict)

    payload: Dict[str, Any] = {
        "engine": "YubiVal Illiquid Asset Valuation & Uncertainty Calibration v1.0.0",
        "latency_benchmarks": latency_summary,
        "regimes": regime_reports,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
