"""Unified CLI for one-command execution, multi-regime benchmarking, and web dashboard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import pytest

from illiquid_valuation.benchmarks import run_benchmark_suite
from illiquid_valuation.server import serve_dashboard


def _print_report_table(report: dict) -> None:
    lat = report["latency_benchmarks"]
    print("\n=== YubiVal Latency & Throughput Benchmarks ===")
    print(
        f"Fit+Calibrate: {lat['fit_calibrate_ms']:.1f} ms | "
        f"Single p50: {lat['single_p50_ms']:.3f} ms | "
        f"p95: {lat['single_p95_ms']:.3f} ms | "
        f"p99: {lat['single_p99_ms']:.3f} ms | "
        f"Batch Throughput: {lat['batch_throughput_assets_per_sec']:.1f} assets/s"
    )

    print("\n=== Multi-Regime Out-of-Sample Valuation & Calibration ===")
    header = (
        f"{'Regime':<26} {'MAE(bps)':>9} {'PxMAE':>7} {'ECE':>7} "
        f"{'CRPS':>8} {'Cov@80%':>8} {'Cov@90%':>8} {'Cov@95%':>8} {'W90(bps)':>9}"
    )
    print(header)
    print("-" * len(header))
    for reg in report["regimes"]:
        lvl_map = {round(lv["nominal_coverage"], 2): lv for lv in reg["levels"]}
        c80 = lvl_map[0.80]["empirical_coverage"] * 100.0
        c90 = lvl_map[0.90]["empirical_coverage"] * 100.0
        c95 = lvl_map[0.95]["empirical_coverage"] * 100.0
        w90 = lvl_map[0.90]["mean_width_bps"]
        print(
            f"{reg['regime_name']:<26} "
            f"{reg['point_mae_bps']:>9.2f} "
            f"{reg['point_mae_price']:>7.3f} "
            f"{reg['expected_calibration_error']:>7.4f} "
            f"{reg['crps_bps']:>8.2f} "
            f"{c80:>7.1f}% "
            f"{c90:>7.1f}% "
            f"{c95:>7.1f}% "
            f"{w90:>9.1f}"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubival",
        description="YubiVal: Illiquid Asset Valuation & Uncertainty Calibration Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_all_p = sub.add_parser("run-all", help="Run full automated tests and multi-regime benchmarks.")
    run_all_p.add_argument("--out", type=Path, default=Path("artifacts/evaluation_report.json"))
    run_all_p.add_argument("--seed", type=int, default=42)

    bench_p = sub.add_parser("benchmark", help="Run multi-regime calibration and latency benchmarks.")
    bench_p.add_argument("--out", type=Path, default=Path("artifacts/evaluation_report.json"))
    bench_p.add_argument("--n-train", type=int, default=260)
    bench_p.add_argument("--n-test", type=int, default=180)
    bench_p.add_argument("--seed", type=int, default=42)

    serve_p = sub.add_parser("serve", help="Start interactive valuation & calibration web UI.")
    serve_p.add_argument("--host", type=str, default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)

    if args.command == "run-all":
        print("[1/2] Running automated unit, edge-case, and invariant verification tests...")
        test_dir = Path("tests") if Path("tests").exists() else Path(__file__).resolve().parents[2] / "tests"
        rc = pytest.main([str(test_dir), "-q"])
        if rc != 0:
            return int(rc)
        print("[2/2] Running multi-regime out-of-sample calibration & latency benchmarks...")
        report = run_benchmark_suite(output_path=args.out, seed=args.seed)
        _print_report_table(report)
        print(f"\nReport saved to {args.out}")
        return 0

    if args.command == "benchmark":
        report = run_benchmark_suite(
            output_path=args.out,
            n_train=args.n_train,
            n_test=args.n_test,
            seed=args.seed,
        )
        _print_report_table(report)
        print(json.dumps(report["latency_benchmarks"], indent=2))
        return 0

    if args.command == "serve":
        serve_dashboard(host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
