# YubiVal — Illiquid Asset Valuation & Uncertainty Calibration Engine

**Problem Statement 2:** *Illiquid Asset Valuation & Uncertainty Calibration*  
An inference engine to price non-actively traded fixed-income instruments (bullet, zero-coupon, amortizing/PTC, callable, puttable) with mathematically calibrated, finite-sample confidence intervals across spread, yield, clean price, and dirty price.

---

## One-Command Execution Routine

### Option A: Docker (Zero Local Setup, Fully Reproducible)
```bash
docker build -t yubival-engine . && docker run --rm yubival-engine
```

### Option B: Make (Linux / macOS / Git Bash)
```bash
pip install -r requirements.txt && make run
```

### Option C: Direct Python CLI (Windows PowerShell / Cross-Platform)
```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"; python -m illiquid_valuation.cli run-all
```

Running `run-all` executes the complete automated test & invariant verification suite (`pytest`), followed by multi-regime out-of-sample calibration and latency benchmarks (`normal`, `credit_crunch`, `inverted_curve`, `liquidity_freeze`, and `adversarial_poisoned_12pct`), saving a full JSON report to `artifacts/evaluation_report.json`.

### Interactive Dashboard & Valuation API
```bash
PYTHONPATH=src python -m illiquid_valuation.cli serve --host 127.0.0.1 --port 8080
```
Open `http://127.0.0.1:8080` to interactively price custom illiquid instruments, inspect uncertainty attribution (epistemic vs. aleatoric vs. staleness diffusion), and view live calibration reliability curves.

---

## Architectural Execution Flow

1. **Dynamic Sovereign Curve Fitting (`yield_curve.py`)**: Fits a 6-parameter Nelson-Siegel-Svensson (NSS) continuous zero-rate curve from any incoming sovereign curve snapshot via regularized OLS + L-BFGS-B optimization.
2. **Adversarial Tape Sanitization (`observable_filter.py`)**: Converts heterogeneous market prints (clean price, yield, bid/ask mid, spread) to OAS over NSS; rejects crossed markets (`bid > ask`), future-dated leaks, and expired quotes; applies venue/size/staleness decay weights and cohort MAD outlier attenuation.
3. **Deterministic Cash-Flow & Option Lattice Core (`daycount.py`, `cashflows.py`)**: Supports `ACT/365F`, `ACT/360`, `30/360`, and `ACT/ACT_ISDA` schedules, accrued interest, warm-started Newton-Raphson + Brent YTM inversion, analytical/finite-difference sensitivities (Modified/Macaulay/Effective Duration, Convexity, DV01, CS01), and a Ho-Lee/Hull-White normal short-rate binomial lattice for callable/puttable OAS bounds.
4. **Hybrid Structural-ML & Heteroskedastic Scale Model (`spread_model.py`)**: Combines Ridge + exact-split Gradient Boosted point estimators, Quantile GBDT conditional scale ($\tau=0.16, 0.84$), a comparable-bond kernel, regularized Mahalanobis OOD detection, Brownian staleness diffusion, and Kalman shrinkage when a sanitized own print exists.
5. **Empirical-Bayes Mondrian Conformal Calibrator (`conformal.py`)**: Calibrates normalized nonconformity scores strictly on K-fold out-of-sample residuals with weighted conformal quantiles and liquidity-tier Empirical-Bayes shrinkage, mapping spread intervals monotonically into clean/dirty price and yield bounds.

---

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/illiquid_valuation/
│   ├── schemas.py             # Strict Pydantic v2 domain models
│   ├── daycount.py            # Day-count conventions & coupon schedules
│   ├── yield_curve.py         # Dynamic NSS sovereign curve fitter
│   ├── cashflows.py           # Cashflows, YTM solver, sensitivities, option lattice
│   ├── observable_filter.py   # Adversarial quote & MAD outlier filtering
│   ├── spread_model.py        # Hybrid ML + peer kernel + OOD + Kalman fusion
│   ├── conformal.py           # Weighted & Empirical-Bayes Mondrian conformal calibrator
│   ├── engine.py              # Thread-safe IlliquidValuationEngine
│   ├── simulator.py           # Multi-regime & adversarial market simulator
│   ├── metrics.py             # Coverage, ECE, Winkler interval score, CRPS
│   ├── benchmarks.py          # Multi-regime & latency benchmark suite
│   ├── server.py              # Zero-dependency interactive web dashboard & API
│   └── cli.py                 # Unified CLI entrypoint (`yubival`)
└── tests/
    ├── test_math_daycount_cashflows.py
    ├── test_yield_curve_and_options.py
    ├── test_conformal_calibration.py
    ├── test_invariants.py
    └── test_adversarial_and_stress.py
```
