**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Raj Maddheshiya  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10026  
**GitHub Repository Link:** https://github.com/RJM108-code/yubi-challenge-illiquid-valuation
**Target Commit Hash:** 77596196e544c04403c8a73e86adda8d63018d00  

---

### 1. Problem Definition
Non-actively traded fixed-income instruments (corporate NCDs, amortizing PTCs, callable/puttable debt) lack continuous exchange discovery. Quotes arrive infrequently with stale timestamps, wide bid-ask spreads, or adversarial errors. A production valuation engine must infer arbitrage-free point estimates (OAS, YTM, clean/dirty prices, sensitivities) while outputting mathematically calibrated confidence intervals whose empirical coverage matches nominal targets across heterogeneous credit and liquidity regimes.

### 2. Solution Approach with Usecase
**User Workflow:**
1. Portfolio or risk systems ingest a sovereign curve snapshot, instrument master terms, and raw trade/quote tape.
2. `observable_filter` sanitizes the tape (rejecting crossed/future quotes and attenuating poisoned prints).
3. `IlliquidValuationEngine.fit_from_market` dynamically calibrates the sovereign curve, cross-fits spread/scale models, and learns Mondrian conformal quantiles—requiring zero hardcoded lookup tables.
4. `value` / `value_batch` outputs point valuation, sensitivities, epistemic/aleatoric/staleness decomposition, and 50%–99% confidence intervals.

**Decision Trade-Off:** Calibrating uncertainty in **credit spread space (bps)** rather than raw price space ensures duration-stationarity across maturities and preserves exact price-yield convexity upon monotonic transformation.

### 3. User Interface Design
An offline-capable HTTP dashboard (`yubival serve`, stdlib `ThreadingHTTPServer`) lets desk analysts vary rating, structure, tenor, staleness, and macro regime (`normal`, `credit_crunch`, `inverted_curve`, `liquidity_freeze`) to inspect real-time point prices, confidence ladders, uncertainty attribution bars, and SVG calibration reliability diagrams.

### 4. System Architecture & Technical Approach
* **Benchmark Curve (`yield_curve.py`):** Fits a 6-parameter Nelson-Siegel-Svensson curve via grid search + L-BFGS-B with Ridge stabilization.
* **Cash-Flow & Option Core (`daycount.py`, `cashflows.py`):** Supports `ACT/365F`, `ACT/360`, `30/360`, `ACT/ACT_ISDA`; warm-started Newton-Raphson + Brent YTM solver; and an Arrow-Debreu calibrated Ho-Lee normal lattice for callable/puttable bonds.
* **Hybrid Spread & Scale (`spread_model.py`):** Blends Ridge, exact-split `GradientBoostingRegressor` (mean + $\tau \in \{0.16, 0.84\}$ quantiles), and a comparable-bond kernel. Epistemic risk uses ensemble disagreement plus regularized Mahalanobis OOD inflation; staleness grows via $\sqrt{\Delta t_{\text{stale}}}$ diffusion; sanitized own prints fuse via Kalman precision weighting.
* **Calibration (`conformal.py`):** Out-of-fold normalized residuals $R_i = |s_i - \hat{s}_i| / \hat{\sigma}_i$ feed weighted conformal quantiles with Empirical-Bayes Mondrian shrinkage by liquidity tier.

### 5. Invariants, Concurrency & Edge Conditions
* **Nested Interval Monotonicity:** Fixed group shrinkage weights ensure $[L_{99}, U_{99}] \supseteq \dots \supseteq [L_{50}, U_{50}]$ across spread, yield, clean, and dirty prices.
* **Arbitrage & Option Dominance:** Strictly positive prices, `Dirty = Clean + Accrued`, $V_{\text{callable}} \le V_{\text{bullet}} \le V_{\text{puttable}}$, and strict price-spread antitonicity.
* **Uncertainty Monotonicity:** Higher staleness or Mahalanobis OOD distance strictly widens uncertainty.
* **Concurrency & Edge Cases:** Immutable `EngineState` guarantees race-free `ThreadPoolExecutor` parity with sequential evaluation. Handles zero-coupon, missing leverage/coverage, unseen sectors, and 15% poisoned quotes.

### 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.13 (`numpy 2.3.5`, `scipy 1.16.3`, `scikit-learn 1.7.2`, 260 train / 180 out-of-sample test assets per regime, seed 42):
* **Latency & Throughput:** Fit+Calibrate `4640.4 ms` | Single `p50: 5.597 ms`, `p95: 57.750 ms`, `p99: 88.110 ms` | Batch throughput `67.2 assets/s`.
* **Normal:** MAE `39.08 bps` (`1.455` px), ECE `0.0609`, CRPS `15.23`, Cov@90% `97.8%`.
* **Credit Crunch:** MAE `68.15 bps`, ECE `0.0087`, CRPS `26.53`, Cov@90% `89.4%`, Cov@95% `95.6%`.
* **Inverted Curve:** MAE `36.78 bps`, ECE `0.0253`, CRPS `13.95`, Cov@90% `92.2%`.
* **Liquidity Freeze:** MAE `56.20 bps`, ECE `0.0209`, CRPS `21.93`, Cov@90% `95.0%`.
* **Adversarial (12% Poisoned Tape):** MAE `48.10 bps`, ECE `0.0242`, Cov@90% `86.7%`, Cov@95% `93.3%`.

### 7. Trade-Off Analysis & Scalability Limits
Exact-split GBDT + K-fold cross-fitting favors finite-sample calibration rigor over single-pass speed, while the $O(N_{\text{train}} \cdot N_{\text{test}})$ peer kernel and per-bond option lattice become bottlenecks at $10\times$ scale ($>5{,}000$ instruments). Remediation: replace exact peer matrix with HNSW/FAISS approximate nearest neighbors, vectorize cash-flow discounting across homogeneous maturity grids, and offload lattice pricing to Cython/Rust or batched NumPy tensor operations.

### 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity (Gemini 4 Hydrogen) for scaffolding, test generation, and refactoring.
* **Diagnosed Flaws & Fixes:** (1) Initial calibration computed conformal residuals on in-sample predictions, risking severe under-coverage; diagnosed and replaced with strict K-fold cross-fitted out-of-sample residuals (`engine.py`). (2) Initial profiling revealed `30.4 ms` p50 latency and `14.1s` fit time due to `HistGradientBoostingRegressor` OpenMP dispatch on small batches and 15 redundant `build_future_cashflows` + `brentq` calls per instrument; fixed by caching prepared cash-flow schedules once per bond, adding warm-started Newton-Raphson YTM inversion, and switching to exact-split `GradientBoostingRegressor` (`5.4x` p50 speedup to `5.597 ms`).
