# Two-Scale Principal-Axis Noise Weighting in Gaia DR4 Asteroid Astrometry

**Independent Technical Note & Open-Source Companion**  
*Leverage Bias, Error-Floor Stability, and Cluster-Robust Neutrality*  
**Author:** Mohammed Hossam Zahran (`mohamedhossammohamed`)

- **GitHub Page:** [mohamedhossammohamed.github.io/gaia-dr4-two-scale-reml](https://mohamedhossammohamed.github.io/gaia-dr4-two-scale-reml/)
- **Technical Note (PDF):** [`docs/two_scale_gaia_dr4_note.pdf`](docs/two_scale_gaia_dr4_note.pdf)
- **Drop-In Harville REML Module:** [`two_scale_reml.py`](two_scale_reml.py)

---

## Scope & Public-Proxy Notice

This note investigates a specific statistical question raised in Section S6.3 of Yu-Dai Tsai (2026), *Constraints on the Radial Distribution of Dark Matter from Gaia DR4 Asteroid Orbits*: what happens when the two principal axes of each Gaia transit's 2D uncertainty ellipse receive separate noise scales (`s_-`, `s_+`, ratio `kappa = s_+ / s_-`) rather than one shared isotropic scale? It is not a full research paper or a reproduction of Dr. Tsai's dark-matter limit.

Because Dr. Tsai's exact 2,192-target list, 300 CODES asteroid perturbers, and scratch orbit residuals are not yet public, this analysis uses a **public Gaia DR4 proxy** (`1,846` numbered asteroids, `84,398` accepted transits, `N = 168,796`, `nu_one = 153,180`, 10-planet JPL DE440s + 1PN GR linearizations, 8 local + 847 global nuisance parameters, omitting 5 shared gravity terms: Ceres/Pallas/Vesta, solar *J*<sub>2</sub>, and smoothed belt ring). Because Gaia's pre-projected orbit residuals differ from Tsai's scratch integration, the internal single-scale baseline gives `b_hat = -3.34 ± 2.15 rho*` (opposite sign to Tsai's `+4.83 ± 2.48 rho*`). Relative upper-limit ratios near the zero-truncation boundary (`UL_one = 0.199 rho*`, `UL_two = 0`, untruncated `-0.033 rho*`) are boundary artifacts and are not used as primary estimands. Instead, we focus on **design-level, scale-free properties**—estimator bias, Gaussian precision `s_b`, isotropic error-floor sensitivity, and cluster-robust variance—where remaining Fisher information (`0.0399%` vs. Tsai's `0.0411%`) and within-asteroid variance structure closely match the published geometry.

---

## Summary of Findings

### 1. Asymmetric Along-Scan Leverage Bias & Exact Harville REML
Because Gaia's along-scan (`-`) precision vastly exceeds its across-scan (`+`) precision, **98.87%** of local orbit-fitting degrees of freedom (`14,600.5` of `14,768`) are absorbed by the precise axis. Standard profile ML ignores this asymmetry and suffers a textbook Neyman–Scott upward bias of **`+10.3%`** (`sqrt(84398 / (84398 - 15616)) ≈ 1.108`), estimating `kappa_ML = 1.1026` under true `kappa = 1.0` (`0 / 2,048` 95% CI coverage) and `1.4785` under `kappa = 1.3399` (`0 / 2,048` coverage).

Exact Harville (1974) REML—including all three Schur-complement determinant blocks `log|X_k^T X_k| = sum_a log|A_{a,k}^T A_{a,k}| + log|H_{glob,k}| + log(d_k^2)` and rebuilding projections from scratch at every `kappa`—eliminates the bias (`mean = 1.0001` and `1.3400`, 95% profile-CI coverage **`94.97%`** and **`94.87%`** across `B = 2,048` full-design Monte Carlo trials). Adjusting raw post-fit axis mean squares (`0.786 / 1.404`) by local axis-specific leverage (`n / (n - h_loc)`) yields `0.951 / 1.407`, whose square-root ratio (`1.217`) matches REML (`kappa_REML = 1.2144`, 95% CI `[1.2059, 1.2233]`) and reconciles the DOF-adjusted diagnostic in Tsai S6.3 (`~1.0 / ~1.25`).

### 2. Gaussian Precision Gain, Coverage Calibration, & Error-Floor Stability
- At the nominal `0.5 mas` floor, REML down-weights the imprecise axis by `1 / kappa^2 = 0.678` (`-32.2%`), barely changing Fisher information `d^2` (`0.2604 -> 0.2593`, `-0.42%`) while lowering Gaussian `s_b` by **`-10.74%`** (`2.153 -> 1.922 rho*`) by preventing excess across-scan variance from inflating the along-scan scale. Applied to Tsai's published S6.3 ratio (`~1.0 / ~1.25`), the same mechanism predicts a modest **`-5%` to `-6%`** shift in Gaussian `s_b`.
- Under true `kappa = 1.3399` (`b_true = 5 rho*`), single-scale Student-*t* upper bounds over-cover at **`97.46%`**, whereas exact REML restores **`94.73%`** nominal 95% coverage.
- Across an isotropic error-floor sweep (`0.0, 0.5, 1.0, 2.0 mas`), `kappa_REML` rises monotonically (`0.814 -> 1.215 -> 1.702 -> 2.544`) as the isotropic floor swamps the precise axis while barely perturbing the imprecise axis. Single-scale `s_b` inflates by **`+231%`** (`1.543 -> 5.100 rho*`), whereas two-scale REML `s_b` grows by only **`+53%`** (`1.706 -> 2.608 rho*`).

### 3. Two-Way Cluster-Robust Neutrality (The Practical Takeaway)
Under Cameron–Gelbach–Miller (2011) two-way clustering by asteroid (`1,846`) and observing week (`279`), `s_b,CR` remains invariant at **`~2.10 rho*`** across all three models (`2.107` single-scale, `2.103` REML, `2.102` ML). Under REML, the asteroid-clustered variance inflation ratio relative to Gaussian expectation is **`1.224`** (`+10.6%` SE), closely matching Tsai Section S6.5's **`1.240`** (`+11.4%` SE). In the single-scale fit, excess across-scan variance had accidentally masked that within-asteroid correlation (`0.977`). Two-scale REML improves idealized Gaussian calibration and error-floor stability, but yields **zero net precision gain once correlated asteroid- and week-level systematics are accounted for**—a reassuring result for Tsai's single-scale baseline.

### Numerical Conditioning
The scaled 847 × 847 global normal-equation Gram matrix has `cond(H_scaled) ≈ 2.15e9` (driven by EMB initial-state and frame-spin degeneracies). Cross-checking via unsquared Tall-Skinny QR (`cond(R_scaled) ≈ 4.63e4`) confirms agreement to `1.4e-4`–`3.3e-4` relative error in `b_hat` and `7.6e-9`–`2.1e-8` relative error in `RSS` (`data/tsqr_verification.json`).

---

## Key Numbers at Nominal 0.5 mas Floor

| Model | `kappa_hat` [95% CI] | `s_- / s_+` | `d^2` | `b_hat` (`rho*`) | Gaussian `s_b` | Two-Way `s_b,CR` | Untrunc. UB (`rho*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-scale | `1.0000` (fixed) | `1.099 / 1.099` | `0.2604` | `-3.342` | `2.153` | `2.107` | `+0.199` |
| **Two-scale REML** | **`1.2144` `[1.2059, 1.2233]`** | **`0.979 / 1.188`** | **`0.2593`** | **`-3.194`** | **`1.922` (`-10.74%`)** | **`2.103` (`-0.21%`)** | **`-0.033`** |
| Two-scale ML (biased) | `1.3399` `[1.3310, 1.3492]` | `0.929 / 1.245` | `0.2589` | `-3.132` | `1.826` (`-15.15%`) | `2.102` (`-0.25%`) | `-0.128` |

---

## Drop-In Module: `two_scale_reml.py`

`two_scale_reml.py` is a standalone, zero-coupling NumPy implementation of exact Harville REML (with both scaled normal-equation and unsquared Tall-Skinny QR solvers) for any block-diagonal local + shared global astrometric linear system.

Run the built-in self-test (verifies `V^T e` principal-axis projection, exact dense QR closure across four `kappa` values to `<1e-12`, TSQR equivalence, and synthetic recovery):

```bash
python3 two_scale_reml.py --self-test
```

Regenerate all three figures directly from the committed `data/*.json` artifacts:

```bash
python3 scripts/make_figures.py
```

---

## Repository Structure & Regenerating Heavy Caches

```text
.
├── README.md
├── LICENSE                       # MIT License (2026, Mohammed Hossam Zahran)
├── requirements.txt
├── two_scale_reml.py             # Standalone drop-in Harville REML module + self-test
├── src/                          # Gaia DR4 fetch, transit aggregation, orbit columns, baseline & REML solvers
├── scripts/                      # MC coverage, sensitivity grid, consistency checks, and make_figures.py
├── data/                         # Compact JSON/CSV numerical artifacts (all reported numbers trace here)
└── docs/
    ├── index.html                # Editorial GitHub Page
    ├── figures/                  # SVG & 300-DPI PNG figures generated from data/*.json
    ├── note/technical_note.html  # Typeset source for the Technical Note PDF
    └── two_scale_gaia_dr4_note.pdf
```

To keep this repository lightweight, heavy regenerable binaries (`data/columns/*.npz`, `data/sample/*.parquet`, `data/ephemeris/de440s.bsp`, and `data/two_scale_coverage_draws.npz`) are excluded. To regenerate them from public sources:

1. Download JPL `de440s.bsp` into `data/ephemeris/de440s.bsp` (SHA-256 `c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2`).
2. Run `src/fetch_sample.py`, `src/fetch_residuals.py`, `src/build_transits.py`, and `src/build_columns.py` against the public ESA Gaia DR4 TAP archive.
3. Run `src/fit_baseline.py`, `scripts/fit_reml.py`, `scripts/mc_coverage.py`, and `scripts/run_sensitivity.py`.

---

## Author & AI-Assistance Note

Mirroring Section 12 of Tsai (2026), the study design, statistical verification criteria, and audit oversight were directed by Mohammed Hossam Zahran. Pipeline implementation, sensitivity runs, and numerical checks were assisted by AI coding agents and independently cross-checked via dense QR/SVD closure, Tall-Skinny QR conditioning checks, and `B = 2,048` full-design Monte Carlo simulations.

## License

MIT License. See [`LICENSE`](LICENSE).
