#!/usr/bin/env python3
"""Consistency check: single-scale fit_baseline vs two_scale at kappa=1.

Usage:
  python3 src/fit_baseline.py 0.5
  python3 scripts/check_consistency.py
Writes data/baseline_consistency.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "src")
import fit_baseline as fb
import two_scale as ts


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def main():
    base = json.load(open("data/baseline_floor0.5.json"))
    ev = ts.evaluate_kappa(1.0, floor=0.5, return_grams=True)

    ranks = {
        "n_asteroids": int(base["n_asteroids"]),
        "n_transits": int(base["n_transits"]),
        "N": int(base["N"]),
        "rank_local": int(base["rank_local"]),
        "rank_global": int(base["rank_global"]),
        "nu": int(base["nu"]),
        "two_scale_rank_local": int(ev["rank_local"]),
        "two_scale_rank_global": int(ev["rank_global"]),
        "two_scale_nu_one": int(ev["nu_one"]),
        "exact_rank_match": (base["rank_local"] == ev["rank_local"]
                             and base["rank_global"] == ev["rank_global"]
                             and base["nu"] == ev["nu_one"]),
    }
    assert ranks["exact_rank_match"], ranks

    # Per-asteroid identity check on a deterministic sample of cached sources.
    meta = ts._load_meta()
    sample_files = [meta["files"][i] for i in range(0, len(meta["files"]), 300)]
    max_diff = {"W": 0.0, "e_raw_whitened": 0.0, "g_whitened": 0.0, "A8_whitened": 0.0, "Z": 0.0}
    for f in sample_files:
        z1 = fb.load_source(f)
        z2 = np.load(f)
        W1 = fb.whitener(z1, 0.5)[3]
        W2 = ts.base_whitener(z2, 0.5)[3]
        max_diff["W"] = max(max_diff["W"], float(np.max(np.abs(W1 - W2))))
        ew1 = np.einsum("nij,nj->ni", W1, z1["e_raw"]).reshape(-1)
        ew2 = np.einsum("nij,nj->ni", W2, z2["e_raw"]).reshape(-1)
        max_diff["e_raw_whitened"] = max(max_diff["e_raw_whitened"], float(np.max(np.abs(ew1 - ew2))))
        gw1 = np.einsum("nij,nj->ni", W1, z1["g"]).reshape(-1)
        gw2 = np.einsum("nij,nj->ni", W2, z2["g"]).reshape(-1)
        max_diff["g_whitened"] = max(max_diff["g_whitened"], float(np.max(np.abs(gw1 - gw2))))
        A1 = np.einsum("nij,njk->nik", W1, z1["A8"]).reshape(2 * len(z1["t"]), 8)
        A2 = np.einsum("nij,njk->nik", W2, z2["A8"]).reshape(2 * len(z2["t"]), 8)
        max_diff["A8_whitened"] = max(max_diff["A8_whitened"], float(np.max(np.abs(A1 - A2))))
        t = z2["t"]
        weeks_a = sorted({meta["week_remap"][int(np.floor((float(x) - meta["t_min"]) / 7.0))] for x in t})
        week_ids = [meta["week_remap"][int(np.floor((float(x) - meta["t_min"]) / 7.0))] for x in t]
        Z1, _ = fb.build_global_columns(z1, W1, week_ids, weeks_a, fb.t_center)
        Z2, _ = ts.build_global_columns(z2, W2, week_ids, weeks_a, meta["t_center"], meta["nweeks"])
        max_diff["Z"] = max(max_diff["Z"], float(np.max(np.abs(Z1 - Z2))))
    assert all(v == 0.0 for v in max_diff.values()), max_diff

    # Fit quantity comparison.  Global H is ill-conditioned (~1e9 scaled condition);
    # reductions from two mathematically identical solves can differ at ~1e-4 relative.
    pairs = {
        "b_hat": (base["b_hat"], ev["b_hat"]),
        "dy": (base["dy"], ev["dy"]),
        "Id": (base["Id"], ev["d2"]),
        "RSS_total": (base["RSS"], ev["rss_total"]),
    }
    diffs = {k: {"single": float(a), "two_scale_k1": float(b), "abs": abs(a - b),
                 "rel": rel(a, b)} for k, (a, b) in pairs.items()}
    tol_rank = 1e-3
    within = {k: bool(v["rel"] < tol_rank) for k, v in diffs.items()}
    assert all(within.values()), (diffs, "solve mismatch beyond ill-conditioning tolerance")

    # Verify the RSS_total identity directly from two-scale kappa=1 grams.
    rss_from_identity = ev["rss_nuis"] - ev["dy"] ** 2 / ev["d2"]
    identity_diff = abs(rss_from_identity - ev["rss_total"])
    assert identity_diff < 1e-8 * max(1.0, abs(ev["rss_total"]))
    correction = base["rss_nuis"] - base["RSS"]
    expected_correction = base["dy"] ** 2 / base["Id"]
    assert abs(correction - expected_correction) < 1e-8 * max(1.0, correction)

    # Show correction magnitude relative to old nuisance-only baseline variance.
    corr_frac_s2 = correction / base["rss_nuis"]
    tq = float(__import__("scipy.stats", fromlist=["t"]).t.ppf(0.95, base["nu"]))
    out = {
        "ranks": ranks,
        "per_asteroid_sample_n": len(sample_files),
        "per_asteroid_max_abs_diff": max_diff,
        "fit_comparison": diffs,
        "relative_tolerance": tol_rank,
        "within_tolerance": within,
        "condition_scaled_H": float(ev["H_ev_max"] / ev["H_ev_min"]),
        "rss_identity_two_scale_residual": float(identity_diff),
        "rss_correction": float(correction),
        "rss_correction_fraction_of_rss_nuis": float(corr_frac_s2),
        "baseline_corrected": {
            "b_hat": base["b_hat"], "s_b": base["s_b"], "s2": base["s2"],
            "RSS": base["RSS"], "rss_nuis": base["rss_nuis"], "UL": base["UL"],
            "nu": base["nu"], "t95": tq,
        },
    }
    json.dump(out, open("data/baseline_consistency.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
