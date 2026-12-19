#!/usr/bin/env python3
"""Exact Harville REML two-scale fit at floor 0.5 mas.

Command: .venv/bin/python experiments/estimator_repair/fit_reml.py
Outputs: data/two_scale_reml.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, t as student_t

sys.path.insert(0, "src")
from two_scale import evaluate_kappa


def obj_reml(logk):
    return evaluate_kappa(float(np.exp(logk)), floor=0.5)["neg2logL_reml"]


def _eval(k):
    return evaluate_kappa(float(k), floor=0.5)


def ul_from_fit(fit, dof):
    s2 = fit["rss_total"] / dof
    sb = np.sqrt(s2 / fit["d2"])
    tq = float(student_t.ppf(0.95, dof))
    ub = fit["b_hat"] + tq * sb
    return max(0.0, float(ub)), float(ub), float(sb), float(s2), tq


def main():
    t0 = time.time()
    chi2crit = float(chi2.ppf(0.95, 1))
    base = json.load(open("data/baseline_floor0.5.json"))
    ml = json.load(open("data/two_scale_ml.json"))
    UL_one = base["UL"]
    nu_one = int(base["nu"])
    nu_two = nu_one - 1
    # Reuse the already computed exact 25-point grid for an interior bracket check;
    # then independently refine with evaluate_kappa calls (all exact full-design fits).
    grid = json.load(open("data/two_scale_grid.json"))
    grid_k = np.array([r["kappa"] for r in grid])
    grid_reml = np.array([r["neg2logL_reml"] for r in grid])
    ig = int(np.argmin(grid_reml))
    assert 0 < ig < len(grid_k) - 1, (ig, grid_k[ig])
    print(f"grid REML min k={grid_k[ig]} val={grid_reml[ig]}", flush=True)
    lo, hi = np.log(0.5), np.log(2.0)
    res = minimize_scalar(obj_reml, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-5, "maxiter": 50})
    assert lo + 1e-4 < res.x < hi - 1e-4, res
    k_reml = float(np.exp(res.x))
    fit = evaluate_kappa(k_reml, floor=0.5)
    print(f"REML kappa={k_reml} b={fit['b_hat']} rss={fit['rss_total']} nll={fit['neg2logL_reml']}", flush=True)

    f_reml = fit["neg2logL_reml"]
    def prof(logk):
        return evaluate_kappa(float(np.exp(logk)), floor=0.5)["neg2logL_reml"] - f_reml - chi2crit

    logk0 = np.log(k_reml); step = 0.01
    left = logk0 - step
    while prof(left) < 0:
        left -= step
    right = logk0 + step
    while prof(right) < 0:
        right += step
    logk_lo = brentq(prof, left, logk0, xtol=1e-4, rtol=1e-6)
    logk_hi = brentq(prof, logk0, right, xtol=1e-4, rtol=1e-6)
    k_lo, k_hi = float(np.exp(logk_lo)), float(np.exp(logk_hi))
    print(f"REML profile CI kappa=[{k_lo},{k_hi}]", flush=True)

    prof_ks = sorted(set(np.concatenate([
        np.geomspace(k_lo, k_hi, 9), [k_lo, k_hi]
    ]).tolist()))
    with ProcessPoolExecutor(max_workers=min(10, os.cpu_count() or 1)) as ex:
        prof_rows = list(ex.map(_eval, prof_ks))
    prof_map = []
    for r in prof_rows:
        ul2, ub2, sb2, s22, tq2 = ul_from_fit(r, nu_two)
        prof_map.append({
            "kappa": r["kappa"], "b_hat": r["b_hat"], "s_b": sb2,
            "UL_two": ul2, "untruncated_ub": ub2,
            "delta_pct": 100.0 * (ul2 - UL_one) / UL_one,
            "neg2logL_reml": r["neg2logL_reml"],
        })
    deltas = [x["delta_pct"] for x in prof_map]
    UL_two, ub_two, sb_two, s2_two, tq_two = ul_from_fit(fit, nu_two)
    UL_nu1, ub_nu1, sb_nu1, s2_nu1, tq_nu1 = ul_from_fit(fit, nu_one)
    delta = 100.0 * (UL_two - UL_one) / UL_one
    delta_nu1 = 100.0 * (UL_nu1 - UL_one) / UL_one
    out = {
        "command": ".venv/bin/python experiments/estimator_repair/fit_reml.py",
        "protocol": "experiments/estimator_repair/protocol.md",
        "floor_mas": 0.5,
        "kappa_hat_REML": k_reml,
        "fit": {**fit,
                "s2_nu_two": s2_two, "s_b_nu_two": sb_two, "t95_nu_two": tq_two,
                "UL_two": UL_two, "untruncated_upper_bound": ub_two,
                "s2_nu_one": s2_nu1, "s_b_nu_one": sb_nu1, "t95_nu_one": tq_nu1,
                "UL_nu_one": UL_nu1, "untruncated_upper_bound_nu_one": ub_nu1},
        "baseline_one": {"b_hat": base["b_hat"], "s_b": base["s_b"],
                         "UL_one": UL_one, "nu_one": nu_one, "RSS": base["RSS"]},
        "delta_pct_primary": float(delta),
        "delta_pct_nu_one": float(delta_nu1),
        "profile_ci_95_kappa": [k_lo, k_hi],
        "profile_ci_95_delta_pct": [float(min(deltas)), float(max(deltas))],
        "profile_map": prof_map,
        "ml_comparator": {
            "kappa_hat_ML": ml["kappa_hat_ML"],
            "b_hat_ML": ml["ML"]["b_hat"], "s_b_ML_nu_two": ml["ML"]["s_b_nu_two"],
            "UL_two_ML": ml["ML"]["UL_two"],
            "delta_pct_ML": ml["delta_pct_primary"],
        },
        "grid_bracket_check": {"grid_best_kappa": float(grid_k[ig]),
                               "grid_best_reml": float(grid_reml[ig]),
                               "interior_grid_min": True},
        "nu_one": nu_one, "nu_two": nu_two,
        "wall_s": time.time() - t0,
    }
    json.dump(out, open("data/two_scale_reml.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in (
        "kappa_hat_REML", "delta_pct_primary", "delta_pct_nu_one",
        "profile_ci_95_kappa", "profile_ci_95_delta_pct", "wall_s")}, indent=1), flush=True)
    print("REML b", fit["b_hat"], "s_b", sb_two, "UL_two", UL_two, "UB", ub_two, flush=True)


if __name__ == "__main__":
    main()
