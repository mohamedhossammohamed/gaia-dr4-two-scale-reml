#!/usr/bin/env python3
"""Sensitivity grid: error floors, ML/REML, two-way cluster-robust, top-10 removal, Student-t.

Stages (can be run separately):
  python3 scripts/run_sensitivity.py --stages floors
  python3 scripts/run_sensitivity.py --stages cluster
  python3 scripts/run_sensitivity.py --stages top10
  python3 scripts/run_sensitivity.py --stages t

Outputs:
  data/sensitivity_floors.json
  data/sensitivity_cluster.json
  data/sensitivity_top10.json
  data/sensitivity_t.json
"""
from __future__ import annotations

import os
# Keep one BLAS thread per worker: parallel workers are across kappa points.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2, t as student_t

sys.path.insert(0, "src")
import two_scale as ts

CHI2_95 = float(chi2.ppf(0.95, 1))
GRID = sorted(set(np.round(np.concatenate([
    np.geomspace(0.35, 3.0, 33), [1.0]
]), 8).tolist()))
T_DF = 5
T_GRID = sorted(set(np.round(np.concatenate([
    np.geomspace(0.50, 2.0, 31), [1.0]
]), 8).tolist()))


def _clean(fit):
    return {k: v for k, v in fit.items() if not k.startswith("_")}


def _eval_one(task):
    kappa, floor, exclude = task
    excl = tuple(exclude) if exclude else None
    t0 = time.time()
    r = ts.evaluate_kappa(float(kappa), floor=float(floor), exclude_sources=excl)
    out = _clean(r)
    out["wall_s"] = time.time() - t0
    return out


def evaluate_many(tasks, workers=10):
    n = max(1, min(int(workers), len(tasks), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(_eval_one, tasks))


def single_scale_from_row(row, floor):
    nu = int(row["nu_one"])
    sb = math.sqrt((row["rss_total"] / nu) / row["d2"])
    tq = float(student_t.ppf(0.95, nu))
    ub = row["b_hat"] + tq * sb
    ul = max(0.0, ub)
    return {
        "floor_mas": float(floor),
        "kappa": 1.0,
        "N": int(row["N"]), "n_transits": int(row["n_transits"]),
        "n_asteroids": None,
        "rank_local": int(row["rank_local"]), "rank_global": int(row["rank_global"]),
        "nu_one": nu, "nu_two": nu - 1,
        "RSS": float(row["rss_total"]), "s2": float(row["rss_total"] / nu),
        "d2": float(row["d2"]), "b_hat": float(row["b_hat"]),
        "s_b": float(sb), "t95": tq,
        "UL_one": float(ul), "untruncated_ub": float(ub),
    }


def two_scale_from_fit(fit, kappa, nu_one):
    nu_two = nu_one - 1
    s2 = fit["rss_total"] / nu_two
    sb = math.sqrt(s2 / fit["d2"])
    tq = float(student_t.ppf(0.95, nu_two))
    ub = fit["b_hat"] + tq * sb
    ul = max(0.0, ub)
    return {
        "kappa_hat": float(kappa), "nu_one": int(nu_one), "nu_two": int(nu_two),
        "RSS": float(fit["rss_total"]), "s2_nu_two": float(s2),
        "d2": float(fit["d2"]), "b_hat": float(fit["b_hat"]),
        "s_b": float(sb), "t95_nu_two": tq,
        "UL_two": float(ul), "untruncated_ub": float(ub),
    }


def classify_delta(delta, dlo, dhi):
    if delta is None or dlo is None or dhi is None:
        return "undefined"
    if not (np.isfinite(delta) and np.isfinite(dlo) and np.isfinite(dhi)):
        return "undefined"
    if abs(delta) <= 5.0 and dlo >= -5.0 and dhi <= 5.0:
        return "below_threshold"
    if abs(delta) > 5.0 and (dlo > 5.0 or dhi < -5.0):
        return "above_threshold"
    return "inconclusive"


def _fit_estimator_task(task):
    """Grid-bracketed exact bounded optimum + profile CI + mapped delta path."""
    floor, est, lo_k, hi_k, exclude, ul_one, obs_name = task
    excl = tuple(exclude) if exclude else None
    key = "neg2logL_ml" if est == "ML" else "neg2logL_reml"
    t0 = time.time()
    n_evals = 0

    def obj(logk):
        nonlocal n_evals
        n_evals += 1
        return ts.evaluate_kappa(float(np.exp(logk)), floor=float(floor),
                                 exclude_sources=excl)[key]

    res = minimize_scalar(obj, bounds=(math.log(lo_k), math.log(hi_k)),
                          method="bounded",
                          options={"xatol": 1e-4, "maxiter": 40})
    assert res.success, res
    logk0 = float(res.x)
    assert math.log(lo_k) + 1e-5 < logk0 < math.log(hi_k) - 1e-5, (logk0, lo_k, hi_k)
    khat = float(math.exp(logk0))
    fit = ts.evaluate_kappa(khat, floor=float(floor), exclude_sources=excl)
    n_evals += 1
    fmin = float(fit[key])
    row = two_scale_from_fit(fit, khat, int(fit["nu_one"]))
    row.update({
        "estimator": est, "floor_mas": float(floor),
        "neg2logL_min": fmin, "grid_bracket_kappa": [float(lo_k), float(hi_k)],
        "fit_summary": {k: fit[k] for k in (
            "kappa", "N", "n_transits", "rank_local", "rank_global",
            "nu_one", "nu_two", "h_gg", "d2", "dy", "b_hat", "ylocal2",
            "rss_total", "rss_nuis", "logdet_X", "neg2logL_ml",
            "neg2logL_reml", "H_ev_min", "H_ev_max")},
    })

    # Profile-likelihood 95% CI for kappa: nll(k)-nll(khat) <= chi2_95.
    def prof(logk):
        nonlocal n_evals
        n_evals += 1
        r = ts.evaluate_kappa(float(np.exp(logk)), floor=float(floor),
                              exclude_sources=excl)
        return r[key] - fmin - CHI2_95

    step = 0.008
    left = logk0 - step
    v = prof(left)
    k = 0
    while v < 0 and k < 25:
        step *= 1.5
        left = logk0 - step
        v = prof(left)
        k += 1
    assert v > 0, f"left profile bracket failed {est} floor={floor}"
    step = 0.008
    right = logk0 + step
    v = prof(right)
    k = 0
    while v < 0 and k < 25:
        step *= 1.5
        right = logk0 + step
        v = prof(right)
        k += 1
    assert v > 0, f"right profile bracket failed {est} floor={floor}"
    logk_lo = brentq(prof, left, logk0, xtol=2e-4, rtol=1e-5)
    logk_hi = brentq(prof, logk0, right, xtol=2e-4, rtol=1e-5)
    k_lo = float(math.exp(logk_lo)); k_hi = float(math.exp(logk_hi))
    assert 0 < k_lo < khat < k_hi, (k_lo, khat, k_hi)

    prof_ks = sorted(set(
        np.round(np.concatenate([np.geomspace(k_lo, k_hi, 7), [k_lo, k_hi]]), 10).tolist()
    ))
    prof_map = []
    for kk in prof_ks:
        n_evals += 1
        r = ts.evaluate_kappa(float(kk), floor=float(floor), exclude_sources=excl)
        rmap = two_scale_from_fit(r, float(kk), int(r["nu_one"]))
        d_pct = (100.0 * (rmap["UL_two"] - ul_one) / ul_one) if ul_one > 0 else None
        prof_map.append({
            "kappa": float(kk), "b_hat": rmap["b_hat"], "s_b": rmap["s_b"],
            "d2": rmap["d2"], "RSS": rmap["RSS"],
            "UL_two": rmap["UL_two"], "untruncated_ub": rmap["untruncated_ub"],
            "delta_pct": d_pct,
            "neg2logL": float(r[key]),
        })
    if ul_one > 0:
        deltas = [p["delta_pct"] for p in prof_map]
        delta = 100.0 * (row["UL_two"] - ul_one) / ul_one
        dlo, dhi = float(min(deltas)), float(max(deltas))
    else:
        delta = None; dlo = None; dhi = None
    row.update({
        "baseline_one_UL": float(ul_one),
        "profile_ci_95_kappa": [k_lo, k_hi],
        "profile_ci_95_delta_pct": [dlo, dhi],
        "profile_map": prof_map,
        "delta_pct": delta,
        "n_evals": int(n_evals),
        "wall_s": float(time.time() - t0),
        "obs_baseline_name": obs_name,
    })
    return row


def stage_floors(workers=10):
    t_start = time.time()
    floor_list = [0.0, 0.5, 1.0, 2.0]
    base = json.load(open("data/baseline_floor0.5.json"))
    locked_ul = float(base["UL"])
    tasks = [(k, f, None) for f in floor_list for k in GRID]
    print(f"[floors] evaluating {len(tasks)} grid points...", flush=True)
    grid_rows = evaluate_many(tasks, workers=workers)
    print(f"[floors] grid done {time.time()-t_start:.1f}s", flush=True)

    floors = {}
    fit_tasks = []
    for f in floor_list:
        rows = [r for r in grid_rows if abs(r["floor_mas"] - f) < 1e-12]
        rows.sort(key=lambda r: r["kappa"])
        i1s = [i for i, r in enumerate(rows) if abs(r["kappa"] - 1.0) < 1e-12]
        assert len(i1s) == 1
        row1 = rows[i1s[0]]
        ss = single_scale_from_row(row1, f)
        ss["n_asteroids"] = 1846
        fresh_ul = ss["UL_one"]
        # Nominal floor 0.5 baseline; same-formula single-scale at other floors.
        ul_one = locked_ul if abs(f - 0.5) < 1e-12 else fresh_ul
        ss["delta_denominator"] = float(ul_one)
        floors[str(f)] = {"floor_mas": float(f), "grid_rows": rows,
                          "single_scale": ss, "two_scale": {}}
        for est in ("ML", "REML"):
            key = "neg2logL_ml" if est == "ML" else "neg2logL_reml"
            vals = np.array([r[key] for r in rows])
            i = int(np.argmin(vals))
            assert 0 < i < len(rows) - 1, (
                f"{est} min at grid boundary floor={f} i={i} k={rows[i]['kappa']}")
            fit_tasks.append((f, est, rows[i - 1]["kappa"], rows[i + 1]["kappa"],
                              None, float(ul_one),
                              "nominal floor-0.5 baseline" if abs(f - 0.5) < 1e-12
                              else "same-floor single-scale"))

    print(f"[floors] refining {len(fit_tasks)} fits + profile CIs...", flush=True)
    nw = max(1, min(8, len(fit_tasks), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        fit_results = list(ex.map(_fit_estimator_task, fit_tasks))
    for r in fit_results:
        floors[str(r["floor_mas"])]["two_scale"][r["estimator"]] = r

    out = {
        "floor_list": floor_list,
        "grid_k": GRID,
        "floors": floors,
        "wall_s": float(time.time() - t_start),
    }
    json.dump(out, open("data/sensitivity_floors.json", "w"), indent=1)
    for f in floor_list:
        ss = floors[str(f)]["single_scale"]
        print(f"[floors] floor={f} single UL={ss['UL_one']:.6f} b={ss['b_hat']:.5f}", flush=True)
        for est in ("ML", "REML"):
            r = floors[str(f)]["two_scale"][est]
            ds = ("undefined" if r["delta_pct"] is None else
                  f"{r['delta_pct']:.3f}% [{r['profile_ci_95_delta_pct'][0]:.2f},{r['profile_ci_95_delta_pct'][1]:.2f}]")
            print(f"  {est}: kappa={r['kappa_hat']:.6f} CI={r['profile_ci_95_kappa']} "
                  f"b={r['b_hat']:.5f} s_b={r['s_b']:.5f} UL={r['UL_two']:.6f} "
                  f"delta={ds} ({r['wall_s']:.1f}s)", flush=True)
    print(f"[floors] wrote data/sensitivity_floors.json wall={time.time()-t_start:.1f}s", flush=True)
    return out


def _t5_profile(resid, ntrans, kappa):
    """Student-t(df=5) scale pseudo-likelihood on one kappa's exact residuals.

    resid: (ntrans, 2) residuals in the model's weighted coordinates y_k.
    Common t scale s (s_- = s, s_+ = kappa*s) profiled by 1D score root;
    Jacobian -ntrans*log(kappa) restores base-whitened coordinate density.
    """
    r2 = (resid ** 2).ravel()
    N = r2.size
    s_gauss = math.sqrt(float(np.mean(r2)))
    nu = float(T_DF)

    def score(logs):
        u = r2 / (math.exp(logs) ** 2)
        return -N + (nu + 1.0) * float(np.sum(u / (nu + u)))

    logs = brentq(score, math.log(max(s_gauss, 1e-300)) - 12.0,
                  math.log(max(s_gauss, 1e-300)) + 12.0, xtol=1e-12, rtol=1e-12)
    s = float(math.exp(logs))
    u = r2 / (s * s)
    const = (gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)
             - 0.5 * math.log(nu * math.pi))
    ll_yk = float(N * const - N * logs - 0.5 * (nu + 1.0) * np.sum(np.log1p(u / nu)))
    ll_base = ll_yk - float(ntrans) * math.log(float(kappa))
    var_factor = nu / (nu - 2.0)
    return {
        "t5_s": s, "t5_s_plus": float(kappa * s),
        "t5_loglik_yk": ll_yk, "t5_loglik": float(ll_base),
        "t5_var_factor": float(var_factor),
        "t5_mean_square": float(s * s * var_factor),
        "t5_rss_mean_square": float(np.mean(r2)),
    }


def _full_residual_task(task):
    """Exact full residuals at a kappa: cluster-robust score sums and optional t stats."""
    kappa, floor, exclude, need_t = task
    excl = tuple(exclude) if exclude else None
    t0 = time.time()
    fit = ts.evaluate_kappa(float(kappa), floor=float(floor), exclude_sources=excl,
                            return_grams=True)
    meta = ts._load_meta()
    files = meta["files"]
    if excl is not None:
        ex = set(int(x) for x in excl)
        files = [f for f, sid in zip(files, meta["source_ids"]) if sid not in ex]
    t_min = meta["t_min"]; t_center = meta["t_center"]
    week_remap = meta["week_remap"]; nweeks = meta["nweeks"]
    pinv = fit["_pinv"]; h_ng = fit["_h_ng"]; rhs_n = fit["_rhs_n"]
    beta_g = pinv @ h_ng
    beta_nuis = pinv @ rhs_n
    b_hat = float(fit["b_hat"])

    week_sums = np.zeros(nweeks)
    ast_sq = 0.0
    inter_sq = 0.0
    sum_u = 0.0
    d2_check = 0.0
    used_weeks = set()
    resid_chunks = []
    ntrans_total = 0

    for f in files:
        z = np.load(f)
        _, _, _, W0 = ts.base_whitener(z, floor)
        W = ts.tau_whitener(W0, kappa)
        ntr = len(z["t"]); ntrans_total += ntr
        weeks_a = sorted({week_remap[int(np.floor((float(t) - t_min) / 7.0))]
                          for t in z["t"]})
        week_ids = [week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]]
        ew = np.einsum("nij,nj->ni", W, z["e_raw"]).reshape(-1)
        gw = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
        A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
        Z, gi = ts.build_global_columns(z, W, week_ids, weeks_a, t_center, nweeks)
        (er, gr, Zr), r, _ = ts.local_residualize(A, ew, gw, Z, return_logdet=True)
        dvec = gr - Zr @ beta_g[gi]
        yvec = er - Zr @ beta_nuis[gi]
        evec = yvec - b_hat * dvec
        dt = dvec.reshape(ntr, 2)
        et = evec.reshape(ntr, 2)
        u = np.einsum("tj,tj->t", dt, et)
        ua = float(np.sum(u))
        ast_sq += ua * ua
        sum_u += ua
        d2_check += float(np.sum(dt * dt))
        amb = {}
        for w, ut in zip(week_ids, u.tolist()):
            week_sums[w] += ut
            used_weeks.add(int(w))
            amb[w] = amb.get(w, 0.0) + ut
        inter_sq += float(sum(v * v for v in amb.values()))
        if need_t:
            resid_chunks.append(et)

    ast_sq = float(ast_sq)
    week_sq = float(np.sum(week_sums ** 2))
    meat_raw = ast_sq + week_sq - inter_sq
    d2_fit = float(fit["d2"])
    d2 = float(d2_check)
    d2_rel = abs(d2 - d2_fit) / d2_fit
    # Reduced normal equations are ill-conditioned (cond~2e9); reconstructed
    # per-transit residual Gram agrees with reduced d2 to ~1e-5 relative.
    assert d2_rel < 5e-4, (d2_rel, d2, d2_fit)
    assert meat_raw > 0, meat_raw
    G_a = len(files)
    G_w = len(used_weeks)
    G_min = min(G_a, G_w)
    sb_raw = math.sqrt(meat_raw) / d2
    corr_min = G_min / (G_min - 1.0)
    corr_a = G_a / (G_a - 1.0)
    nu_one = int(fit["nu_one"]); nu_two = nu_one - 1
    tq_nu = float(student_t.ppf(0.95, nu_two))
    tq_g = float(student_t.ppf(0.95, G_min - 1))
    out = {
        "kappa": float(kappa), "floor_mas": float(floor),
        "b_hat": b_hat, "d2": d2, "d2_fit": d2_fit,
        "d2_check": d2_check, "d2_rel_diff": d2_rel,
        "RSS": float(fit["rss_total"]), "nu_one": nu_one, "nu_two": nu_two,
        "n_asteroids": G_a, "n_weeks": G_w, "n_transits": ntrans_total,
        "sum_u": sum_u, "sum_u_over_sqrt_meat": sum_u / math.sqrt(meat_raw),
        "sum_asteroid_sq": ast_sq, "sum_week_sq": week_sq,
        "sum_intersection_sq": inter_sq, "meat_raw": meat_raw,
        "G_a": G_a, "G_w": G_w, "G_min": G_min,
        "corr_Gmin": corr_min, "corr_Ga": corr_a,
        "s_b_CR_raw": sb_raw,
        "s_b_CR_corr_Gmin": math.sqrt(meat_raw * corr_min) / d2,
        "s_b_CR_corr_Ga": math.sqrt(meat_raw * corr_a) / d2,
        "t95_nu_two": tq_nu, "t95_Gmin_1": tq_g,
        "s_b_gaussian": math.sqrt((fit["rss_total"] / nu_two) / d2),
        "neg2logL_ml": float(fit["neg2logL_ml"]),
        "neg2logL_reml": float(fit["neg2logL_reml"]),
        "logdet_X": float(fit["logdet_X"]),
        "rank_local": int(fit["rank_local"]), "rank_global": int(fit["rank_global"]),
        "wall_s": float(time.time() - t0),
    }
    if need_t:
        assert len(resid_chunks) == len(files)
        resid = np.vstack(resid_chunks)
        assert resid.shape == (ntrans_total, 2)
        tstats = _t5_profile(resid, ntrans_total, float(kappa))
        out.update(tstats)
        out["t5_resid_absmax"] = float(np.max(np.abs(resid)))
    return out


def stage_cluster(workers=10):
    t_start = time.time()
    base = json.load(open("data/baseline_floor0.5.json"))
    ml = json.load(open("data/two_scale_ml.json"))
    reml = json.load(open("data/two_scale_reml.json"))
    ul_one = float(base["UL"])
    specs = {
        "single_scale": 1.0,
        "two_scale_ML": float(ml["kappa_hat_ML"]),
        "two_scale_REML": float(reml["kappa_hat_REML"]),
    }
    tasks = [(k, 0.5, None, False) for k in specs.values()]
    print("[cluster] exact residual passes for single + ML + REML...", flush=True)
    nw = max(1, min(len(tasks), workers, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        results = list(ex.map(_full_residual_task, tasks))
    out = {}
    rows_by_model = {}
    for name, r in zip(specs.keys(), results):
        tq_g = r["t95_Gmin_1"]; tq_nu = r["t95_nu_two"]
        rows = {}
        for key, sb_key in (("raw", "s_b_CR_raw"),
                            ("corrected_Gmin", "s_b_CR_corr_Gmin"),
                            ("corrected_Ga", "s_b_CR_corr_Ga")):
            sb = r[sb_key]
            ul_tg = max(0.0, r["b_hat"] + tq_g * sb)
            ul_tnu = max(0.0, r["b_hat"] + tq_nu * sb)
            rows[key] = {
                "s_b": sb,
                "UL_CR_tGmin": ul_tg,
                "UL_CR_tnu": ul_tnu,
            }
        rows_by_model[name] = rows
    # Reference single-scale cluster-robust UL_CR for delta_CR.
    for name, r in zip(specs.keys(), results):
        variants = rows_by_model[name]
        for key in variants:
            if name == "single_scale":
                variants[key]["delta_CR_tGmin_pct"] = None
                variants[key]["delta_CR_tnu_pct"] = None
            else:
                ref_g = rows_by_model["single_scale"][key]["UL_CR_tGmin"]
                ref_nu = rows_by_model["single_scale"][key]["UL_CR_tnu"]
                # two-scale UL_CR is zero -> -100% relative to positive single-scale CR UL
                variants[key]["delta_CR_tGmin_pct"] = (
                    100.0 * (variants[key]["UL_CR_tGmin"] - ref_g) / ref_g if ref_g > 0 else None)
                variants[key]["delta_CR_tnu_pct"] = (
                    100.0 * (variants[key]["UL_CR_tnu"] - ref_nu) / ref_nu if ref_nu > 0 else None)
        one_ref = rows_by_model["single_scale"]["corrected_Gmin"]["UL_CR_tGmin"]
        out[name] = {**r, "kappa_used": specs[name],
                     "single_CR_UL_ref_corrected_Gmin": one_ref,
                     "UL_CR_variants": variants}
    res = {
        "definition": "u_t = d_t^T e_t from exact full residualization under each model's weights; meat = sum_a(sum_t u_t)^2 + sum_w(sum_t u_t)^2 - sum_{a,w}(sum u_t)^2; s_b_CR=sqrt(meat)/d2 with d2 from per-transit residualized g Gram; delta_CR compares two-scale UL_CR to single-scale UL_CR under the same meat/correction/t-quantile. Correction G/(G-1) reported raw and with G_min=min(G_a,G_w)=n_weeks and G_a; primary CR interval uses t_{0.95,G_min-1}.",
        "models": out,
        "wall_s": float(time.time() - t_start),
    }
    json.dump(res, open("data/sensitivity_cluster.json", "w"), indent=1)
    for name, r in out.items():
        dc = r["UL_CR_variants"]["corrected_Gmin"]["delta_CR_tGmin_pct"]
        dcs = "reference" if dc is None else f"{dc:.2f}%"
        print(f"[cluster] {name}: b={r['b_hat']:.5f} s_b_gauss={r['s_b_gaussian']:.5f} "
              f"s_b_CR_raw={r['s_b_CR_raw']:.5f} s_b_CR_corr={r['s_b_CR_corr_Gmin']:.5f} "
              f"UL_CR={r['UL_CR_variants']['corrected_Gmin']['UL_CR_tGmin']:.5f} "
              f"delta_CR={dcs}", flush=True)
    print(f"[cluster] wrote data/sensitivity_cluster.json wall={time.time()-t_start:.1f}s", flush=True)
    return res


def stage_top10(workers=10):
    t_start = time.time()
    base = json.load(open("data/baseline_floor0.5.json"))
    top = base["top_z"][:10]
    exclude = [int(t["source_id"]) for t in top]
    print(f"[top10] excluding {len(exclude)} asteroids: {exclude}", flush=True)
    # Fresh reduced-sample single-scale and two-scale grid.
    tasks = [(k, 0.5, tuple(exclude)) for k in GRID]
    rows = evaluate_many(tasks, workers=workers)
    rows.sort(key=lambda r: r["kappa"])
    i1s = [i for i, r in enumerate(rows) if abs(r["kappa"] - 1.0) < 1e-12]
    assert len(i1s) == 1
    ss = single_scale_from_row(rows[i1s[0]], 0.5)
    ss["n_asteroids"] = 1846 - len(exclude)
    ul_one_sub = float(ss["UL_one"])
    fit_tasks = []
    for est in ("ML", "REML"):
        key = "neg2logL_ml" if est == "ML" else "neg2logL_reml"
        vals = np.array([r[key] for r in rows])
        i = int(np.argmin(vals))
        assert 0 < i < len(rows) - 1, (est, i, rows[i]["kappa"])
        fit_tasks.append((0.5, est, rows[i - 1]["kappa"], rows[i + 1]["kappa"],
                          tuple(exclude), ul_one_sub, "reduced top-10-removed single-scale UL_one at kappa=1"))
    nw = max(1, min(len(fit_tasks), workers, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        fits = list(ex.map(_fit_estimator_task, fit_tasks))
    out = {
        "selection_rule": "top 10 asteroids by |z_a| in single-scale baseline (src/fit_baseline.py, floor 0.5 mas)",
        "excluded_asteroids": top,
        "exclude_source_ids": exclude,
        "single_scale": ss,
        "two_scale": {r["estimator"]: r for r in fits},
        "grid_k": GRID,
        "grid_rows": rows,
        "N_remaining": int(ss["N"]),
        "n_asteroids_remaining": ss["n_asteroids"],
        "wall_s": float(time.time() - t_start),
    }
    json.dump(out, open("data/sensitivity_top10.json", "w"), indent=1)
    print(f"[top10] single UL_one={ul_one_sub:.6f} b={ss['b_hat']:.5f} nu={ss['nu_one']}", flush=True)
    for r in fits:
        ds = ("undefined" if r["delta_pct"] is None else
              f"{r['delta_pct']:.3f}% [{r['profile_ci_95_delta_pct'][0]:.2f},{r['profile_ci_95_delta_pct'][1]:.2f}]")
        print(f"[top10] {r['estimator']}: kappa={r['kappa_hat']:.6f} b={r['b_hat']:.5f} "
              f"s_b={r['s_b']:.5f} UL={r['UL_two']:.6f} delta={ds}", flush=True)
    print(f"[top10] wrote data/sensitivity_top10.json wall={time.time()-t_start:.1f}s", flush=True)
    return out


def stage_t(workers=10):
    t_start = time.time()
    base = json.load(open("data/baseline_floor0.5.json"))
    ul_one = float(base["UL"])
    tasks = [(k, 0.5, None, True) for k in T_GRID]
    print(f"[t] Student-t(df=5) pseudo-likelihood grid {len(tasks)} kappas...", flush=True)
    nw = max(1, min(workers, len(tasks), os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        rows = list(ex.map(_full_residual_task, tasks))
    rows.sort(key=lambda r: r["kappa"])
    vals = np.array([r["t5_loglik"] for r in rows])
    i = int(np.argmin(-vals))
    # maximize loglik -> np.argmax
    i = int(np.argmax(vals))
    assert 0 < i < len(rows) - 1, ("t max at boundary", i, rows[i]["kappa"], rows[i]["t5_loglik"])
    print(f"[t] grid max kappa={rows[i]['kappa']} loglik={rows[i]['t5_loglik']:.3f}", flush=True)

    def neg_obj(logk):
        rr = _full_residual_task((float(math.exp(logk)), 0.5, None, True))
        return -rr["t5_loglik"]

    res = minimize_scalar(neg_obj, bounds=(math.log(rows[i - 1]["kappa"]),
                                           math.log(rows[i + 1]["kappa"])),
                          method="bounded", options={"xatol": 1e-4, "maxiter": 40})
    assert res.success, res
    logkt = float(res.x)
    assert math.log(rows[i - 1]["kappa"]) + 1e-5 < logkt < math.log(rows[i + 1]["kappa"]) - 1e-5, res
    kappa_t = float(math.exp(logkt))
    fit_t = _full_residual_task((kappa_t, 0.5, None, True))
    nu_one = int(fit_t["nu_one"]); nu_two = nu_one - 1
    tq_nu = float(student_t.ppf(0.95, nu_two))
    s_b_t = math.sqrt(fit_t["t5_mean_square"] / fit_t["d2"])
    ub_t = fit_t["b_hat"] + tq_nu * s_b_t
    ul_t = max(0.0, ub_t)
    delta_t = 100.0 * (ul_t - ul_one) / ul_one
    # Gaussian comparator at the same kappa_t
    s2_g = fit_t["RSS"] / nu_two
    sb_g = math.sqrt(s2_g / fit_t["d2"])
    ul_g = max(0.0, fit_t["b_hat"] + tq_nu * sb_g)
    delta_g = 100.0 * (ul_g - ul_one) / ul_one
    out = {
        "definition": (
            "Student-t(df=5) scale pseudo-likelihood on exact residualized transit coordinates "
            "at each kappa: exact nuisance+b projection under weights W_k; common t scale s "
            "profiled by score root (s_- = s, s_+ = kappa*s); base-coordinate Jacobian "
            "-n_transits*log(kappa); maximize over kappa. b_hat from exact weighted LS at kappa_t; "
            "UL_t uses variance scale s^2*5/(5-2) with t_{0.95,nu_two}. Robustness "
            "pseudo-likelihood, not the primary Gaussian likelihood."
        ),
        "ul_one": ul_one,
        "nu_one": nu_one, "nu_two": nu_two,
        "t_df": T_DF,
        "grid_k": T_GRID,
        "grid_rows": rows,
        "kappa_t": kappa_t,
        "t5_s": fit_t["t5_s"], "t5_s_plus": fit_t["t5_s_plus"],
        "t5_loglik": fit_t["t5_loglik"],
        "t5_loglik_yk": fit_t["t5_loglik_yk"],
        "t5_mean_square": fit_t["t5_mean_square"],
        "fit_at_kappa_t": fit_t,
        "b_hat": fit_t["b_hat"],
        "s_b_t": s_b_t, "t95_nu_two": tq_nu,
        "UL_t": float(ul_t), "untruncated_ub_t": float(ub_t),
        "delta_t_pct": float(delta_t),
        "gaussian_same_kappa": {
            "b_hat": fit_t["b_hat"], "s_b": sb_g, "UL": ul_g, "delta_pct": delta_g,
        },
        "opt": {"success": bool(res.success), "nfev": int(res.nfev),
                "fun": float(res.fun), "x_logk": logkt},
        "wall_s": float(time.time() - t_start),
    }
    json.dump(out, open("data/sensitivity_t.json", "w"), indent=1)
    print(f"[t] kappa_t={kappa_t:.6f} s_minus={fit_t['t5_s']:.5f} s_plus={fit_t['t5_s_plus']:.5f} "
          f"b={fit_t['b_hat']:.5f} s_b_t={s_b_t:.5f} UL_t={ul_t:.5f} delta_t={delta_t:.2f}% "
          f"(gauss same kappa UL={ul_g:.5f} delta={delta_g:.2f}%)", flush=True)
    print(f"[t] wrote data/sensitivity_t.json wall={time.time()-t_start:.1f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="floors,cluster,top10,t")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s == "floors":
            stage_floors(args.workers)
        elif s == "cluster":
            stage_cluster(args.workers)
        elif s == "top10":
            stage_top10(args.workers)
        elif s == "t":
            stage_t(args.workers)
        else:
            raise SystemExit(f"unknown stage {s}")


if __name__ == "__main__":
    main()
