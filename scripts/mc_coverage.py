#!/usr/bin/env python3
"""Full-design exact batched Monte Carlo coverage (B=2,048) for ML and Harville REML.

Synthetic data are generated in the base-whitened eigenbasis of each transit covariance
C_i = S_i + R_i/n_i + floor^2 I_2 on the full design (1,846 asteroids, 84,398 transits,
N=168,796 rows, 14,768 local nuisance columns, 847 global columns). For fixed kappa all
projections are linear in the data, so B=2,048 synthetic draws are projected simultaneously
with exact re-projection at every kappa grid point (no single-scale projection reused).

Truth A: kappa_true=1, s_-=s_+=sqrt(RSS_one/nu_one) (single-scale baseline).
Truth B: kappa_true=kappa_hat_ML (1.3399), s_-=sqrt(RSS_two/nu_two) from the floor-0.5 fit.
Nuisance signal lies in the nuisance design column space at every kappa and is annihilated
by exact projection; adding b_true*g shifts b_hat(k)->b_hat(k)+b_true and leaves RSS(k),
kappa_ML/REML and profile CIs unchanged, so b_true=0 and b_true=5 are paired exact shifts.

Usage:
  python3 scripts/mc_coverage.py --B 2048 --step 0.00125

Outputs:
  data/two_scale_coverage.json
  data/two_scale_coverage_draws.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from scipy import sparse
from scipy.stats import chi2, t as student_t

sys.path.insert(0, "src")
import two_scale as ts

CHI2_95 = float(chi2.ppf(0.95, 1))


def preload_base_columns(floor=0.5):
    meta = ts._load_meta()
    files = meta["files"]
    t_min = meta["t_min"]
    week_remap = meta["week_remap"]
    t_center = meta["t_center"]
    nweeks = meta["nweeks"]
    cols = []
    ntrans_total = 0
    for fi, f in enumerate(files):
        z = np.load(f)
        C, w, V, W = ts.base_whitener(z, floor)
        ntr = len(z["t"])
        ntrans_total += ntr
        weeks_a = sorted({week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]})
        week_ids = [week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]]
        A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
        g = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
        Z, gi = ts.build_global_columns(z, W, week_ids, weeks_a, t_center, nweeks)
        Zt_base = sparse.csr_matrix(Z.T)
        cols.append(dict(A=A, g=g, Z=Z, gi=gi, Zt=Zt_base.copy(), Zt_base=Zt_base,
                         ntr=ntr, sid=int(z["source_id"])))
    assert len(cols) == 1846 and ntrans_total == 84398
    return cols, meta, ntrans_total


def local_basis(A):
    """Same SVD orthonormal basis/rank rule as src/two_scale.local_residualize."""
    norms = np.linalg.norm(A, axis=0)
    good = norms > 0
    if not np.any(good):
        return np.zeros((A.shape[0], 0)), 0, 0.0
    X = A[:, good] / norms[good]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = (s[0] * 1e-10) if len(s) and s[0] > 0 else 0.0
    keep = s > tol
    r = int(np.sum(keep))
    U = U[:, :r]
    logdet = 2.0 * (float(np.sum(np.log(norms[good]))) + float(np.sum(np.log(s[keep]))))
    return U, r, logdet


def residualize(M, U):
    return M - U @ (U.T @ M)


def evaluate_grid_batch(cols, meta, kappas, truth_name, kappa_true, s_minus, B, seed,
                        chunk_size=8):
    """Exact batched projections at all kappa grid points (ML and REML likelihoods)."""
    t0 = time.time()
    m = meta["m_global"]
    ntrans_total = sum(c["ntr"] for c in cols)
    N = 2 * ntrans_total
    kappas = np.asarray(kappas, dtype=float)
    assert np.all(kappas > 0) and np.all(np.diff(kappas) > 0)
    G = len(kappas)

    b_hat = np.zeros((G, B))
    rss_arr = np.zeros((G, B))
    nll_ml_arr = np.zeros((G, B))
    nll_reml_arr = np.zeros((G, B))
    sb_arr = np.zeros((G, B))
    ub_arr = np.zeros((G, B))
    d2_arr = np.zeros(G)
    rank_local_arr = np.zeros(G, dtype=int)
    logdet_X_arr = np.zeros(G)
    h_gg_arr = np.zeros(G)
    chunk_timing = []

    for start in range(0, G, chunk_size):
        tc = time.time()
        ks = kappas[start:start + chunk_size]
        gsz = len(ks)
        H = np.zeros((gsz, m, m), dtype=np.float64)
        h_ng = np.zeros((gsz, m), dtype=np.float64)
        h_gg = np.zeros(gsz, dtype=np.float64)
        R = np.zeros((gsz, m, B), dtype=np.float64)
        rg = np.zeros((gsz, B), dtype=np.float64)
        yl2 = np.zeros((gsz, B), dtype=np.float64)
        rl = np.zeros(gsz, dtype=int)
        ld_arr = np.zeros(gsz)

        for fi, c in enumerate(cols):
            rows = 2 * c["ntr"]
            A0 = c["A"]; g_base = c["g"]; Z0 = c["Z"]; gi = c["gi"]
            Zt = c["Zt"]; Zt_base = c["Zt_base"]
            rng = np.random.default_rng([int(seed), fi])
            eps = rng.standard_normal((rows, B))
            if truth_name == "B":
                Ybase = eps * s_minus
                Ybase[1::2, :] *= kappa_true
            else:
                Ybase = eps * s_minus
            for j, k in enumerate(ks):
                fac = np.ones(rows)
                fac[1::2] = 1.0 / k
                Ak = A0 * fac[:, None]
                U, r, ld = local_basis(Ak)
                rl[j] += r
                ld_arr[j] += ld
                gk = g_base * fac
                gr = residualize(gk, U)
                Zk = Z0 * fac[:, None]
                UZ = U.T @ Zk
                Zr = Zk - U @ UZ
                ix = np.ix_(gi, gi)
                H[j][ix] += Zr.T @ Zr
                h_ng[j][gi] += Zr.T @ gr
                h_gg[j] += float(gr @ gr)
                # Exact data-space projection without materializing Yres:
                # Yres = (I-UU^T) Yk, Zr = (I-UU^T) Zk, with Yk=D_k Ybase.
                # Zk^T Yk is a sparse matmul exploiting weekly/shared column structure.
                Yk = Ybase * fac[:, None]
                UTY = U.T @ Yk
                ZtU = Zt_base @ (fac[:, None] * U)
                Zt.data[:] = Zt_base.data * (fac[Zt.indices] ** 2)
                ZkTY = Zt @ Ybase
                R[j][gi, :] += ZkTY - ZtU @ UTY
                gkTY = gk @ Yk
                rg[j] += gkTY - (gk @ U) @ UTY
                yl2[j] += (np.einsum("ij,ij->j", Yk, Yk)
                           - np.einsum("ij,ij->j", UTY, UTY))
        chunk_timing.append({"chunk_start": start, "g": gsz, "wall_s": time.time() - tc})

        for j, k in enumerate(ks):
            gj = start + j
            rank_local_arr[gj] = rl[j]
            h_gg_arr[gj] = h_gg[j]
            pinv, rank_global, ev, logdet_H = ts.pdinv_scaled(H[j])
            assert rank_global == m, (k, rank_global, m)
            hg = h_ng[j]
            Hinv_h = pinv @ hg
            d2 = float(h_gg[j] - hg @ Hinv_h)
            assert d2 > 0, (k, d2)
            assert logdet_H is not None
            logdet_X = ld_arr[j] + float(logdet_H) + float(np.log(d2))
            logdet_X_arr[gj] = logdet_X
            d2_arr[gj] = d2
            PR = pinv @ R[j]
            dy = rg[j] - hg @ PR
            qform = np.einsum("ij,ij->j", R[j], PR)
            rss_nuis = yl2[j] - qform
            rss = rss_nuis - dy * dy / d2
            if np.any(rss <= 0):
                raise FloatingPointError(f"nonpositive RSS at k={k}: min {rss.min()}")
            b = dy / d2
            nu_one = N - rl[j] - rank_global - 1
            assert nu_one == 153180, (k, nu_one)
            nu_two = nu_one - 1
            t95 = float(student_t.ppf(0.95, nu_two))
            sb = np.sqrt((rss / nu_two) / d2)
            ub = b + t95 * sb
            nll_ml = N * np.log(rss / N) + 2.0 * ntrans_total * np.log(k)
            nll_reml = nu_one * np.log(rss / nu_one) + logdet_X + 2.0 * ntrans_total * np.log(k)
            b_hat[gj] = b
            rss_arr[gj] = rss
            sb_arr[gj] = sb
            ub_arr[gj] = ub
            nll_ml_arr[gj] = nll_ml
            nll_reml_arr[gj] = nll_reml

    out = dict(kappas=kappas, B=B, truth=truth_name,
               b_hat=b_hat, rss=rss_arr, s_b=sb_arr, ub=ub_arr,
               ul_trunc=np.maximum(0.0, ub_arr),
               nll_ml=nll_ml_arr, nll_reml=nll_reml_arr,
               d2=d2_arr, rank_local=rank_local_arr, h_gg=h_gg_arr,
               logdet_X=logdet_X_arr, wall_s=time.time() - t0,
               chunk_timing=chunk_timing, N=N, n_transits=ntrans_total)
    return out


def validate_batch_against_direct(cols, meta, truth_name, kappa_true, s_minus,
                                  seed, kappas=(1.0, 1.3), B_test=8):
    """Assert optimized batched projections equal direct dense residualization."""
    kappas = np.array(sorted(float(k) for k in kappas))
    fast = evaluate_grid_batch(cols, meta, kappas, truth_name, kappa_true, s_minus,
                               B_test, seed, chunk_size=len(kappas))
    m = meta["m_global"]
    ntrans_total = sum(c["ntr"] for c in cols)
    N = 2 * ntrans_total
    G = len(kappas)
    b_ref = np.zeros((G, B_test)); rss_ref = np.zeros((G, B_test))
    nll_ml_ref = np.zeros((G, B_test)); nll_reml_ref = np.zeros((G, B_test))
    logdet_ref = np.zeros(G); d2_ref = np.zeros(G)
    for j, k in enumerate(kappas):
        H = np.zeros((m, m)); hng = np.zeros(m); R = np.zeros((m, B_test))
        rg = np.zeros(B_test); yl2 = np.zeros(B_test)
        hgg = 0.0; rl = 0; ld = 0.0
        for fi, c in enumerate(cols):
            rows = 2 * c["ntr"]
            A0 = c["A"]; g_base = c["g"]; Z0 = c["Z"]; gi = c["gi"]
            rng = np.random.default_rng([int(seed), fi])
            eps = rng.standard_normal((rows, B_test))
            if truth_name == "B":
                Ybase = eps * s_minus
                Ybase[1::2, :] *= kappa_true
            else:
                Ybase = eps * s_minus
            fac = np.ones(rows); fac[1::2] = 1.0 / k
            U, r, lda = local_basis(A0 * fac[:, None])
            rl += r; ld += lda
            gk = g_base * fac
            Zk = Z0 * fac[:, None]
            # Fully dense reference residuals
            gr = residualize(gk, U)
            Zr = residualize(Zk, U)
            Yk = Ybase * fac[:, None]
            Yres = residualize(Yk, U)
            H[np.ix_(gi, gi)] += Zr.T @ Zr
            hng[gi] += Zr.T @ gr
            hgg += float(gr @ gr)
            R[gi, :] += Zr.T @ Yres
            rg += gr @ Yres
            yl2 += np.einsum("ij,ij->j", Yres, Yres)
        pinv, rank_global, ev, logdet_H = ts.pdinv_scaled(H)
        assert rank_global == m
        hg = hng
        d2 = float(hgg - hg @ (pinv @ hg))
        PR = pinv @ R
        dy = rg - hg @ PR
        rss = yl2 - np.einsum("ij,ij->j", R, PR) - dy * dy / d2
        b = dy / d2
        nu_one = N - rl - rank_global - 1
        logdet = ld + float(logdet_H) + float(np.log(d2))
        b_ref[j] = b; rss_ref[j] = rss; d2_ref[j] = d2; logdet_ref[j] = logdet
        nll_ml_ref[j] = N * np.log(rss / N) + 2.0 * ntrans_total * np.log(k)
        nll_reml_ref[j] = nu_one * np.log(rss / nu_one) + logdet + 2.0 * ntrans_total * np.log(k)
    checks = {
        "b_hat_max_rel": float(np.max(np.abs(fast["b_hat"] - b_ref) / np.maximum(1e-12, np.abs(b_ref)))),
        "rss_max_rel": float(np.max(np.abs(fast["rss"] - rss_ref) / np.maximum(1e-12, np.abs(rss_ref)))),
        "logdet_X_max_rel": float(np.max(np.abs(fast["logdet_X"] - logdet_ref) / np.maximum(1e-12, np.abs(logdet_ref)))),
        "nll_ml_max_rel": float(np.max(np.abs(fast["nll_ml"] - nll_ml_ref) / np.maximum(1e-12, np.abs(nll_ml_ref)))),
        "nll_reml_max_rel": float(np.max(np.abs(fast["nll_reml"] - nll_reml_ref) / np.maximum(1e-12, np.abs(nll_reml_ref)))),
        "d2_max_rel": float(np.max(np.abs(fast["d2"] - d2_ref) / d2_ref)),
        "b_hat_max_abs": float(np.max(np.abs(fast["b_hat"] - b_ref))),
        "rss_max_abs": float(np.max(np.abs(fast["rss"] - rss_ref))),
    }
    # Sparse vs dense summation order gives ~1e-11 relative RSS / likelihood
    # agreement; b_hat can differ by ~1e-6 absolute through dy cancellation.
    assert checks["b_hat_max_abs"] < 1e-5, checks
    assert checks["b_hat_max_rel"] < 1e-5, checks
    assert checks["rss_max_rel"] < 5e-9, checks
    assert checks["d2_max_rel"] < 5e-9, checks
    assert checks["logdet_X_max_rel"] < 5e-9, checks
    assert checks["nll_ml_max_rel"] < 5e-9, checks
    assert checks["nll_reml_max_rel"] < 5e-9, checks
    return checks


def interp_poly(xs, ys, x, deg=3):
    if len(xs) >= 2:
        p = np.polynomial.polynomial.polyfit(xs, ys, min(deg, len(xs) - 1))
        return float(np.polynomial.polynomial.polyval(x, p))
    return float(ys[0])


def find_root_cubic(xs, ys, level):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float) - level
    x0 = float(xs.mean())
    p = np.polynomial.polynomial.polyfit(xs - x0, ys, min(3, len(xs) - 1))
    roots = np.roots(p[::-1]) if len(p) > 1 else np.array([])
    cand = []
    for r in roots:
        if abs(r.imag) < 1e-8:
            xr = float(r.real + x0)
            if xs.min() - 1e-9 <= xr <= xs.max() + 1e-9:
                cand.append(xr)
    i = int(np.argmin(np.abs(ys)))
    j = i - 1 if i > 0 else i + 1
    lin = float(xs[i] - ys[i] * (xs[j] - xs[i]) / (ys[j] - ys[i]))
    if not cand:
        return lin
    return min(cand, key=lambda x: abs(x - lin))


def analyze_draw(kappas_local, nll_col, b_col, sb_col, ub_col, kappa_true, step):
    nll = nll_col
    i0 = int(np.argmin(nll))
    if i0 == 0 or i0 == len(nll) - 1:
        raise RuntimeError(f"minimum hit grid boundary i0={i0} range={kappas_local[0]}..{kappas_local[-1]}")
    xm, x0, xp = kappas_local[i0 - 1], kappas_local[i0], kappas_local[i0 + 1]
    fm, f0, fp = nll[i0 - 1], nll[i0], nll[i0 + 1]
    h = x0 - xm
    denom = 2.0 * (fm - 2.0 * f0 + fp)
    if denom <= 0:
        raise RuntimeError("nonpositive curvature at grid minimum")
    du = h * (fm - fp) / (2.0 * (fm - 2.0 * f0 + fp))
    khat = float(x0 + du)
    a = (fm - 2.0 * f0 + fp) / (2.0 * h * h)
    b = (fp - fm) / (2.0 * h)
    nll_min = float(f0 - b * b / (4.0 * a))
    level = nll_min + CHI2_95

    if nll[0] < level:
        raise RuntimeError(f"left profile root outside grid; nll[0]={nll[0]} level={level} range={kappas_local[0]}")
    il = None
    for i in range(i0, 0, -1):
        if nll[i - 1] >= level:
            il = i - 1
            break
    if il is None:
        raise RuntimeError("left root not found")
    if nll[-1] < level:
        raise RuntimeError(f"right profile root outside grid; nll[-1]={nll[-1]} level={level} range={kappas_local[-1]}")
    ir = None
    for i in range(i0, len(nll) - 1):
        if nll[i + 1] >= level:
            ir = i + 1
            break
    if ir is None:
        raise RuntimeError("right root not found")

    l_idx = sorted(set([max(0, il - 1), il, min(len(nll) - 1, il + 1), min(len(nll) - 1, il + 2)]))
    klo = find_root_cubic(kappas_local[l_idx], nll[l_idx], level)
    r_idx = sorted(set([max(0, ir - 2), max(0, ir - 1), ir, min(len(nll) - 1, ir + 1)]))
    khi = find_root_cubic(kappas_local[r_idx], nll[r_idx], level)
    if not (0 <= klo < khat < khi and khat - 0.02 <= klo and khi <= khat + 0.02):
        raise RuntimeError(f"CI sanity failed klo={klo} khat={khat} khi={khi}")
    j = int(np.searchsorted(kappas_local, khat))
    lo = max(0, min(len(kappas_local) - 4, j - 2))
    idx = np.arange(lo, min(len(kappas_local), lo + 4))
    bhat_val = interp_poly(kappas_local[idx], b_col[idx], khat)
    sb_val = interp_poly(kappas_local[idx], sb_col[idx], khat)
    # profile path of untruncated upper bound over CI, including interpolated endpoints
    def interp_at(x):
        jj = int(np.searchsorted(kappas_local, x))
        ll = max(0, min(len(kappas_local) - 4, jj - 2))
        ii = np.arange(ll, min(len(kappas_local), ll + 4))
        return interp_poly(kappas_local[ii], ub_col[ii], x)
    ub_lo = interp_at(klo); ub_hi = interp_at(khi)
    inside = (kappas_local > klo) & (kappas_local < khi)
    ub_path = np.concatenate([[ub_lo], ub_col[inside], [ub_hi]])
    return dict(kappa_hat=khat, nll_min=nll_min, ci_lo=klo, ci_hi=khi,
                b_hat_khat=bhat_val, s_b_khat=sb_val, ub_khat=bhat_val + 0.0 * sb_val,
                ub_path=ub_path,
                covered=bool(klo <= kappa_true <= khi))


def classify(delta, dlo, dhi, finite=True):
    if not finite or not np.isfinite(delta) or not np.isfinite(dlo) or not np.isfinite(dhi):
        return "undefined"
    if abs(delta) <= 0.05 and dlo >= -0.05 and dhi <= 0.05:
        return "below_threshold"
    if abs(delta) > 0.05 and (dlo > 0.05 or dhi < -0.05):
        return "above_threshold"
    return "inconclusive"


def summarize_estimator(res, est_name, kloc, mask, kappa_true, base_obs, B, grid_cfg):
    kappas = res["kappas"]
    nll_all = res["nll_ml"] if est_name == "ML" else res["nll_reml"]
    nll_loc = nll_all[mask]
    b_loc = res["b_hat"][mask]
    sb_loc = res["s_b"][mask]
    ub_loc = res["ub"][mask]

    # single-scale exact fit at kappa=1 (from same grid evaluation; must be present)
    i1_candidates = np.where(np.isclose(kappas, 1.0, atol=1e-12))[0]
    assert len(i1_candidates) == 1, kappas[np.isclose(kappas, 1.0, atol=1e-12)]
    i1 = int(i1_candidates[0])
    b1 = res["b_hat"][i1]
    rss1 = res["rss"][i1]
    d2_1 = float(res["d2"][i1])
    nu_one = int(res["N"] - res["rank_local"][i1] - 847 - 1)
    assert nu_one == 153180
    nu_two = nu_one - 1
    t95_one = float(student_t.ppf(0.95, nu_one))
    t95_two = float(student_t.ppf(0.95, nu_two))
    sb1 = np.sqrt((rss1 / nu_one) / d2_1)
    ub1 = b1 + t95_one * sb1
    ul1 = np.maximum(0.0, ub1)

    khat = np.zeros(B); nll_min = np.zeros(B); ci_lo = np.zeros(B); ci_hi = np.zeros(B)
    b_two = np.zeros(B); sb_two = np.zeros(B); ub_two = np.zeros(B)
    covered = np.zeros(B, dtype=bool)
    delta_b0 = np.full(B, np.nan); dlo_b0 = np.full(B, np.nan); dhi_b0 = np.full(B, np.nan)
    delta_b5 = np.full(B, np.nan); dlo_b5 = np.full(B, np.nan); dhi_b5 = np.full(B, np.nan)
    for j in range(B):
        A = analyze_draw(kloc, nll_loc[:, j], b_loc[:, j], sb_loc[:, j], ub_loc[:, j],
                         kappa_true, grid_cfg["step"])
        khat[j] = A["kappa_hat"]; nll_min[j] = A["nll_min"]
        ci_lo[j] = A["ci_lo"]; ci_hi[j] = A["ci_hi"]; covered[j] = A["covered"]
        b_two[j] = A["b_hat_khat"]
        sb_two[j] = A["s_b_khat"]
        ub_two[j] = A["b_hat_khat"] + t95_two * A["s_b_khat"]
        for b_true, delta_out, dlo_out, dhi_out in (
                (0.0, delta_b0, dlo_b0, dhi_b0), (5.0, delta_b5, dlo_b5, dhi_b5)):
            ul1_bt = max(0.0, float(ub1[j] + b_true))
            if ul1_bt > 0:
                delta_out[j] = (max(0.0, ub_two[j] + b_true) - ul1_bt) / ul1_bt
                ul_path = np.maximum(0.0, A["ub_path"] + b_true)
                deltas = (ul_path - ul1_bt) / ul1_bt
                dlo_out[j] = float(np.min(deltas))
                dhi_out[j] = float(np.max(deltas))
            else:
                delta_out[j] = np.nan; dlo_out[j] = np.nan; dhi_out[j] = np.nan

    def stats_for_b(b_true, delta, dlo, dhi):
        ul1 = np.maximum(0.0, ub1 + b_true)
        ul2 = np.maximum(0.0, ub_two + b_true)
        defined_den = ul1 > 0
        defined = defined_den & np.isfinite(delta)
        d = delta[defined]
        dd = delta[defined_den]  # all defined denominator draws (NaN delta excluded)
        cls_all = [classify(delta[i], dlo[i], dhi[i], bool(defined_den[i])) for i in range(B)]
        counts_all = {c: int(sum(1 for x in cls_all if x == c)) for c in
                      ("below_threshold", "above_threshold", "inconclusive", "undefined")}
        cls_pos = [classify(delta[i], dlo[i], dhi[i], True) for i in range(B) if defined_den[i]]
        counts_pos = {c: int(sum(1 for x in cls_pos if x == c)) for c in
                      ("below_threshold", "above_threshold", "inconclusive")}
        out = {
            "n_draws": int(B),
            "n_ul_one_positive": int(np.sum(defined_den)),
            "delta_undefined_fraction": float(np.mean(~defined)),
            "ul_one_mean": float(np.mean(ul1)),
            "ul_one_median": float(np.median(ul1)),
            "ul_two_mean": float(np.mean(ul2)),
            "ul_two_median": float(np.median(ul2)),
            "ul_two_minus_one_mean": float(np.mean(ul2 - ul1)),
            "delta_percentiles_defined": ({str(q): float(np.percentile(d, q)) for q in (2.5, 25, 50, 75, 97.5)}
                                          if len(d) else None),
            "delta_mean_defined": float(np.mean(d)) if len(d) else None,
            "delta_median_defined": float(np.median(d)) if len(d) else None,
            "delta_sd_defined": float(np.std(d, ddof=1)) if len(d) > 1 else None,
            "delta_bias_vs_zero_change": float(np.mean(d)) if len(d) else None,
            "delta_bias_vs_observed_primary": float(np.mean(d) - base_obs["delta_primary"]) if len(d) else None,
            "delta_trimmed_5_95_mean": float(np.mean(np.clip(d, *np.percentile(d, [5, 95])))) if len(d) > 2 else None,
            "delta_trimmed_5_95_sd": float(np.std(np.clip(d, *np.percentile(d, [5, 95])), ddof=1)) if len(d) > 2 else None,
            "delta_abs_gt_5pct_fraction_defined": float(np.mean(np.abs(d) > 0.05)) if len(d) else None,
            "threshold_counts_all": counts_all,
            "exceed_threshold_fraction_all": float(counts_all["above_threshold"] / B),
            "threshold_counts_among_positive_ul_one": counts_pos,
            "exceed_threshold_fraction_positive_ul_one": float(counts_pos["above_threshold"] / max(1, int(np.sum(defined_den)))),
        }
        if b_true > 0:
            ub_cov_one = float(np.mean((ub1 + b_true) >= b_true))
            ub_cov_two = float(np.mean((ub_two + b_true) >= b_true))
            tri_cov_one = float(np.mean(ul1 >= b_true))
            tri_cov_two = float(np.mean(ul2 >= b_true))
            out["ul_coverage_b5"] = {
                "single_scale_untruncated": ub_cov_one,
                "two_scale_untruncated": ub_cov_two,
                "mc_se_two_scale": float(np.sqrt(ub_cov_two * (1 - ub_cov_two) / B)),
                "single_scale_truncated": tri_cov_one,
                "two_scale_truncated": tri_cov_two,
                "n_covered_two_scale": int(np.sum((ub_two + b_true) >= b_true)),
                "two_scale_untruncated_percentiles_minus5": {
                    str(q): float(np.percentile(ub_two + b_true - 5.0, q)) for q in (2.5, 50, 97.5)},
            }
        return out

    cov_k = float(np.mean(covered))
    return {
        "estimator": est_name,
        "B": int(B),
        "n_grid_local": int(len(kloc)),
        "local_grid_range": [float(kloc[0]), float(kloc[-1])],
        "kappa_hat_mean": float(np.mean(khat)),
        "kappa_hat_median": float(np.median(khat)),
        "kappa_hat_sd": float(np.std(khat, ddof=1)),
        "kappa_hat_percentiles": {str(q): float(np.percentile(khat, q)) for q in (2.5, 50, 97.5)},
        "kappa_hat_min_max": [float(khat.min()), float(khat.max())],
        "kappa_profile_ci_coverage": cov_k,
        "kappa_profile_ci_coverage_mc_se": float(np.sqrt(cov_k * (1 - cov_k) / B)),
        "kappa_ci_width_mean": float(np.mean(ci_hi - ci_lo)),
        "kappa_ci_lo_min_max": [float(ci_lo.min()), float(ci_lo.max())],
        "kappa_ci_hi_min_max": [float(ci_hi.min()), float(ci_hi.max())],
        "nu_one": nu_one, "nu_two": nu_two, "t95_one": t95_one, "t95_two": t95_two,
        "b0": stats_for_b(0.0, delta_b0, dlo_b0, dhi_b0),
        "b5": stats_for_b(5.0, delta_b5, dlo_b5, dhi_b5),
        "arrays": {
            "kappa_hat": khat, "kappa_ci_lo": ci_lo, "kappa_ci_hi": ci_hi, "kappa_covered": covered,
            "b_two": b_two, "sb_two": sb_two, "ub_two": ub_two,
            "delta_b0": delta_b0, "delta_ci_lo_b0": dlo_b0, "delta_ci_hi_b0": dhi_b0,
            "delta_b5": delta_b5, "delta_ci_lo_b5": dlo_b5, "delta_ci_hi_b5": dhi_b5,
            "single_b": b1, "single_sb": sb1, "single_ub": ub1, "single_ul": ul1,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2048)
    ap.add_argument("--step", type=float, default=0.00125)
    ap.add_argument("--halfwidth", type=float, default=0.040)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--out", default="data/two_scale_coverage.json")
    ap.add_argument("--draws-out", default="data/two_scale_coverage_draws.npz")
    ap.add_argument("--truths", default="A,B")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--validate", type=int, default=1)
    # Estimator-specific windows: ML and REML have different finite-sample
    # centres under the same truth (ML is biased upward by asymmetric along-scan leverage).
    ap.add_argument("--ml-centers-a", default="1.102")
    ap.add_argument("--reml-centers-a", default="1.0")
    ap.add_argument("--ml-centers-b", default="1.475")
    ap.add_argument("--reml-centers-b", default="1.340")
    args = ap.parse_args()
    t0 = time.time()
    base = json.load(open("data/baseline_floor0.5.json"))
    ml = json.load(open("data/two_scale_ml.json"))
    s_one = float(np.sqrt(base["s2"]))
    kappa_ml = float(ml["kappa_hat_ML"])
    s_minus_two = float(np.sqrt(ml["ML"]["s2_nu_two"]))
    print(f"s_one={s_one} kappa_ML={kappa_ml} s_minus_two={s_minus_two}", flush=True)
    cols, meta, ntrans = preload_base_columns(0.5)
    print(f"preloaded cols in {time.time()-t0:.1f}s ntrans={ntrans}", flush=True)
    base_obs = {"delta_primary": ml["delta_pct_primary"] / 100.0,
                "UL_one_observed": base["UL"]}
    out = {
        "floor_mas": 0.5, "seed": args.seed, "B": args.B,
        "grid_step": args.step, "grid_halfwidth_centers": args.halfwidth,
        "primary_estimator": "REML", "comparator_estimator": "ML",
        "observed_inputs": {
            "baseline_single_scale": {k: base[k] for k in ("b_hat", "s_b", "s2", "RSS", "UL", "nu")},
            "two_scale_ML": {k: ml["ML"][k] for k in ("kappa", "s2_nu_two", "s_b_nu_two", "rss_total", "nu_two")},
            "kappa_hat_ML": kappa_ml, "kappa_hat_REML": ml["kappa_hat_REML"],
            "UL_one_observed": base["UL"], "delta_primary_observed_pct": ml["delta_pct_primary"],
        },
        "truths": {},
        "validation": {},
    }
    if args.validate:
        for vname, vt, vs in (("A", 1.0, s_one), ("B", kappa_ml, s_minus_two)):
            tval = time.time()
            checks = validate_batch_against_direct(cols, meta, vname, vt, vs,
                                                   args.seed + (0 if vname == "A" else 100000),
                                                   kappas=(1.0, 1.3), B_test=8)
            checks["wall_s"] = time.time() - tval
            out["validation"][vname] = checks
            print(f"validation truth {vname}: {checks}", flush=True)
    draw_dict = {}
    for truth in args.truths.split(","):
        truth = truth.strip()
        if truth == "A":
            kt = 1.0; sm = s_one
            ml_centers = [float(x) for x in args.ml_centers_a.split(",")]
            reml_centers = [float(x) for x in args.reml_centers_a.split(",")]
        elif truth == "B":
            kt = kappa_ml; sm = s_minus_two
            ml_centers = [float(x) for x in args.ml_centers_b.split(",")]
            reml_centers = [float(x) for x in args.reml_centers_b.split(",")]
        else:
            raise ValueError(truth)
        est_centers = {"ML": ml_centers, "REML": reml_centers}
        est_windows = {est: [(c - args.halfwidth, c + args.halfwidth) for c in centers]
                       for est, centers in est_centers.items()}
        grid_set = {1.0, round(kt, 10)}
        for est, windows in est_windows.items():
            for lo, hi in windows:
                npts = int(round((hi - lo) / args.step)) + 1
                arr = np.linspace(lo, hi, npts)
                grid_set.update(np.round(arr, 10).tolist())
        kappas = np.array(sorted(grid_set), dtype=float)
        print(f"running truth {truth}: kappa_true={kt} s_minus={sm} kappas={len(kappas)} "
              f"windows={est_windows}", flush=True)
        tt = time.time()
        res = evaluate_grid_batch(cols, meta, kappas, truth, kt, sm, args.B,
                                  args.seed + (0 if truth == "A" else 100000),
                                  chunk_size=args.chunk)
        print(f"grid batch truth {truth} done in {time.time()-tt:.1f}s", flush=True)
        # drop large arrays not needed except compact result fields
        truth_out = {
            "truth": truth, "kappa_true": kt, "s_minus": sm, "B": int(args.B),
            "grid_step": args.step, "estimator_windows": est_windows,
            "estimator_centers": est_centers,
            "n_grid_total": len(kappas), "kappas": [float(x) for x in kappas],
            "batch_wall_s": res["wall_s"], "chunk_timing": res["chunk_timing"],
            "estimators": {},
        }
        single_arrays = None
        for est_name in ("ML", "REML"):
            windows = est_windows[est_name]
            assert len(windows) == 1
            lo, hi = windows[0]
            mask = (kappas >= lo - 1e-9) & (kappas <= hi + 1e-9)
            kloc = np.array(kappas)[mask]
            grid_cfg = {"step": args.step, "window": [lo, hi]}
            summary = summarize_estimator(res, est_name, kloc, mask, kt, base_obs, args.B, grid_cfg)
            arrays = summary.pop("arrays")
            if single_arrays is None:
                single_arrays = {k: arrays[k] for k in ("single_b", "single_sb", "single_ub", "single_ul")}
                for k, v in single_arrays.items():
                    draw_dict[f"{truth}_{k}"] = v
            for k, v in arrays.items():
                if k.startswith("single_"):
                    continue
                draw_dict[f"{truth}_{est_name}_{k}"] = v
            truth_out["estimators"][est_name] = summary
            print(f"truth {truth} {est_name}: kappa mean={summary['kappa_hat_mean']:.6f} "
                  f"sd={summary['kappa_hat_sd']:.6f} CI cov={summary['kappa_profile_ci_coverage']:.4f} "
                  f"ULcov(b5)={summary['b5']['ul_coverage_b5']['two_scale_untruncated']:.4f}", flush=True)
        out["truths"][truth] = truth_out
    out["wall_s"] = time.time() - t0
    json.dump(out, open(args.out, "w"), indent=1)
    np.savez_compressed(args.draws_out, **draw_dict)
    print(f"wrote {args.out} {args.draws_out} wall={out['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
