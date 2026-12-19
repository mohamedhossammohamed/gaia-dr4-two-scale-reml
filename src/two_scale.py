#!/usr/bin/env python3
"""Exact two-scale astrometric REML/ML estimator.

For each transit the uncertainty ellipse is decomposed into precise (-) and imprecise (+)
eigen-coordinates standardized by sqrt(eigenvalue). The two-scale model multiplies the
imprecise coordinate by 1/kappa, then performs exact weighted least squares including
per-asteroid local 8-column nuisance, shared EMB state / GM_sun / spin, weekly frame
rotations, and the dark matter response g. No single-scale projection is reused across kappa.

Exact reduced normal-equation form:
  H_nn = sum_a Z_a^T Z_a, h_ng = sum_a Z_a^T g_a, h_gg = sum_a g_a^T g_a
  after local SVD projection onto complement of A8_a (all under the current kappa weights).
  d2 = h_gg - h_ng^T H_nn^+ h_ng
  dy = g^T y - h_ng^T H_nn^+ Z^T y
  b_hat = dy / d2
  RSS_total = ||y||^2 - (Z^T y)^T H_nn^+ (Z^T y) - dy^2 / d2
where y is locally residualized only against A8; global nuisance and b are profiled exactly.
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np

RAD2MAS = 206264806.24709636

# Metadata fixed by cached column files (loaded once lazily)
_META = None


def _load_meta():
    global _META
    if _META is not None:
        return _META
    files = sorted(glob.glob("data/columns/source_*.npz"))
    assert len(files) == 1846, len(files)
    tmins = []
    source_ids = []
    for f in files:
        z = np.load(f)
        tmins.append((float(z["t"].min()), float(z["t"].max())))
        source_ids.append(int(z["source_id"]))
    t_min = min(a for a, _ in tmins)
    t_max = max(b for _, b in tmins)
    weeks_global = sorted({int(np.floor((float(t) - t_min) / 7.0))
                           for f in files for t in np.load(f)["t"]})
    week_remap = {w: i for i, w in enumerate(weeks_global)}
    nweeks = len(weeks_global)
    m_global = 3 * nweeks + 10
    _META = dict(files=files, source_ids=source_ids, t_min=t_min, t_max=t_max,
                 t_center=0.5 * (t_min + t_max),
                 week_remap=week_remap, nweeks=nweeks, m_global=m_global)
    return _META


def base_whitener(z, floor=0.5):
    S = z["S"]; R = z["R"]; n = z["nccd"]
    cxx = S[:, 0] + R[:, 0] / n + floor ** 2
    cxy = S[:, 1] + R[:, 1] / n
    cyy = S[:, 2] + R[:, 2] / n + floor ** 2
    C = np.empty((len(n), 2, 2))
    C[:, 0, 0] = cxx; C[:, 0, 1] = cxy; C[:, 1, 0] = cxy; C[:, 1, 1] = cyy
    w, V = np.linalg.eigh(C)
    assert np.all(w > 0)
    W = (V / np.sqrt(w)[:, None, :]).transpose(0, 2, 1)
    return C, w, V, W


def tau_whitener(W, kappa):
    """Scale imprecise standardized coordinate by 1/kappa (kappa>0)."""
    assert kappa > 0 and np.isfinite(kappa)
    Wk = W.copy()
    Wk[:, 1, :] /= kappa
    return Wk


def local_residualize(A, *mats, return_logdet=False):
    norms = np.linalg.norm(A, axis=0)
    good = norms > 0
    out = []
    if not np.any(good):
        res = [m.copy() for m in mats]
        return (res, 0, 0.0) if return_logdet else (res, 0)
    X = A[:, good] / norms[good]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = (s[0] * 1e-10) if len(s) and s[0] > 0 else 0.0
    keep = s > tol
    r = int(np.sum(keep))
    U = U[:, :r]
    for m in mats:
        out.append(m - U @ (U.T @ m))
    if return_logdet:
        logdet = 2.0 * (float(np.sum(np.log(norms[good]))) + float(np.sum(np.log(s[keep]))))
        return out, r, logdet
    return out, r


def build_global_columns(z, W, week_ids, weeks_a, t_center, nweeks):
    ntr = len(z["t"])
    nwa = len(weeks_a)
    q = 10
    Z = np.zeros((2 * ntr, 3 * nwa + q), dtype=float)
    Jw = np.einsum("nij,njk->nik", W, z["Jrot"]).reshape(2 * ntr, 3)
    wmap = {int(w): i for i, w in enumerate(weeks_a)}
    for it, w in enumerate(week_ids):
        b = wmap[int(w)]
        Z[2 * it:2 * it + 2, 3 * b:3 * b + 3] = Jw[2 * it:2 * it + 2, :]
    Aemb = np.einsum("nij,njk->nik", W, z["A_emb"]).reshape(2 * ntr, 6)
    Agm = np.einsum("nij,nj->ni", W, z["A_gm"]).reshape(2 * ntr, 1)
    tau = (z["t"] - t_center) / 1000.0
    spin = Jw * np.repeat(tau, 2)[:, None]
    Z[:, 3 * nwa:] = np.column_stack([Aemb, Agm, spin])
    glob_idx = []
    for w in weeks_a:
        glob_idx.extend([3 * int(w) + k for k in range(3)])
    glob_idx.extend([3 * nweeks + k for k in range(q)])
    return Z, np.array(glob_idx, dtype=int)


def pdinv_scaled(H):
    """Symmetric scaled pseudoinverse; returns (pinv, rank, ev, logdet if full rank)."""
    H = 0.5 * (H + H.T)
    diag = np.diag(H).copy()
    assert np.all(diag >= 0)
    scale = np.sqrt(np.maximum(diag, 1e-300))
    Hs = H / np.outer(scale, scale)
    ev, V = np.linalg.eigh(Hs)
    tol = (max(ev[-1], 0.0) * 1e-10)
    keep = ev > tol
    inv = np.where(keep, 1.0 / ev, 0.0)
    pinv = ((V * inv[None, :]) @ V.T) / np.outer(scale, scale)
    r = int(np.sum(keep))
    if r == len(ev):
        logdet = 2.0 * float(np.sum(np.log(scale))) + float(np.sum(np.log(ev)))
    else:
        logdet = None
    return pinv, r, ev, logdet


def evaluate_kappa(kappa, floor=0.5, return_grams=False, progress=False,
                   exclude_sources=None):
    """Exact single-pass evaluation at kappa on the cached pre-registered sample.

    exclude_sources optionally removes whole asteroids (source_id iterable) for
    the pre-registered top-10 sensitivity variant.
    """
    meta = _load_meta()
    files = meta["files"]
    if exclude_sources is not None:
        ex = {int(x) for x in exclude_sources}
        files = [f for f, sid in zip(files, meta["source_ids"]) if sid not in ex]
    t_min = meta["t_min"]; t_center = meta["t_center"]
    week_remap = meta["week_remap"]; nweeks = meta["nweeks"]; m = meta["m_global"]
    H = np.zeros((m, m), dtype=float)
    h_ng = np.zeros(m, dtype=float)
    rhs_n = np.zeros(m, dtype=float)
    h_gg = 0.0
    rhs_g = 0.0
    ylocal2 = 0.0
    rank_local = 0
    local_logdet = 0.0
    ntrans = 0
    t0 = time.time()
    for fi, f in enumerate(files):
        z = np.load(f)
        _, _, _, W0 = base_whitener(z, floor)
        W = tau_whitener(W0, kappa)
        ntr = len(z["t"]); ntrans += ntr
        weeks_a = sorted({week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]})
        week_ids = [week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]]
        ew = np.einsum("nij,nj->ni", W, z["e_raw"]).reshape(-1)
        gw = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
        A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
        Z, glob_idx = build_global_columns(z, W, week_ids, weeks_a, t_center, nweeks)
        (er, gr, Zr), r, ld = local_residualize(A, ew, gw, Z, return_logdet=True)
        rank_local += r
        local_logdet += ld
        ZtZ = Zr.T @ Zr
        H[np.ix_(glob_idx, glob_idx)] += ZtZ
        h_ng[glob_idx] += Zr.T @ gr
        rhs_n[glob_idx] += Zr.T @ er
        h_gg += float(gr @ gr)
        rhs_g += float(gr @ er)
        ylocal2 += float(er @ er)
        if progress and (fi + 1) % 300 == 0:
            print(f"kappa={kappa:.6f} pass {fi+1}/{len(files)} {time.time()-t0:.1f}s", flush=True)
    pinv, rank_global, ev, logdet_H = pdinv_scaled(H)
    assert rank_global == m, (rank_global, m)
    Hb = pinv @ h_ng
    d2 = h_gg - float(h_ng @ Hb)
    assert d2 > 0, d2
    Hnr = pinv @ rhs_n
    dy = rhs_g - float(h_ng @ Hnr)
    bhat = dy / d2
    rss_total = ylocal2 - float(rhs_n @ Hnr) - dy * dy / d2
    assert rss_total > 0, rss_total
    N = 2 * ntrans
    nu_one = N - rank_local - rank_global - 1
    logdet_X = local_logdet + logdet_H + float(np.log(d2))
    out = dict(kappa=float(kappa), floor_mas=floor, N=N, n_transits=ntrans,
               rank_local=rank_local, rank_global=rank_global,
               nu_one=nu_one, nu_two=nu_one - 1,
               h_gg=float(h_gg), d2=float(d2), dy=float(dy), b_hat=float(bhat),
               ylocal2=float(ylocal2), rss_total=float(rss_total),
               rss_nuis=float(ylocal2 - float(rhs_n @ Hnr)),
               logdet_local=float(local_logdet), logdet_H=float(logdet_H),
               logdet_X=float(logdet_X),
               H_ev_min=float(ev[0]), H_ev_max=float(ev[-1]))
    # likelihood: N log(rss_total/N) + 2*Nplus log(kappa); Nplus = ntrans
    out["neg2logL_ml"] = float(N * np.log(rss_total / N) + 2.0 * ntrans * np.log(kappa))
    # REML: -(nu_one/2) log(RSS/nu_one) - 0.5 log|X^T X| - N_plus log(kappa)
    out["neg2logL_reml"] = float(nu_one * np.log(rss_total / nu_one) + logdet_X
                                 + 2.0 * ntrans * np.log(kappa))
    if return_grams:
        out["_H"] = H; out["_h_ng"] = h_ng; out["_pinv"] = pinv
        out["_rhs_n"] = rhs_n; out["_rhs_g"] = rhs_g
    return out


if __name__ == "__main__":
    import sys
    k = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print(json.dumps(evaluate_kappa(k, progress=True), indent=1))
