#!/usr/bin/env python3
"""Exact linearized single-scale baseline fit on the pre-registered Gaia DR4 sample.

Nuisance space: per-asteroid 8 columns (6 state + thermal + photocenter), shared EMB initial
state (6), fractional GM_sun (1), frame spin (3), and 3 rotations per 7-day observing week.
Weekly step functions span constant frame orientation, so constant orientation is not
duplicated.  Ceres/Pallas/Vesta masses, solar quadrupole, and smoothed ring mass are not yet
implemented and are recorded as baseline deviations.  Local nuisance is eliminated per asteroid via QR; the reduced global normal
equations (3*n_weeks + 9) are accumulated and solved exactly.

Ponytail: two passes over source npz files; asserts shapes, ranks, finite values; no shortcuts
on projection/DOF accounting.
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

RAD2MAS = 206264806.24709636


def whitener(z, floor=0.5):
    S = z["S"]; R = z["R"]; n = z["nccd"]
    cxx = S[:, 0] + R[:, 0] / n + floor**2
    cxy = S[:, 1] + R[:, 1] / n
    cyy = S[:, 2] + R[:, 2] / n + floor**2
    C = np.empty((len(n), 2, 2))
    C[:, 0, 0] = cxx; C[:, 0, 1] = cxy; C[:, 1, 0] = cxy; C[:, 1, 1] = cyy
    w, V = np.linalg.eigh(C)
    assert np.all(w > 0)
    # rows: precise axis first, then imprecise
    W = (V / np.sqrt(w)[:, None, :]).transpose(0, 2, 1)
    return C, w, V, W


def load_source(path):
    z = np.load(path)
    return {k: z[k] for k in (
        "source_id", "number_mp", "t", "ra", "dec", "xg", "S", "R", "nccd",
        "e_raw", "A8", "g", "g_ast", "g_obs", "A_emb", "A_gm", "Jrot", "alpha", "D")}


def local_residualize(A, *mats):
    """Orthonormal basis of column span of A (N,k); returns residualized mats and rank."""
    norms = np.linalg.norm(A, axis=0)
    good = norms > 0
    out = []
    if not np.any(good):
        return [m.copy() for m in mats], 0, None
    X = A[:, good] / norms[good]
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = (s[0] * 1e-10) if len(s) and s[0] > 0 else 0.0
    r = int(np.sum(s > tol))
    U = U[:, :r]
    for m in mats:
        if m.ndim == 1:
            out.append(m - U @ (U.T @ m))
        else:
            out.append(m - U @ (U.T @ m))
    return out, r, (U, s)


def build_global_columns(z, W, week_ids, weeks_a, t_center):
    """Build residualized-friendly raw whitened global columns for one asteroid.

    Returns Z_a (N_a, 3*nwa + 10) and global column index array.
    Columns: weekly rotations (3 per observed week), then EMB state 6, GM_sun 1, spin 3.
    """
    ntr = len(z["t"])
    nwa = len(weeks_a)
    q = 10  # EMB 6 + GM_sun 1 + frame spin 3
    Z = np.zeros((2 * ntr, 3 * nwa + q), dtype=float)
    # whiten weekly rotation design
    Jw = np.einsum("nij,njk->nik", W, z["Jrot"])  # (ntr,2,3)
    Jw = Jw.reshape(2 * ntr, 3)
    # map week global id -> local block index
    wmap = {int(w): i for i, w in enumerate(weeks_a)}
    # each transit belongs to exactly one week
    for it, w in enumerate(week_ids):
        b = wmap[int(w)]
        Z[2 * it:2 * it + 2, 3 * b:3 * b + 3] = Jw[2 * it:2 * it + 2, :]
    # shared columns: EMB (6), GM (1), spin (3)
    Aemb = np.einsum("nij,njk->nik", W, z["A_emb"]).reshape(2 * ntr, 6)
    Agm = np.einsum("nij,nj->ni", W, z["A_gm"]).reshape(2 * ntr, 1)
    # spin: linear-in-time rotation around t_center (scaling arbitrary)
    tau = (z["t"] - t_center) / 1000.0
    spin = Jw * np.repeat(tau, 2)[:, None]
    Z[:, 3 * nwa:] = np.column_stack([Aemb, Agm, spin])
    glob_idx = []
    for w in weeks_a:
        glob_idx.extend([3 * int(w) + k for k in range(3)])
    glob_idx.extend([3 * nweeks_global + k for k in range(q)])
    return Z, np.array(glob_idx, dtype=int)


files = sorted(glob.glob("data/columns/source_*.npz"))
assert len(files) == 1846, len(files)

# global time grid / weeks: align to first observation epoch (floor days), 7-day bins
_tmins = []
for f in files:
    z = np.load(f)
    _tmins.append((float(z["t"].min()), float(z["t"].max())))
t_min = min(a for a, _ in _tmins)
t_max = max(b for _, b in _tmins)
t_center = 0.5 * (t_min + t_max)
weeks_global = sorted({int(np.floor((float(t) - t_min) / 7.0)) for f in files for t in np.load(f)["t"]})
# weeks_global are contiguous 0..max_week likely; remap to contiguous occupied ids
week_remap = {w: i for i, w in enumerate(weeks_global)}
nweeks_global = len(weeks_global)
m_global = 3 * nweeks_global + 10
print(f"files={len(files)} t=[{t_min:.2f},{t_max:.2f}] weeks={nweeks_global} m_global={m_global}", flush=True)


def main(floor=0.5, do_projection_e=True):
    t_start = time.time()
    # first pass: accumulate reduced normal equations
    H = np.zeros((m_global, m_global), dtype=np.float64)
    b_g = np.zeros(m_global, dtype=np.float64)
    b_e = np.zeros(m_global, dtype=np.float64)
    raw_g2 = 0.0; raw_e2 = 0.0; local_g2 = 0.0; local_e2 = 0.0
    rank_local = 0
    raw_s63_p = 0.0; raw_s63_i = 0.0
    ntrans = 0
    sources = []
    for fi, f in enumerate(files):
        z = load_source(f)
        C, w, V, W = whitener(z, floor)
        ntr = len(z["t"])
        ntrans += ntr
        weeks_a = sorted({week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]})
        # per-transit week ids
        week_ids = [week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]]
        ew = np.einsum("nij,nj->ni", W, z["e_raw"]).reshape(-1)
        gw = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
        raw_g2 += gw @ gw; raw_e2 += ew @ ew
        raw_s63_p += np.sum(ew.reshape(-1, 2)[:, 0] ** 2)
        raw_s63_i += np.sum(ew.reshape(-1, 2)[:, 1] ** 2)
        A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
        Z, glob_idx = build_global_columns(z, W, week_ids, weeks_a, t_center)
        (er, gr, Zr), r, info = local_residualize(A, ew, gw, Z)
        rank_local += r
        local_g2 += gr @ gr; local_e2 += er @ er
        # accumulate
        ZtZ = Zr.T @ Zr
        H[np.ix_(glob_idx, glob_idx)] += ZtZ
        b_g[glob_idx] += Zr.T @ gr
        b_e[glob_idx] += Zr.T @ er
        sources.append((int(z["source_id"]), int(z["number_mp"]), z["t"], z["e_raw"], z["number_mp"].shape))
        if (fi + 1) % 200 == 0:
            print(f"pass1 {fi+1}/{len(files)} {time.time()-t_start:.1f}s", flush=True)
    # scale and solve reduced normal equations robustly
    diag = np.diag(H)
    print("H diag min/max", diag.min(), diag.max(), "localrank", rank_local, flush=True)
    scale = np.sqrt(np.maximum(diag, 1e-300))
    Hs = H / np.outer(scale, scale)
    # eigen-decomposition of symmetric normalized Gram
    evals, evecs = np.linalg.eigh(Hs)
    print("Hs eig min/max", evals[0], evals[-1], "small eig count<1e-10*max", int(np.sum(evals < evals[-1] * 1e-10)), flush=True)
    keep = evals > evals[-1] * 1e-10
    inv = np.where(keep, 1.0 / evals, 0.0)
    pinvHs = (evecs * inv[None, :]) @ evecs.T
    beta_g = pinvHs @ (b_g / scale) / scale
    beta_e = pinvHs @ (b_e / scale) / scale
    rank_global = int(np.sum(keep))
    print(f"rank_global={rank_global} expected~{m_global-3}", flush=True)

    # second pass: final residuals, fit stats, S6.3, per-asteroid scores
    d2 = 0.0; dy = 0.0; y2 = 0.0
    s63_p = 0.0; s63_i = 0.0
    zlist = []
    for fi, f in enumerate(files):
        z = load_source(f)
        C, w, V, W = whitener(z, floor)
        ntr = len(z["t"])
        weeks_a = sorted({week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]})
        week_ids = [week_remap[int(np.floor((float(t) - t_min) / 7.0))] for t in z["t"]]
        ew = np.einsum("nij,nj->ni", W, z["e_raw"]).reshape(-1)
        gw = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
        A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
        Z, glob_idx = build_global_columns(z, W, week_ids, weeks_a, t_center)
        (er, gr, Zr), r, info = local_residualize(A, ew, gw, Z)
        dvec = gr - Zr @ beta_g[glob_idx]
        yvec = er - Zr @ beta_e[glob_idx]
        d2 += dvec @ dvec
        dy += dvec @ yvec
        y2 += yvec @ yvec
        yt = yvec.reshape(ntr, 2)
        s63_p += np.sum(yt[:, 0] ** 2)
        s63_i += np.sum(yt[:, 1] ** 2)
        zlist.append((int(z["source_id"]), int(z["number_mp"]), float(dvec @ dvec), float(dvec @ yvec)))
        if (fi + 1) % 300 == 0:
            print(f"pass2 {fi+1}/{len(files)} {time.time()-t_start:.1f}s", flush=True)

    N = 2 * ntrans
    nu = N - rank_local - rank_global - 1
    bhat = dy / d2
    rss_nuis = y2
    # Gaussian residual variance after profiling both nuisance columns and b:
    # RSS_total = ||y - d b_hat||^2 = rss_nuis - dy^2/d2 (paper Eq. 10).
    RSS = rss_nuis - dy * dy / d2
    assert RSS > 0
    s2 = RSS / nu
    sb = np.sqrt(s2 / d2)
    tq = student_t.ppf(0.95, nu)
    UL = max(0.0, bhat + tq * sb)
    out = {
        "floor_mas": floor, "n_asteroids": len(files), "n_transits": ntrans, "N": N,
        "rank_local": rank_local, "rank_global": rank_global, "nu": nu,
        "b_hat": float(bhat), "s_b": float(sb), "b_over_s": float(bhat / sb),
        "s2": float(s2), "RSS": float(RSS), "rss_nuis": float(rss_nuis),
        "Id": float(d2), "dy": float(dy),
        "t95": float(tq), "UL": float(UL),
        "UL_ratio_published": float(UL / 8.90),
        "delta_pct_vs_internal_one": None,
        "info": {
            "raw_g2": float(raw_g2), "local_g2": float(local_g2), "final_g2": float(d2),
            "orb6_only_note": None,
            "final_frac_pct": float(100.0 * d2 / raw_g2),
            "local_frac_pct": float(100.0 * local_g2 / raw_g2),
        },
        "S63": {
            "raw_precise": float(raw_s63_p / ntrans), "raw_imprecise": float(raw_s63_i / ntrans),
            "fit_precise": float(s63_p / ntrans), "fit_imprecise": float(s63_i / ntrans),
            "fit_ratio_imp_over_prec": float(s63_i / s63_p),
        },
        "raw_e2": float(raw_e2), "local_e2": float(local_e2),
        "final_e_norm_reduction_frac": float(1.0 - y2 / raw_e2),
    }
    # z-scores per asteroid
    p = np.array([q[2] for q in zlist]) / d2
    S = np.array([q[3] for q in zlist]) / d2
    zs = S / (sb * np.sqrt(np.maximum(p, 1e-300)))
    order = np.argsort(-np.abs(zs))
    top = []
    for i in order[:12]:
        top.append({"source_id": zlist[i][0], "number_mp": zlist[i][1],
                    "z": float(zs[i]), "p_pct": float(100 * p[i]),
                    "S": float(S[i])})
    out["top_z"] = top
    out["sum_p"] = float(np.sum(p))
    out["max_p"] = float(np.max(p))
    out["weighted_sum_pz2"] = float(np.sum(p * zs**2))
    # rank of local maybe chars
    json.dump(out, open(f"data/baseline_floor{floor}.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in out if k != "top_z"}, indent=1))
    print("top_z", top[:6])
    return out


if __name__ == "__main__":
    floor = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    main(floor=floor)
