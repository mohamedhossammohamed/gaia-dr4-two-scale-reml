#!/usr/bin/env python3
"""Per-stage nuisance projection diagnostics on cached per-asteroid columns.

Computes how much DM information and residual variance remain after the 6 state columns,
7 columns (+thermal), and 8 columns (+photocenter), for full g, g_ast only, and g_obs only.
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from fit_baseline import whitener

FILES = sorted(glob.glob(os.environ.get("COLUMN_DIR", "data/columns") + "/source_*.npz"))


def one(path):
    z = np.load(path)
    C, w, V, W = whitener(z, 0.5)
    ntr = len(z["t"])
    e = np.einsum("nij,nj->ni", W, z["e_raw"]).reshape(-1)
    g = np.einsum("nij,nj->ni", W, z["g"]).reshape(-1)
    ga = np.einsum("nij,nj->ni", W, z["g_ast"]).reshape(-1)
    go = np.einsum("nij,nj->ni", W, z["g_obs"]).reshape(-1)
    A = np.einsum("nij,njk->nik", W, z["A8"]).reshape(2 * ntr, 8)
    norms = np.linalg.norm(A, axis=0)
    good = norms > 0
    Q, _ = np.linalg.qr(A[:, good] / norms[good], mode="reduced")
    em = None
    if "e_model" in z:
        em = np.einsum("nij,nj->ni", W, z["e_model"]).reshape(-1)

    res = {
        "ntr": ntr,
        "raw_e2": float(e @ e),
        "raw_p": float(np.sum(e.reshape(-1, 2)[:, 0] ** 2)),
        "raw_i": float(np.sum(e.reshape(-1, 2)[:, 1] ** 2)),
        "raw_g2": float(g @ g), "raw_ga2": float(ga @ ga), "raw_go2": float(go @ go),
        "stages": {},
    }
    if em is not None:
        res["model_raw_e2"] = float(em @ em)
        res["model_raw_p"] = float(np.sum(em.reshape(-1, 2)[:, 0] ** 2))
        res["model_raw_i"] = float(np.sum(em.reshape(-1, 2)[:, 1] ** 2))
    for k in (0, 6, 7, 8):
        if k == 0:
            er, gr, gar, gor = e, g, ga, go
            emr = em
        else:
            Qk = Q[:, :k]
            er = e - Qk @ (Qk.T @ e)
            gr = g - Qk @ (Qk.T @ g)
            gar = ga - Qk @ (Qk.T @ ga)
            gor = go - Qk @ (Qk.T @ go)
            emr = None if em is None else em - Qk @ (Qk.T @ em)
        d = {
            "e2": float(er @ er),
            "p": float(np.sum(er.reshape(-1, 2)[:, 0] ** 2)),
            "i": float(np.sum(er.reshape(-1, 2)[:, 1] ** 2)),
            "g_sq": float(gr @ gr), "ga2": float(gar @ gar), "go2": float(gor @ gor),
            "ge": float(gr @ er), "gage": float(gar @ er), "goge": float(gor @ er),
        }
        if emr is not None:
            d["model_e2"] = float(emr @ emr)
            d["model_p"] = float(np.sum(emr.reshape(-1, 2)[:, 0] ** 2))
            d["model_i"] = float(np.sum(emr.reshape(-1, 2)[:, 1] ** 2))
            d["model_ge"] = float(gr @ emr)
            d["model_gage"] = float(gar @ emr)
        res["stages"][str(k)] = d
    return res


def main():
    t0 = time.time()
    nproc = int(os.environ.get("NPROC", "10"))
    ctx = mp.get_context("fork")
    agg = None
    with ctx.Pool(nproc) as pool:
        for j, r in enumerate(pool.imap_unordered(one, FILES, chunksize=8)):
            if agg is None:
                agg = {"n_sources": 0, "stages": {}}
                for k in ("raw_e2", "raw_p", "raw_i", "raw_g2", "raw_ga2", "raw_go2",
                          "model_raw_e2", "model_raw_p", "model_raw_i"):
                    if k in r:
                        agg[k] = 0.0
                for k in ("0", "6", "7", "8"):
                    agg["stages"][k] = {kk: 0.0 for kk in r["stages"][k]}
            agg["n_sources"] += int(r["ntr"] > 0)
            for k in list(agg):
                if k not in ("n_sources", "stages"):
                    agg[k] += r.get(k, 0.0)
            for k, d in r["stages"].items():
                for kk, v in d.items():
                    agg["stages"][k][kk] = agg["stages"][k].get(kk, 0.0) + v
            if (j + 1) % 400 == 0:
                print(f"[{j+1}/{len(FILES)}] {time.time()-t0:.1f}s", flush=True)
    for k, d in agg["stages"].items():
        d["info_g_pct"] = 100.0 * d["g_sq"] / agg["raw_g2"]
        d["info_ga_pct"] = 100.0 * d["ga2"] / agg["raw_ga2"]
        d["info_go_pct"] = 100.0 * d["go2"] / agg["raw_go2"]
        d["mean_p"] = d["p"] / agg["n_sources"]
        d["mean_i"] = d["i"] / agg["n_sources"]
        d["bhat_local_g"] = d["ge"] / d["g_sq"]
        d["bhat_local_ga"] = d["gage"] / d["ga2"]
        d["bhat_local_go"] = d["goge"] / d["go2"]
        if "model_e2" in d:
            d["model_mean_p"] = d["model_p"] / agg["n_sources"]
            d["model_mean_i"] = d["model_i"] / agg["n_sources"]
            d["model_bhat_g"] = d["model_ge"] / d["g_sq"]
            d["model_bhat_ga"] = d["model_gage"] / d["ga2"]
    agg["e2_removed_frac"] = {k: 1.0 - d["e2"] / agg["raw_e2"] for k, d in agg["stages"].items()}
    out = os.environ.get("DIAG_OUT", "data/diag_stages.json")
    json.dump(agg, open(out, "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
