#!/usr/bin/env python3
"""Compute per-asteroid transit-level residual vectors, nuisance design columns, DM response.

Outputs one compressed npz per qualifying source under data/columns/.
Ponytail: one stacked DOP853 integration per asteroid; asserts finite columns and shapes.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from fastdyn import FastEphemeris, earth_response_basis, predict_stacked
from dynamics import C_AU_DAY

OUT = Path(os.environ.get("COLUMN_OUT", "data/columns"))
OUT.mkdir(parents=True, exist_ok=True)
RAD2MAS = 206264806.24709636

FLOOR_MAS = 0.5
HR = 1e-6          # au, state position central-difference step
HV = 1e-8          # au/day, state velocity step
HA = 1e-12         # au/day^2, thermal amplitude step
HB = 1e3           # DM unit b step
HGM = 1e-6         # fractional GM_sun step

# populated in parent before fork
_PAYLOADS = {}
_EPH = None
_EARTH = None


def observer_sky_shift(p, xdot, D, delta_o):
    """Sky-plane shift (mas) in RA*cosdec, Dec from observer barycentric displacement delta_o (au).

    Implements Eq. (S3) of Tsai (2026): direct parallax + light-time coupling to asteroid velocity.
    p: (ntr,3), xdot: (ntr,3), D: (ntr,), delta_o: (ntr,3) -> (ntr,2) mas.
    """
    pdotx = np.sum(p * xdot, axis=1)
    pdotd = np.sum(p * delta_o, axis=1)
    dte = pdotd / (C_AU_DAY + pdotx)
    vec = -delta_o + xdot * dte[:, None]
    perp = vec - np.sum(vec * p, axis=1)[:, None] * p
    shift = perp / D[:, None]  # radians
    ra_r = np.arctan2(p[:, 1], p[:, 0])
    dec_r = np.arcsin(np.clip(p[:, 2], -1, 1))
    east = np.column_stack([-np.sin(ra_r), np.cos(ra_r), np.zeros_like(ra_r)])
    north = np.column_stack([-np.sin(dec_r) * np.cos(ra_r),
                             -np.sin(dec_r) * np.sin(ra_r),
                             np.cos(dec_r)])
    return np.column_stack([np.sum(shift * east, axis=1), np.sum(shift * north, axis=1)]) * RAD2MAS


def process_source(sid):
    out_path = OUT / f"source_{sid}.npz"
    if out_path.exists():
        return sid, "cached", 0.0
    t_start = time.time()
    pl = _PAYLOADS[int(sid)]
    eph = _EPH
    earth_sol = _EARTH
    t = pl["t"]
    ra_obs = pl["ra"]
    dec_obs = pl["dec"]
    xg = pl["xg"]
    e_raw = pl["e_raw"]
    ntr = len(t)
    t0 = pl["t0"]
    r0 = np.array(pl["r0"], float)
    v0 = np.array(pl["v0"], float)

    # Build 19 stacked trajectories
    M = 19
    r0s = np.repeat(r0[:, None], M, axis=1)
    v0s = np.repeat(v0[:, None], M, axis=1)
    for j in range(3):
        r0s[j, 1 + j] += HR
        r0s[j, 4 + j] -= HR
    for j in range(3):
        v0s[j, 7 + j] += HV
        v0s[j, 10 + j] -= HV
    thermal = np.zeros(M)
    thermal[13] = HA
    thermal[14] = -HA
    k_dm = np.zeros(M)
    k_dm[15] = HB
    k_dm[16] = -HB
    gm_scale = np.ones(M)
    gm_scale[17] = 1.0 + HGM
    gm_scale[18] = 1.0 - HGM

    ra, dec, sols, geom = predict_stacked(
        r0s, v0s, t0, t, xg, eph, include_deflection=True,
        k_dm=k_dm, thermal_amp=thermal, gm_scale=gm_scale, return_geom=True)
    p = geom["p"]
    xdot = geom["xdot"]
    D = geom["D"]
    xa = geom["xa"]
    xs_obs = geom["xs_obs"]
    xs_emit = geom["xs_emit"]
    alpha = geom["alpha"]

    dec_rad = np.deg2rad(dec_obs)
    cosd = np.cos(dec_rad)
    # tangent differences relative to nominal column 0, mas
    dra = ((ra - ra[:, [0]] + 180.0) % 360.0 - 180.0) * cosd[:, None] * 3.6e6
    ddec = (dec - dec[:, [0]]) * 3.6e6

    A8 = np.empty((ntr, 2, 8))
    for j in range(3):
        A8[:, 0, j] = (dra[:, 1 + j] - dra[:, 4 + j]) / (2 * HR)
        A8[:, 1, j] = (ddec[:, 1 + j] - ddec[:, 4 + j]) / (2 * HR)
    for j in range(3):
        A8[:, 0, 3 + j] = (dra[:, 7 + j] - dra[:, 10 + j]) / (2 * HV)
        A8[:, 1, 3 + j] = (ddec[:, 7 + j] - ddec[:, 10 + j]) / (2 * HV)
    A8[:, 0, 6] = (dra[:, 13] - dra[:, 14]) / (2 * HA)
    A8[:, 1, 6] = (ddec[:, 13] - ddec[:, 14]) / (2 * HA)

    # sky-plane basis at nominal direction
    ra_r = np.arctan2(p[:, 1], p[:, 0])
    dec_r = np.arcsin(np.clip(p[:, 2], -1, 1))
    east = np.column_stack([-np.sin(ra_r), np.cos(ra_r), np.zeros_like(ra_r)])
    north = np.column_stack([-np.sin(dec_r) * np.cos(ra_r),
                             -np.sin(dec_r) * np.sin(ra_r),
                             np.cos(dec_r)])

    # photocenter: center of light shifts sunward on the sky by ~sin(alpha)/Delta.
    # Sunward direction must be asteroid->Sun at emission (xs_emit - xa), not Gaia->Sun.
    u_sun_ast = xs_emit - xa
    u_sun_ast = u_sun_ast / np.linalg.norm(u_sun_ast, axis=1)[:, None]
    p_perp = u_sun_ast - np.sum(u_sun_ast * p, axis=1)[:, None] * p
    pn = np.linalg.norm(p_perp, axis=1)
    good = pn > 1e-12
    p_perp[good] /= pn[good, None]
    pc_scale = np.sin(alpha) / D * RAD2MAS
    pc = np.column_stack([np.sum(p_perp * east, axis=1), np.sum(p_perp * north, axis=1)]) * pc_scale[:, None]
    A8[:, :, 7] = pc

    # Direct observed-minus-model residual at catalog state (mas); differs from Gaia's
    # pre-projected orbit residual.  Projecting this on A8 gives a linearized orbit refit.
    e_model = np.column_stack([
        ((ra_obs - ra[:, 0] + 180.0) % 360.0 - 180.0) * cosd * 3.6e6,
        (dec_obs - dec[:, 0]) * 3.6e6,
    ])

    # frame rotation columns (mas per rad): p -> p + omega x p
    Jrot = np.empty((ntr, 2, 3))
    for k in range(3):
        w = np.zeros(3); w[k] = 1.0
        dp = np.cross(w[None, :], p)
        # rotation tangent projection; note dp is perpendicular to p
        Jrot[:, 0, k] = np.sum(dp * east, axis=1) * RAD2MAS
        Jrot[:, 1, k] = np.sum(dp * north, axis=1) * RAD2MAS

    # DM response: asteroid direct from stacked trajectories + observer response
    g_ast = np.column_stack([(dra[:, 15] - dra[:, 16]) / (2 * HB),
                             (ddec[:, 15] - ddec[:, 16]) / (2 * HB)])
    # earth response basis at transit reception epochs: shape (6,7,ntr)
    eb = earth_sol.sol(t)  # (42, ntr) for array t
    eb = eb.reshape(6, 7, ntr)
    do_dm = eb[0:3, 0, :].T  # (ntr,3)
    g_obs = observer_sky_shift(p, xdot, D, do_dm)
    g = g_ast + g_obs
    # EMB state shared columns (homogeneous basis cols 1..6)
    A_emb = np.empty((ntr, 2, 6))
    for k in range(6):
        A_emb[:, :, k] = observer_sky_shift(p, xdot, D, eb[0:3, 1 + k, :].T)
    # GM_sun shared column (per fractional GM_sun)
    A_gm = np.column_stack([(dra[:, 17] - dra[:, 18]) / (2 * HGM),
                            (ddec[:, 17] - ddec[:, 18]) / (2 * HGM)])

    # sanity checks
    for name, arr in [("e_raw", e_raw), ("e_model", e_model), ("A8", A8), ("g", g),
                      ("A_gm", A_gm), ("A_emb", A_emb), ("Jrot", Jrot)]:
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite {name} source {sid}")

    np.savez_compressed(
        out_path,
        source_id=np.int64(sid), number_mp=np.int64(pl["number_mp"]),
        t=t, ra=ra_obs, dec=dec_obs, xg=xg,
        S=pl["S"], R=pl["R"], nccd=pl["n"],
        e_raw=e_raw, e_model=e_model, A8=A8, g=g, g_ast=g_ast, g_obs=g_obs,
        A_emb=A_emb, A_gm=A_gm, Jrot=Jrot,
        alpha=alpha, D=D, phase_archive=pl["phase"], p=p, xdot=xdot,
    )
    return sid, "ok", time.time() - t_start


def _init_worker():
    pass


def load_payloads():
    trans = pd.read_parquet("data/sample/transits_qualifying.parquet")
    states = pd.read_parquet("data/sample/states_qualifying.parquet")
    states = states[states["h_state_vector"].notna() & (states["n_observations_fit"] > 0)].copy()
    states = states.sort_values("n_observations_fit", ascending=False).drop_duplicates("source_id")
    state_by = states.set_index("source_id")[["number_mp", "epoch_state_vector", "h_state_vector"]].to_dict("index")
    payloads = {}
    for sid, g in trans.groupby("source_id", sort=False):
        sid = int(sid)
        st = state_by[sid]
        hv = np.array(st["h_state_vector"], dtype=float)
        # convert state epoch TCB->TDB relative
        from dynamics import tcb_to_tdb_rel
        t0 = float(tcb_to_tdb_rel(float(st["epoch_state_vector"])))
        payloads[sid] = dict(
            number_mp=int(st["number_mp"]),
            t0=t0, r0=hv[:3], v0=hv[3:],
            t=g["t"].to_numpy(float),
            ra=g["ra"].to_numpy(float),
            dec=g["dec"].to_numpy(float),
            xg=g[["xg", "yg", "zg"]].to_numpy(float),
            S=g[["Sxx", "Sxy", "Syy"]].to_numpy(float),
            R=g[["Rxx", "Rxy", "Ryy"]].to_numpy(float),
            n=g["n"].to_numpy(int),
            e_raw=np.column_stack([g["ra_res"].to_numpy(float), g["dec_res"].to_numpy(float)]),
            phase=g["phase_mean"].to_numpy(float),
        )
    return payloads


def main():
    global _PAYLOADS, _EPH, _EARTH
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    _PAYLOADS = load_payloads()
    print("payloads", len(_PAYLOADS), flush=True)
    if what == "test":
        _EPH = FastEphemeris("data/ephemeris/de440s.bsp", t0_jd=2455100.0, t1_jd=2459200.0, dt=0.25)
        _EARTH = earth_response_basis(_EPH, t_start=0.0, t_end=3900.0)
        for num in (8544, 2, 3, 433):
            sid = int(next(s for s, p in _PAYLOADS.items() if p["number_mp"] == num))
            tok = time.time()
            res = process_source(sid)
            print(num, sid, res, "wall %.2fs" % (time.time() - tok), flush=True)
        return
    _EPH = FastEphemeris("data/ephemeris/de440s.bsp", t0_jd=2455100.0, t1_jd=2459200.0, dt=0.25)
    _EARTH = earth_response_basis(_EPH, t_start=0.0, t_end=3900.0)
    sids = sorted(_PAYLOADS)
    t0 = time.time()
    nproc = int(os.environ.get("NPROC", "10"))
    ctx = mp.get_context("fork")
    done = 0
    with ctx.Pool(nproc) as pool:
        for sid, status, dt in pool.imap_unordered(process_source, sids, chunksize=4):
            done += 1
            if done % 50 == 0 or done == len(sids):
                print(f"[{done}/{len(sids)}] {time.time()-t0:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
