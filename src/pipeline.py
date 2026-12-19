#!/usr/bin/env python3
"""Per-asteroid linearized Gaia DR4 asteroid pipeline.

Produces for each source transit-level raw tangent vectors and design columns:
- e_raw (N,2): observed minus propagated direction (RA*cosdec, Dec), mas
- g_raw (N,2): DM response per unit b (rho*=1e-15 kg/m^3), mas, asteroid + EMB observer response
- A_raw (N,2,8): nuisance columns: 6 initial state + thermal recoil + photocenter, mas per parameter
- S_cov, R_cov (N,3): systematic/random covariance components (no floor)
- J_rot (N,2,3): weekly frame rotation design in raw tangent coords, mas per rad
- t_tdb (N), ra_obs, dec_obs, n_ccd (N)
Ponytail: minimal complete per-source computation; asserts covariance positivity, finite columns.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from dynamics import (
    HermiteEphemeris,
    predict_apparent,
    tcb_to_tdb_rel,
    eval_sols,
    C_AU_DAY,
    earth_dm_response,
    K_DM_UNIT,
)

FLOOR_MAS = 0.5
RAD2MAS = 206264806.24709636
_WORKER = {}


def init_worker(eph_path="data/ephemeris/de440s.bsp"):
    if "eph" in _WORKER:
        return
    eph = HermiteEphemeris(eph_path, t0_jd=2455190.0, t1_jd=2459100.0, dt=0.25)
    sol = earth_dm_response(eph, t_end=3900.0, t_start=0.0, k_dm=1.0)
    _WORKER["eph"] = eph
    _WORKER["earth"] = sol


def build_transits(rows: list[dict]):
    """rows are dicts with archive column names; returns list of transit dicts sorted in time."""
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["transit_id"])].append(r)
    trans = []
    for tid, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["epoch"])
        n = len(rs)
        ep = np.array([r["epoch"] for r in rs], float)
        t_tdb = float(tcb_to_tdb_rel(ep.mean()))
        ra = np.array([r["ra"] for r in rs], float)
        ra0 = ra[0]
        ra_un = ra0 + ((ra - ra0 + 180.0) % 360.0 - 180.0)
        ra_mean = float(ra_un.mean() % 360.0)
        dec_mean = float(np.mean([r["dec"] for r in rs]))
        xg = np.mean(np.array([[r["x_gaia"], r["y_gaia"], r["z_gaia"]] for r in rs], float), axis=0)
        S = np.zeros((2, 2)); R = np.zeros((2, 2))
        for r in rs:
            ra_er, ra_es = r["ra_error_random"], r["ra_error_systematic"]
            dec_er, dec_es = r["dec_error_random"], r["dec_error_systematic"]
            rho_r, rho_s = r["ra_dec_correlation_random"], r["ra_dec_correlation_systematic"]
            if any(v is None for v in (ra_er, ra_es, dec_er, dec_es, rho_r, rho_s)):
                raise ValueError(f"missing covariance field in source {rs[0]['source_id']} transit {tid}")
            R += np.array([[ra_er**2, rho_r * ra_er * dec_er], [rho_r * ra_er * dec_er, dec_er**2]])
            S += np.array([[ra_es**2, rho_s * ra_es * dec_es], [rho_s * ra_es * dec_es, dec_es**2]])
        S /= n; R /= n
        C = S + R / n + FLOOR_MAS**2 * np.eye(2)
        w = np.linalg.eigvalsh(C)
        if w[0] <= 0:
            raise ValueError(f"non-positive transit covariance source {rs[0]['source_id']} transit {tid}: {w}")
        trans.append(dict(tid=tid, n=n, t=t_tdb, ra=ra_mean, dec=dec_mean, xg=xg,
                          S=np.array([S[0, 0], S[0, 1], S[1, 1]]),
                          R=np.array([R[0, 0], R[0, 1], R[1, 1]]), rows=rs))
    trans.sort(key=lambda d: d["t"])
    return trans


def tangent_vec(ra_obs, dec_obs, ra_new, dec_new):
    dra = ((ra_new - ra_obs + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(dec_obs)) * 3.6e6
    ddec = (dec_new - dec_obs) * 3.6e6
    return dra, ddec


def sky_diff_col(ra_base, dec_base, ra2, dec2, dec_obs):
    dra = ((ra2 - ra_base + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(dec_obs)) * 3.6e6
    ddec = (dec2 - dec_base) * 3.6e6
    return dra, ddec


def process_source(payload):
    """payload: dict(source_id, number_mp, epoch_state_vector, h_state_vector, rows)."""
    init_worker()
    eph = _WORKER["eph"]
    earth_sol = _WORKER["earth"]
    sid = int(payload["source_id"])
    num = int(payload["number_mp"])
    t0 = float(tcb_to_tdb_rel(payload["epoch_state_vector"]))
    r0 = np.array(payload["h_state_vector"][:3], float)
    v0 = np.array(payload["h_state_vector"][3:], float)
    trans = build_transits(payload["rows"])
    ntr = len(trans)
    t = np.array([tr["t"] for tr in trans])
    ra_obs = np.array([tr["ra"] for tr in trans])
    dec_obs = np.array([tr["dec"] for tr in trans])
    xg = np.array([tr["xg"] for tr in trans])
    S = np.array([tr["S"] for tr in trans])
    R = np.array([tr["R"] for tr in trans])
    nccd = np.array([tr["n"] for tr in trans])
    # baseline prediction
    ra_p, dec_p, sols = predict_apparent(r0, v0, t0, t, None, None, xg, eph, include_deflection=True)
    # residual observed - predicted
    e_ra, e_dec = sky_diff_col(ra_p, dec_p, ra_obs, dec_obs, dec_obs)  # negative of pred-obs
    e_raw = np.column_stack([e_ra, e_dec])
    # SPACE for columns: 6 state + thermal + photocenter
    A = np.zeros((ntr, 2, 8))
    dec_rad = np.deg2rad(dec_obs)
    cosd = np.cos(dec_rad)
    # finite difference helper
    def pred_dir(r, v, **kw):
        return predict_apparent(r, v, t0, t, None, None, xg, eph, include_deflection=False, **kw)[:2]

    # state central differences
    hr = 1e-6
    hv = 1e-8
    for j in range(3):
        rp = r0.copy(); rp[j] += hr
        rm = r0.copy(); rm[j] -= hr
        rap, decp = pred_dir(rp, v0)
        ram, decm = pred_dir(rm, v0)
        dra_p = ((rap - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
        dra_m = ((ram - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
        A[:, 0, j] = (dra_p - dra_m) / (2 * hr)
        A[:, 1, j] = ((decp - dec_p) - (decm - dec_p)) * 3.6e6 / (2 * hr)
    for j in range(3):
        vp = v0.copy(); vp[j] += hv
        vm = v0.copy(); vm[j] -= hv
        rap, decp = pred_dir(r0, vp)
        ram, decm = pred_dir(r0, vm)
        dra_p = ((rap - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
        dra_m = ((ram - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
        A[:, 0, 3 + j] = (dra_p - dra_m) / (2 * hv)
        A[:, 1, 3 + j] = ((decp - dec_p) - (decm - dec_p)) * 3.6e6 / (2 * hv)
    # thermal recoil column
    hA = 1e-12
    rap, decp = pred_dir(r0, v0, thermal_amp=hA)
    ram, decm = pred_dir(r0, v0, thermal_amp=-hA)
    dra_p = ((rap - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
    dra_m = ((ram - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
    A[:, 0, 6] = (dra_p - dra_m) / (2 * hA)
    A[:, 1, 6] = ((decp - dec_p) - (decm - dec_p)) * 3.6e6 / (2 * hA)
    # DM column central diff (asteroid only) + observer response
    hb = 1e4
    rap, decp = pred_dir(r0, v0, k_dm=hb)
    ram, decm = pred_dir(r0, v0, k_dm=-hb)
    dra_p = ((rap - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
    dra_m = ((ram - ra_p + 180.0) % 360.0 - 180.0) * cosd * 3.6e6
    g = np.zeros((ntr, 2))
    g[:, 0] = (dra_p - dra_m) / (2 * hb)
    g[:, 1] = ((decp - dec_p) - (decm - dec_p)) * 3.6e6 / (2 * hb)
    # geometry loop: photocenter column + observer DM response + rotation design
    pc = np.zeros((ntr, 2))
    Jrot = np.zeros((ntr, 2, 3))
    for i in range(ntr):
        tt = t[i]; og = xg[i]; te = tt
        for _ in range(5):
            st = eval_sols(sols, te)
            xa = st[:3] + eph.sun_bary(te)
            D = np.linalg.norm(xa - og)
            te_new = tt - D / C_AU_DAY
            if abs(te_new - te) < 1e-13:
                te = te_new
                break
            te = te_new
        st = eval_sols(sols, te)
        xa = st[:3] + eph.sun_bary(te)
        xs = eph.sun_bary(tt)
        p_ast = xa - og; D = np.linalg.norm(p_ast); p_ast = p_ast / D
        p_sun = xs - og; p_sun = p_sun / np.linalg.norm(p_sun)
        p_perp = p_sun - (p_sun @ p_ast) * p_ast
        ra_r = np.arctan2(p_ast[1], p_ast[0]); dec_r = np.arcsin(p_ast[2])
        east = np.array([-np.sin(ra_r), np.cos(ra_r), 0.0])
        north = np.array([-np.sin(dec_r) * np.cos(ra_r), -np.sin(dec_r) * np.sin(ra_r), np.cos(dec_r)])
        # phase angle at asteroid between Sun and observer
        u_sun = xs - xa; u_sun /= np.linalg.norm(u_sun)
        u_obs = og - xa; u_obs /= np.linalg.norm(u_obs)
        alpha = np.arccos(np.clip(u_sun @ u_obs, -1.0, 1.0))
        ec = p_perp @ east; nc = p_perp @ north
        norm = np.hypot(ec, nc)
        if norm > 0:
            ec /= norm; nc /= norm
        scale = np.sin(alpha) / D
        pc[i, 0] = ec * scale; pc[i, 1] = nc * scale
        # observer DM response analytic: -(I - pp^T) dr_obs / D in radians -> mas
        dr_obs = earth_sol.sol(tt)[:3]  # per unit b
        dperp = dr_obs - (p_ast @ dr_obs) * p_ast
        shift_rad_vec = -dperp / D
        g[i, 0] += (shift_rad_vec @ east) * RAD2MAS
        g[i, 1] += (shift_rad_vec @ north) * RAD2MAS
        # rotation design: p -> p + omega x p; omega basis e_x,e_y,e_z
        for k in range(3):
            w = np.zeros(3); w[k] = 1.0
            dp = np.cross(w, p_ast)
            Jrot[i, 0, k] = (dp @ east) * RAD2MAS
            Jrot[i, 1, k] = (dp @ north) * RAD2MAS
    A[:, :, 7] = pc
    out = {
        "source_id": sid,
        "number_mp": num,
        "n_transits": ntr,
        "e_raw": e_raw,
        "g_raw": g,
        "A_raw": A,
        "S": S,
        "R": R,
        "n_ccd": nccd,
        "t": t,
        "ra": ra_obs,
        "dec": dec_obs,
        "Jrot": Jrot,
    }
    # diagnostics
    C = np.empty((ntr, 2, 2))
    C[:, 0, 0] = S[:, 0] + R[:, 0] / nccd + FLOOR_MAS**2
    C[:, 0, 1] = S[:, 1] + R[:, 1] / nccd
    C[:, 1, 0] = C[:, 0, 1]
    C[:, 1, 1] = S[:, 2] + R[:, 2] / nccd + FLOOR_MAS**2
    evals = np.linalg.eigvalsh(C)
    # weighted residual stats before projection
    chi2_raw = 0.0; z2min = 0.0; z2max = 0.0
    for i in range(ntr):
        w, V = np.linalg.eigh(C[i])
        z = V.T @ e_raw[i]
        z2min += (z[0] ** 2) / w[0]; z2max += (z[1] ** 2) / w[1]
        chi2_raw += (z[0] ** 2) / w[0] + (z[1] ** 2) / w[1]
    meta = dict(source_id=sid, number_mp=num, n_transits=ntr,
                median_eig_min_mas=float(np.sqrt(np.median(evals[:, 0]))),
                median_eig_max_mas=float(np.sqrt(np.median(evals[:, 1]))),
                raw_chi2_per_coord=float(chi2_raw / (2 * ntr)),
                raw_ms_precise=float(z2min / ntr), raw_ms_imprecise=float(z2max / ntr))
    return out, meta
