#!/usr/bin/env python3
"""Vectorized multi-trajectory dynamics for Gaia DR4 asteroid pipeline.

Ponytail: one DOP853 integration carries nominal + central-difference state columns + thermal + DM
trajectories simultaneously, sharing planet ephemeris evaluation. Stdlib + numpy/scipy/erfa.
"""
from __future__ import annotations

import erfa
import numpy as np
from scipy.integrate import solve_ivp

from dynamics import (
    C_AU_DAY, GM, GM_SUN, JD_OFFSET, K_DM_UNIT, HermiteEphemeris,
)

BODIES = ("mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")


class FastEphemeris:
    def __init__(self, path: str, t0_jd: float = 2456500.0, t1_jd: float = 2459000.0, dt: float = 0.25):
        eph = HermiteEphemeris(path, t0_jd, t1_jd, dt)
        self.t0 = eph.t0
        self.dt = eph.dt
        self.sun = eph.sun  # (nseg,3,4)
        self.emb = eph.emb
        self.planet = np.stack([eph.planets[b] for b in BODIES], axis=0)  # (10,nseg,3,4)
        self.gm = np.array([GM[b] for b in BODIES])
        self.nseg = self.sun.shape[0]

    def _idx_s(self, t):
        idx = np.floor((t - self.t0) / self.dt).astype(int)
        idx = np.clip(idx, 0, self.nseg - 1)
        s = (t - (self.t0 + idx * self.dt)) / self.dt
        return idx, s

    def planet_positions(self, t: float) -> np.ndarray:
        """Return (10,3) heliocentric planet positions at scalar t."""
        idx, s = self._idx_s(t)
        c = self.planet[:, idx]  # (10,3,4)
        return ((c[:, :, 3] * s + c[:, :, 2]) * s + c[:, :, 1]) * s + c[:, :, 0]

    def sun_bary(self, t):
        """Barycentric Sun position at scalar or 1-D array t; returns (3,) or (3,n)."""
        ta = np.asarray(t, dtype=float)
        idx, s = self._idx_s(ta)
        c = self.sun[idx]  # (n,3,4) or (3,4)
        if ta.ndim == 0:
            return ((c[:, 3] * s + c[:, 2]) * s + c[:, 1]) * s + c[:, 0]
        return (((c[..., 3] * s[:, None] + c[..., 2]) * s[:, None] + c[..., 1]) * s[:, None] + c[..., 0]).T

    def emb_pos(self, t: float) -> np.ndarray:
        idx, s = self._idx_s(t)
        c = self.emb[idx]
        return ((c[:, 3] * s + c[:, 2]) * s + c[:, 1]) * s + c[:, 0]

    def sun_bary_vel(self, t):
        """Barycentric Sun velocity at scalar or 1-D array t; returns (3,) or (3,n) au/day."""
        ta = np.asarray(t, dtype=float)
        idx, s = self._idx_s(ta)
        c = self.sun[idx]
        if ta.ndim == 0:
            return ((3.0 * c[:, 3] * s + 2.0 * c[:, 2]) * s + c[:, 1]) / self.dt
        return (((3.0 * c[..., 3] * s[:, None] + 2.0 * c[..., 2]) * s[:, None] + c[..., 1]) / self.dt).T


def accel_stacked(r: np.ndarray, v: np.ndarray, t: float, eph: FastEphemeris,
                  k_dm=None, thermal_amp=None, gm_scale=None) -> np.ndarray:
    """Acceleration for M stacked trajectories: r,v shape (3,M)."""
    r2 = np.sum(r * r, axis=0)
    rn = np.sqrt(r2)
    gm_sun = GM_SUN if gm_scale is None else GM_SUN * np.asarray(gm_scale, dtype=float)
    a = -(gm_sun * r) / (r2 * rn)[None, :]
    if k_dm is not None:
        a = a - K_DM_UNIT * np.asarray(k_dm, dtype=float)[None, :] * r
    if thermal_amp is not None:
        ta = np.asarray(thermal_amp, dtype=float)
        rdotv = np.sum(r * v, axis=0)
        tvec = v - (rdotv / r2)[None, :] * r
        tn = np.sqrt(np.sum(tvec * tvec, axis=0))
        good = tn > 0
        if np.any(good):
            a = a + (ta[None, :] / r2[None, :]) * (tvec / np.where(good, tn, 1.0)[None, :]) * good[None, :]
    # Solar Schwarzschild 1PN
    v2 = np.sum(v * v, axis=0)
    rdotv = np.sum(r * v, axis=0)
    a = a + (gm_sun / (C_AU_DAY**2 * r2 * rn))[None, :] * (
        (4.0 * gm_sun / rn - v2)[None, :] * r + 4.0 * rdotv[None, :] * v)
    pp = eph.planet_positions(t)  # (10,3)
    for j in range(pp.shape[0]):
        rp = pp[j][:, None]
        d = rp - r
        d2 = np.sum(d * d, axis=0)
        dn = np.sqrt(d2)
        rp2 = np.dot(rp[:, 0], rp[:, 0])
        rpn = np.sqrt(rp2)
        a = a + eph.gm[j] * (d / (d2 * dn)[None, :] - rp / (rp2 * rpn))
    return a


def propagate_stacked(r0: np.ndarray, v0: np.ndarray, t0: float, tmin: float, tmax: float,
                      eph: FastEphemeris, rtol=1e-12, atol=1e-14,
                      k_dm=None, thermal_amp=None, gm_scale=None):
    """Integrate M stacked trajectories from common t0 to cover [tmin,tmax]. Returns list of (lo,hi,sol)."""
    y0 = np.vstack([r0, v0]).ravel()  # (6M,)
    if k_dm is not None:
        k_dm = np.broadcast_to(np.asarray(k_dm, dtype=float), (r0.shape[1],))
    if thermal_amp is not None:
        thermal_amp = np.broadcast_to(np.asarray(thermal_amp, dtype=float), (r0.shape[1],))
    if gm_scale is not None:
        gm_scale = np.broadcast_to(np.asarray(gm_scale, dtype=float), (r0.shape[1],))

    M = r0.shape[1]

    def rhs(t, y):
        yy = y.reshape(6, M)
        a = accel_stacked(yy[:3], yy[3:], t, eph, k_dm=k_dm, thermal_amp=thermal_amp, gm_scale=gm_scale)
        return np.vstack([yy[3:], a]).ravel()

    sols = []
    if tmax > t0:
        s = solve_ivp(rhs, (t0, tmax), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        if not s.success:
            raise RuntimeError(s.message)
        sols.append((t0, tmax, s))
    if tmin < t0:
        s = solve_ivp(rhs, (t0, tmin), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        if not s.success:
            raise RuntimeError(s.message)
        sols.append((tmin, t0, s))
    return sols


def _eval_dense_seg(sol, tarr, M):
    """Evaluate stacked dense solution for one time per trajectory column.

    tarr may be scalar (common time across M) or shape (M,) with per-column times.
    Returns shape (6,M).
    """
    if np.ndim(tarr) == 0:
        return sol.sol(float(tarr)).reshape(6, M)
    arr = sol.sol(np.asarray(tarr, dtype=float))  # (6M, M)
    # y was flattened from (6,M): component c, trajectory m sits at row c*M + m
    rows = (np.arange(6)[:, None] * M + np.arange(M)[None, :])
    cols = np.arange(M)[None, :]
    return arr[rows, cols]


def eval_stacked_array(sols, tarr, M):
    """Select dense segment containing mean(tarr) and evaluate per-column times."""
    tm = float(np.mean(tarr))
    for lo, hi, s in sols:
        if lo - 1e-9 <= tm <= hi + 1e-9:
            return _eval_dense_seg(s, tarr, M)
    raise ValueError("times outside range")


def predict_stacked(r0: np.ndarray, v0: np.ndarray, t0: float, t_obs: np.ndarray,
                    xg: np.ndarray, eph: FastEphemeris, include_deflection=True,
                    k_dm=None, thermal_amp=None, gm_scale=None, return_geom=False):
    """Predict RA/Dec for M stacked trajectories at transit times.

    r0,v0: (3,M); t_obs: (ntr,); xg: (ntr,3) barycentric Gaia positions.
    Returns ra, dec (ntr,M) deg, sols; optionally geometry dict for nominal column 0.
    """
    t_obs = np.asarray(t_obs, float)
    ntr = len(t_obs)
    M = r0.shape[1]
    tmin = min(t0, t_obs.min() - 0.5)
    tmax = max(t0, t_obs.max() + 0.5)
    sols = propagate_stacked(r0, v0, t0, tmin, tmax, eph, k_dm=k_dm,
                             thermal_amp=thermal_amp, gm_scale=gm_scale)
    ra = np.empty((ntr, M))
    dec = np.empty((ntr, M))
    if return_geom:
        geom = {k: np.empty((ntr, 3)) for k in ("p", "xa", "xdot", "xs_emit", "xs_obs")}
        geom["D"] = np.empty(ntr)
        geom["te"] = np.empty(ntr)
        geom["alpha"] = np.empty(ntr)
    for i in range(ntr):
        t = t_obs[i]
        og = xg[i]
        te = np.full(M, t)
        for _ in range(6):
            st = eval_stacked_array(sols, te, M)
            sun_e = eph.sun_bary(te)  # (3,M)
            xa = st[:3] + sun_e
            d = xa - og[:, None]
            D = np.sqrt(np.sum(d * d, axis=0))
            te_new = t - D / C_AU_DAY
            if np.max(np.abs(te_new - te)) < 1e-13:
                te = te_new
                break
            te = te_new
        st = eval_stacked_array(sols, te, M)
        sun_e = eph.sun_bary(te)
        xa = st[:3] + sun_e
        d = xa - og[:, None]
        D = np.sqrt(np.sum(d * d, axis=0))
        p = d / D[None, :]
        if return_geom:
            geom["te"][i] = te[0]
            geom["D"][i] = D[0]
            geom["p"][i] = p[:, 0]
            geom["xa"][i] = xa[:, 0]
            geom["xdot"][i] = st[3:6, 0] + eph.sun_bary_vel(float(te[0]))
            geom["xs_emit"][i] = sun_e[:, 0]
            geom["xs_obs"][i] = eph.sun_bary(t)
            u_sun = sun_e[:, 0] - xa[:, 0]
            u_obs = og - xa[:, 0]
            u_sun = u_sun / np.linalg.norm(u_sun)
            u_obs = u_obs / np.linalg.norm(u_obs)
            geom["alpha"][i] = np.arccos(np.clip(u_sun @ u_obs, -1.0, 1.0))
        if include_deflection:
            xs = eph.sun_bary(t)  # (3,)
            evec = og - xs
            em = np.sqrt(evec @ evec)
            ehat = evec / em
            q = xa - sun_e
            q = q / np.sqrt(np.sum(q * q, axis=0))[None, :]
            for m in range(M):
                p[:, m] = erfa.ld(1.0, p[:, m], q[:, m], ehat, em, 1e-6)
        ra[i] = np.degrees(np.arctan2(p[1], p[0])) % 360.0
        dec[i] = np.degrees(np.arcsin(p[2]))
    if return_geom:
        return ra, dec, sols, geom
    return ra, dec, sols


def earth_response_basis(eph: FastEphemeris, t_end=3900.0, t_start=0.0, rtol=1e-11, atol=1e-15):
    """Solve linearized EMB dynamics for DM forcing and for 6 initial-condition basis responses.

    Returns dense sol for 9 stacked trajectories? Simpler: integrate 7 trajectories with different
    forcings/ICs in one system linearly. Here return function response(t) -> (3,) per unit b and (3,3)+(3,3)
    for IC basis at t_start. Used later for DM observer response and shared EMB nuisance columns.
    """
    # Linear system d[dr,dv]/dt = [dv, J(t) dr + f(t)]; stack 7 columns:
    # col0: DM particular (f=-K_DM_UNIT*emb_pos), IC 0
    # cols 1-3: IC dr=e_j, dv=0
    # cols 4-6: IC dr=0, dv=e_j
    def jac(t):
        rr = eph.emb_pos(t)
        d = -rr
        d2 = d @ d; dn = np.sqrt(d2)
        J = GM_SUN * (-np.eye(3) / (d2 * dn) + 3.0 * np.outer(d, d) / (d2 * d2 * dn))
        pp = eph.planet_positions(t)
        for j in range(pp.shape[0]):
            if BODIES[j] in ("earth", "moon"):
                continue
            dp = pp[j] - rr
            p2 = dp @ dp; pn = np.sqrt(p2)
            J += eph.gm[j] * (-np.eye(3) / (p2 * pn) + 3.0 * np.outer(dp, dp) / (p2 * p2 * pn))
        return J, rr

    def rhs(t, y):
        # y shape (42,) -> 6 rows x 7 cols
        yy = y.reshape(6, 7)
        dr = yy[:3]; dv = yy[3:]
        J, rr = jac(t)
        a = J @ dr
        a[:, 0] += -K_DM_UNIT * rr
        return np.vstack([dv, a]).ravel()

    y0 = np.zeros((6, 7))
    y0[0:3, 1:4] = np.eye(3)
    y0[3:6, 4:7] = np.eye(3)
    sol = solve_ivp(rhs, (t_start, t_end), y0.ravel(), method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol
