#!/usr/bin/env python3
"""Minimal solar-system propagation for Gaia DR4 asteroid tests (Ponytail: stdlib + numpy/scipy + jplephem)."""
from __future__ import annotations

import numpy as np
import erfa
from scipy.integrate import solve_ivp

AU_KM = 149597870.7
DAY_S = 86400.0
C_AU_DAY = 299792.458 * DAY_S / AU_KM  # speed of light, au/day
JD_OFFSET = 2455197.5  # J2010.0 TCB; archive epochs are days since this
K_DM_UNIT = 2.086e-15  # au/day^2 per au per unit b (rho = 1e-15 kg/m^3); see probe
GM_SUN = 2.959122082855911e-4  # au^3/day^2
# JPL DE440 GM values in km^3/s^2 -> au^3/day^2
KM3S2_TO_AU3D2 = DAY_S**2 / AU_KM**3
GM_KM3S2 = {
    "mercury": 22031.868551,
    "venus": 324858.592,
    "earth": 398600.435507,
    "moon": 4902.800118,
    "mars": 42828.375816,
    "jupiter": 126712764.1,
    "saturn": 37940584.8418,
    "uranus": 5794556.4,
    "neptune": 6836527.10058,
    "pluto": 975.5,
}
GM = {k: v * KM3S2_TO_AU3D2 for k, v in GM_KM3S2.items()}


class HermiteEphemeris:
    """Uniform-grid cubic Hermite ephemeris from a JPL SPK file."""

    def __init__(self, path: str, t0_jd: float = 2457000.0, t1_jd: float = 2459000.0, dt: float = 0.25):
        from jplephem.spk import SPK

        self.spk = SPK.open(path)
        self.t0 = t0_jd - JD_OFFSET  # internal grid uses archive epoch days since J2010.0
        self.dt = dt
        self.n = int(np.ceil((t1_jd - t0_jd) / dt)) + 1
        self.grid_jd = t0_jd + dt * np.arange(self.n)
        # segment map (center,target) -> segment
        segs = {(s.center, s.target): s for s in self.spk.segments}

        def pos_vel(center_target):
            seg = segs[center_target]
            p, v = seg.compute_and_differentiate(self.grid_jd)
            # jplephem returns pos (3,n), vel (3,n) in km, km/day
            p = np.asarray(p) / AU_KM
            v = np.asarray(v) / AU_KM
            # Hermite coefficients: p(s)=h00*p0+h10*dt*v0+h01*p1+h11*dt*v1, s in [0,1]
            p0 = p[:, :-1]
            p1 = p[:, 1:]
            m0 = v[:, :-1] * dt
            m1 = v[:, 1:] * dt
            c0 = p0
            c1 = m0
            c2 = 3.0 * (p1 - p0) - 2.0 * m0 - m1
            c3 = 2.0 * (p0 - p1) + m0 + m1
            # store (n-1, 3, 4)
            return np.stack([c0.T, c1.T, c2.T, c3.T], axis=2)

        # Heliocentric planets: SPK body barycenter minus Sun (0,10)
        sun = pos_vel((0, 10))
        self.sun = sun
        planets = {}
        for name, target in [
            ("mercury", (0, 1)),
            ("venus", (0, 2)),
            ("earth_bary", (0, 3)),
            ("mars", (0, 4)),
            ("jupiter", (0, 5)),
            ("saturn", (0, 6)),
            ("uranus", (0, 7)),
            ("neptune", (0, 8)),
            ("pluto", (0, 9)),
        ]:
            planets[name] = pos_vel(target)
        earth_rel = pos_vel((3, 399))
        moon_rel = pos_vel((3, 301))
        # heliocentric Earth and Moon: bary-earth + rel - sun
        self.planets = {}
        for name in ["mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"]:
            self.planets[name] = planets[name] - sun
        self.planets["earth"] = planets["earth_bary"] + earth_rel - sun
        self.planets["moon"] = planets["earth_bary"] + moon_rel - sun
        self.emb = planets["earth_bary"] - sun
        # barycentric Sun with same coeffs

    @staticmethod
    def _eval_one(coeff: np.ndarray, t: float, t0: float, dt: float) -> np.ndarray:
        idx = int((t - t0) / dt)
        if idx < 0:
            idx = 0
        elif idx >= coeff.shape[0]:
            idx = coeff.shape[0] - 1
        s = (t - (t0 + idx * dt)) / dt
        c = coeff[idx]  # (3,4)
        return ((c[:, 3] * s + c[:, 2]) * s + c[:, 1]) * s + c[:, 0]

    @staticmethod
    def _eval_one_vel(coeff: np.ndarray, t: float, t0: float, dt: float) -> np.ndarray:
        idx = int((t - t0) / dt)
        if idx < 0:
            idx = 0
        elif idx >= coeff.shape[0]:
            idx = coeff.shape[0] - 1
        s = (t - (t0 + idx * dt)) / dt
        c = coeff[idx]  # (3,4)
        return ((3.0 * c[:, 3] * s + 2.0 * c[:, 2]) * s + c[:, 1]) / dt

    def sun_bary(self, t: float) -> np.ndarray:
        return self._eval_one(self.sun, t, self.t0, self.dt)

    def planet_positions(self, t: float) -> dict[str, np.ndarray]:
        return {k: self._eval_one(v, t, self.t0, self.dt) for k, v in self.planets.items()}

    def emb_pos(self, t: float) -> np.ndarray:
        return self._eval_one(self.emb, t, self.t0, self.dt)

    def emb_vel(self, t: float) -> np.ndarray:
        return self._eval_one_vel(self.emb, t, self.t0, self.dt)


def accel_helio(r: np.ndarray, v: np.ndarray, t: float, eph: HermiteEphemeris, body_list=("mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"), include_gr=True, k_dm=0.0, thermal_amp=0.0) -> np.ndarray:
    """Heliocentric acceleration of massless asteroid (au/day^2).

    k_dm: coefficient b multiplying rho*=1e-15 kg/m^3 uniform density (a_DM=-K_DM_UNIT*k_dm*r).
    thermal_amp: transverse Yarkovsky acceleration amplitude in au/day^2 at 1 au.
    """
    r2 = r @ r
    rn = np.sqrt(r2)
    a = -GM_SUN * r / (r2 * rn)
    if k_dm:
        a -= K_DM_UNIT * k_dm * r
    if thermal_amp:
        rdotv = r @ v
        tvec = v - (rdotv / r2) * r
        tn = np.sqrt(tvec @ tvec)
        if tn > 0:
            a += thermal_amp * (1.0 / r2) * (tvec / tn)
    if include_gr:
        # Solar Schwarzschild acceleration in isotropic coords (1PN)
        v2 = v @ v
        rdotv = r @ v
        a += (GM_SUN / (C_AU_DAY**2 * r2 * rn)) * ((4.0 * GM_SUN / rn - v2) * r + 4.0 * rdotv * v)
    if body_list:
        pp = eph.planet_positions(t)
        for name in body_list:
            rp = pp[name]
            d = rp - r
            d2 = d @ d
            dn = np.sqrt(d2)
            rp2 = rp @ rp
            rpn = np.sqrt(rp2)
            a += GM[name] * (d / (d2 * dn) - rp / (rp2 * rpn))
    return a


def propagate_state(r0: np.ndarray, v0: np.ndarray, t0: float, t_eval: np.ndarray, eph: HermiteEphemeris, rtol=1e-12, atol=1e-14, include_gr=True, body_list=("mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto"), t_extra_end=None, k_dm=0.0, thermal_amp=0.0):
    """Propagate from t0 to all t_eval (days, arbitrary order within [min,max]); densifies via solve_ivp dense output."""
    t_eval = np.asarray(t_eval, dtype=float)
    tmin = min(t0, t_eval.min()) if t_extra_end is None else min(t0, t_eval.min())
    tmax = max(t0, t_eval.max()) if t_extra_end is None else max(t0, t_eval.max(), t_extra_end)
    y0 = np.concatenate([r0, v0])

    def rhs(t, y):
        return np.concatenate([y[3:], accel_helio(y[:3], y[3:], t, eph, body_list=body_list, include_gr=include_gr, k_dm=k_dm, thermal_amp=thermal_amp)])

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


def eval_sols(sols, t: float):
    for lo, hi, s in sols:
        if lo - 1e-9 <= t <= hi + 1e-9:
            return s.sol(t)
    raise ValueError(f"t={t} outside propagated range")


def tcb_to_tdb_rel(epoch_tcb_days):
    """Convert archive epoch (days since J2010.0 TCB) to TDB days relative to JD_REF_TDB=2455197.5."""
    import erfa
    e = np.asarray(epoch_tcb_days, dtype=float)
    a, b = erfa.tcbtdb(2455197.5 + 0.0 * e, e)
    return (a - 2455197.5) + b


def predict_apparent(r0, v0, t0, t_obs, ra_obs, dec_obs, x_gaia, eph, include_deflection=True, k_dm=0.0, thermal_amp=0.0, extra_obs=None):
    """Predict sky direction at observation times t_obs (TDB days rel JD_REF_TDB), with light time and solar deflection.
    r0,v0 heliocentric ICRF au, au/day. x_gaia barycentric ICRF au (n,3). If include_deflection=True, apply finite-distance solar deflection.
    extra_obs: optional (n,3) displacement added to observer barycentric position (e.g. Earth DM response)."""
    t_obs = np.asarray(t_obs, float)
    t_prop = np.concatenate([t_obs, [t_obs.min() - 0.2, t_obs.max() + 0.2]])
    sols = propagate_state(r0, v0, t0, t_prop, eph, k_dm=k_dm, thermal_amp=thermal_amp)
    n = len(t_obs)
    ra_p = np.empty(n)
    dec_p = np.empty(n)
    for i, t in enumerate(t_obs):
        og = x_gaia[i] + (extra_obs[i] if extra_obs is not None else 0.0)
        te = t
        for _ in range(6):
            st = eval_sols(sols, te)
            x_ast_bary = st[:3] + eph.sun_bary(te)
            d = x_ast_bary - og
            D = np.sqrt(d @ d)
            te_new = t - D / C_AU_DAY
            if abs(te_new - te) < 1e-13:
                te = te_new
                break
            te = te_new
        st = eval_sols(sols, te)
        x_ast_bary = st[:3] + eph.sun_bary(te)
        d = x_ast_bary - og
        D = np.sqrt(d @ d)
        p = d / D
        if include_deflection:
            xs = eph.sun_bary(t)
            e = og - xs
            em = np.sqrt(e @ e)
            e = e / em
            x_sun_e = eph.sun_bary(te)
            q = x_ast_bary - x_sun_e
            q = q / np.sqrt(q @ q)
            p = erfa.ld(1.0, p, q, e, em, 1e-6)
        ra_p[i] = np.degrees(np.arctan2(p[1], p[0])) % 360.0
        dec_p[i] = np.degrees(np.arcsin(p[2]))
    return ra_p, dec_p, sols


def earth_dm_response(eph: HermiteEphemeris, t_end: float = 3900.0, t_start: float = 0.0, k_dm: float = 1.0, rtol=1e-11, atol=1e-14):
    """Linearized displacement (au) of the Earth-Moon barycenter under uniform-density acceleration per unit k_dm.
    Returns solve_ivp dense solution valid on [t_start, t_end] with IC delta r=delta v=0 at t_start.
    Forcing: a_DM = -K_DM_UNIT*k_dm*r_emb(t). Includes solar + planetary gravity-gradient tides."""
    # Planets acting as perturbers; EMB self-gravity excluded (earth, moon not separate)
    perturbers = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")

    def rhs(t, y):
        rr = eph.emb_pos(t)
        dr = y[:3]; dv = y[3:]
        # gravity gradient: Sun at origin (d = -rr) + perturbers
        d = -rr
        d2 = d @ d; dn = np.sqrt(d2)
        J = GM_SUN * (-np.eye(3) / (d2 * dn) + 3.0 * np.outer(d, d) / (d2 * d2 * dn))
        pp = eph.planet_positions(t)
        for name in perturbers:
            dp = pp[name] - rr
            p2 = dp @ dp; pn = np.sqrt(p2)
            J += GM[name] * (-np.eye(3) / (p2 * pn) + 3.0 * np.outer(dp, dp) / (p2 * p2 * pn))
        a = J @ dr - K_DM_UNIT * k_dm * rr
        return np.concatenate([dv, a])

    y0 = np.zeros(6)
    sol = solve_ivp(rhs, (t_start, t_end), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol
