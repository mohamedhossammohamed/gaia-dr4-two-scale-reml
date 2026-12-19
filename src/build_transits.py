#!/usr/bin/env python3
"""Build transit-averaged tables for the pre-registered qualifying sample.

Ponytail: pandas vectorized aggregation; asserts row/transit/source counts and finite values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from dynamics import tcb_to_tdb_rel

OUT = Path("data/sample")


def main():
    obs = pd.read_parquet(OUT / "observations_qualifying.parquet")
    res = pd.read_parquet(OUT / "orbit_residuals.parquet")
    states = pd.read_parquet(OUT / "states_qualifying.parquet")
    states = states[states["h_state_vector"].notna() & (states["n_observations_fit"] > 0)].copy()
    states = states.sort_values("n_observations_fit", ascending=False).drop_duplicates("source_id")
    assert len(states) == 1846, len(states)
    assert len(obs) == 532632 and len(res) == 532632
    obs = obs.sort_values(["source_id", "transit_id", "epoch"]).reset_index(drop=True)
    res = res.sort_values(["source_id", "transit_id", "epoch"]).reset_index(drop=True)
    # verify residual rows align exactly (same keys in same order)
    same = ((obs["source_id"].values == res["source_id"].values) &
            (obs["transit_id"].values == res["transit_id"].values) &
            (obs["epoch"].values == res["epoch"].values))
    assert same.all(), f"key mismatch rows: {(~same).sum()}"
    obs["ra_orbit_residual"] = res["ra_orbit_residual"].values
    obs["dec_orbit_residual"] = res["dec_orbit_residual"].values
    obs["al_orbit_residual"] = res["al_orbit_residual"].values
    obs["ac_orbit_residual"] = res["ac_orbit_residual"].values

    # wrap-safe RA mean around first row of each transit
    key = obs["source_id"].astype("int64").astype(str) + "_" + obs["transit_id"].astype(str)
    obs["_key"] = key
    obs["ra0"] = obs.groupby("_key", sort=False)["ra"].transform("first")
    obs["ra_unwrapped"] = obs["ra0"] + ((obs["ra"] - obs["ra0"] + 180.0) % 360.0 - 180.0)
    obs["Rxx"] = obs["ra_error_random"] ** 2
    obs["Rxy"] = obs["ra_dec_correlation_random"] * obs["ra_error_random"] * obs["dec_error_random"]
    obs["Ryy"] = obs["dec_error_random"] ** 2
    obs["Sxx"] = obs["ra_error_systematic"] ** 2
    obs["Sxy"] = obs["ra_dec_correlation_systematic"] * obs["ra_error_systematic"] * obs["dec_error_systematic"]
    obs["Syy"] = obs["dec_error_systematic"] ** 2

    g = obs.groupby(["_key", "source_id", "transit_id"], sort=False)
    trans = g.agg(
        n=("epoch", "size"),
        epoch_tcb=("epoch", "mean"),
        ra=("ra_unwrapped", "mean"),
        dec=("dec", "mean"),
        xg_x=("x_gaia", "mean"),
        yg_y=("y_gaia", "mean"),
        zg_z=("z_gaia", "mean"),
        Rxx=("Rxx", "mean"),
        Rxy=("Rxy", "mean"),
        Ryy=("Ryy", "mean"),
        Sxx=("Sxx", "mean"),
        Sxy=("Sxy", "mean"),
        Syy=("Syy", "mean"),
        ra_res=("ra_orbit_residual", "mean"),
        dec_res=("dec_orbit_residual", "mean"),
        phase_mean=("phase_angle", "mean"),
    ).reset_index()
    trans["ra"] = trans["ra"] % 360.0
    trans["t"] = tcb_to_tdb_rel(trans["epoch_tcb"].values)
    trans = trans.rename(columns={"xg_x": "xg", "yg_y": "yg", "zg_z": "zg"})
    trans = trans[["source_id", "transit_id", "n", "epoch_tcb", "t", "ra", "dec",
                   "xg", "yg", "zg", "Rxx", "Rxy", "Ryy", "Sxx", "Sxy", "Syy",
                   "ra_res", "dec_res", "phase_mean"]]
    trans = trans.sort_values(["source_id", "t"]).reset_index(drop=True)
    assert len(trans) == 84398, len(trans)
    assert trans["source_id"].nunique() == 1846
    assert np.isfinite(trans.select_dtypes(float).values).all()
    trans.to_parquet(OUT / "transits_qualifying.parquet", index=False)

    # join states and verify 15-transit/900-day cuts
    st = states[["source_id", "number_mp", "epoch_state_vector", "h_state_vector",
                 "arc_length", "n_observations", "n_observations_fit"]].copy()
    joined = st.merge(trans.groupby("source_id")["t"].agg(["size", "min", "max"]).reset_index(),
                      on="source_id", how="left")
    assert (joined["size"] >= 15).all()
    assert ((joined["max"] - joined["min"]) >= 900).all()
    assert joined["size"].sum() == 84398
    print("transits", len(trans), "sources", joined.shape[0])

    # quick S6.3 raw mean squares at 0.5 mas floor from Gaia orbit residuals
    floor = 0.5
    cxx = trans["Sxx"].values + trans["Rxx"].values / trans["n"].values + floor**2
    cxy = trans["Sxy"].values + trans["Rxy"].values / trans["n"].values
    cyy = trans["Syy"].values + trans["Ryy"].values / trans["n"].values + floor**2
    det = cxx * cyy - cxy**2
    tr = cxx + cyy
    lam_min = 0.5 * (tr - np.sqrt(np.maximum(tr**2 - 4 * det, 0)))
    lam_max = 0.5 * (tr + np.sqrt(np.maximum(tr**2 - 4 * det, 0)))
    # eigenvector for smaller eigenvalue: (cxx - lam, cxy) normalized; handle cxy=0
    theta = 0.5 * np.arctan2(2 * cxy, cyy - cxx)  # direction of major axis? check
    # Use robust eig per transit for validation (84k small 2x2 loop ~0.2s?)
    ev = np.linalg.eigvalsh(np.stack([np.stack([cxx, cxy], axis=1), np.stack([cxy, cyy], axis=1)], axis=2).transpose(0, 2, 1)) if False else None
    C = np.empty((len(trans), 2, 2))
    C[:, 0, 0] = cxx; C[:, 0, 1] = cxy; C[:, 1, 0] = cxy; C[:, 1, 1] = cyy
    w, V = np.linalg.eigh(C)
    e = np.column_stack([trans["ra_res"].values, trans["dec_res"].values])
    # Project residuals onto principal axes via V^T e (columns of V are eigenvectors).
    z = np.einsum("nji,nj->ni", V, e)
    z1 = z[:, 0] ** 2 / w[:, 0]
    z2 = z[:, 1] ** 2 / w[:, 1]
    print("raw S6.3 mean sq precise %.4f imprecise %.4f ratio %.4f" % (z1.mean(), z2.mean(), z2.mean() / z1.mean()))
    print("median eig mas", np.sqrt(np.median(w, axis=0)))
    # write summary
    summary = {
        "n_transits": int(len(trans)),
        "n_sources": int(joined.shape[0]),
        "raw_S63_floor0.5": {"precise": float(z1.mean()), "imprecise": float(z2.mean()),
                              "ratio": float(z2.mean() / z1.mean())},
    }
    json.dump(summary, open(OUT / "transit_table_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
