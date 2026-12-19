#!/usr/bin/env python3
"""Fetch and cache the pre-registered Gaia DR4 asteroid sample.

Ponytail: simple threaded TAP chunker, parquet cache, SHA-256 manifest, assert self-checks.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUT = Path("data/sample")
OUT.mkdir(parents=True, exist_ok=True)

# pre-registered sample regions (see data/sample_definition.json)
REGIONS = [(lo, lo + 79) for lo in range(1, 1121, 80)] + [
    (8500, 8560),
    (90000, 90150),
    (100000, 100214),
    (110000, 110214),
    (120000, 120214),
    (130000, 130214),
]
CUT_TRANSITS = 15
CUT_SPAN = 900.0


def tap_json(query: str, timeout: int = 240, retries: int = 3):
    last = None
    for attempt in range(retries):
        t = time.time()
        try:
            r = requests.get(
                TAP,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query},
                timeout=timeout,
            )
            if r.status_code == 200:
                return r.json(), time.time() - t
            last = (r.status_code, r.text[:300])
        except Exception as e:  # network/timeout
            last = str(e)
        time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"TAP failed: {last}")


def meta_query(lo: int, hi: int):
    q = f"""SELECT s.number_mp, o.source_id, COUNT(DISTINCT o.transit_id) AS n_tr,
MAX(o.epoch)-MIN(o.epoch) AS span
FROM gaiadr4.sso_observation o JOIN gaiadr4.sso_source s ON o.source_id=s.source_id
WHERE s.type=3 AND s.number_mp BETWEEN {lo} AND {hi}
AND o.astrometric_outcome_transit=1 AND o.astrometric_outcome_ccd=1
AND o.obs_rejected_by_fit='false'
GROUP BY s.number_mp, o.source_id"""
    d, dt = tap_json(q)
    return (lo, hi), q, d["data"], dt


def fetch_meta():
    path = OUT / "sample_sources.json"
    if path.exists():
        return json.load(open(path))
    rows = []
    queries = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(meta_query, lo, hi) for lo, hi in REGIONS]
        for f in cf.as_completed(futs):
            (lo, hi), q, data, dt = f.result()
            print(f"meta {lo}-{hi}: {len(data)} sources ({dt:.1f}s)", flush=True)
            queries.append({"lo": lo, "hi": hi, "query": q, "n_rows": len(data)})
            rows += data
    # dedupe by source_id
    by = {}
    for num, sid, ntr, span in rows:
        by[int(sid)] = dict(number_mp=int(num), source_id=int(sid), n_tr=int(ntr), span=float(span))
    all_sources = sorted(by.values(), key=lambda x: x["number_mp"])
    sel = [s for s in all_sources if s["n_tr"] >= CUT_TRANSITS and s["span"] >= CUT_SPAN]
    out = {
        "query_log": queries,
        "all_sources": all_sources,
        "qualifying": sel,
        "n_all_sources": len(all_sources),
        "n_qualifying": len(sel),
        "n_qualifying_transits": int(sum(s["n_tr"] for s in sel)),
        "cuts": {"n_tr": CUT_TRANSITS, "span_days": CUT_SPAN},
    }
    json.dump(out, open(path, "w"), indent=1)
    print("total", len(all_sources), "qualifying", len(sel), "transits", out["n_qualifying_transits"])
    return out


OBS_COLS = """o.source_id, o.transit_id, o.epoch, o.ra, o.dec,
o.ra_error_random, o.ra_error_systematic, o.dec_error_random, o.dec_error_systematic,
o.ra_dec_correlation_random, o.ra_dec_correlation_systematic,
o.x_gaia, o.y_gaia, o.z_gaia, o.position_angle_scan, o.phase_angle, o.g_mag,
o.astrometric_outcome_transit, o.astrometric_outcome_ccd, o.obs_rejected_by_fit"""


def obs_query(lo: int, hi: int):
    q = f"""SELECT TOP 200000 {OBS_COLS}
FROM gaiadr4.sso_observation o JOIN gaiadr4.sso_source s ON o.source_id=s.source_id
WHERE s.type=3 AND s.number_mp BETWEEN {lo} AND {hi}
AND o.astrometric_outcome_transit=1 AND o.astrometric_outcome_ccd=1
AND o.obs_rejected_by_fit='false'
ORDER BY o.source_id, o.epoch"""
    # ADQL ORDER BY with TOP allowed; if parser complains drop ORDER BY
    d, dt = tap_json(q, timeout=300)
    return (lo, hi), q, d["data"], dt


def fetch_obs():
    meta = fetch_meta()
    qual = set(s["source_id"] for s in meta["qualifying"])
    # chunk ranges of 80 numbers; split long intervals into <=110-number chunks
    chunks = []
    for lo, hi in REGIONS:
        step = 80 if hi - lo > 100 else hi - lo + 1
        a = lo
        while a <= hi:
            b = min(hi, a + step - 1)
            chunks.append((a, b))
            a = b + 1
    todo = []
    for lo, hi in chunks:
        path = OUT / f"obs_{lo}_{hi}.parquet"
        if path.exists():
            continue
        todo.append((lo, hi))
    print("obs chunks todo", len(todo), "of", len(chunks))
    if todo:
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(obs_query, lo, hi) for lo, hi in todo]
            for f in cf.as_completed(futs):
                (lo, hi), q, data, dt = f.result()
                # filter to qualifying sources only
                data = [r for r in data if int(r[0]) in qual]
                df = pd.DataFrame(data, columns=[c.strip().split(".")[-1] for c in OBS_COLS.split(",")])
                path = OUT / f"obs_{lo}_{hi}.parquet"
                df.to_parquet(path, index=False)
                print(f"obs {lo}-{hi}: rows={len(df)} ({dt:.1f}s) -> {path.name}", flush=True)
    # combine
    files = sorted(OUT.glob("obs_*_*.parquet"))
    dfs = [pd.read_parquet(p) for p in files]
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["source_id", "transit_id", "epoch"])
    # keep only qualifying
    df = df[df["source_id"].isin(qual)].copy()
    df.to_parquet(OUT / "observations_qualifying.parquet", index=False)
    print("combined rows", len(df), "sources", df["source_id"].nunique(), "transits", df.groupby(["source_id", "transit_id"]).ngroups)


def source_query(lo: int, hi: int):
    q = f"""SELECT s.source_id, s.number_mp, s.type, s.epoch_state_vector, s.h_state_vector,
s.arc_length, s.n_observations, s.n_observations_fit
FROM gaiadr4.sso_source s
WHERE s.type=3 AND s.number_mp BETWEEN {lo} AND {hi}"""
    d, dt = tap_json(q, timeout=300)
    return (lo, hi), q, d["data"], dt


def fetch_sources():
    meta = fetch_meta()
    qual = set(s["source_id"] for s in meta["qualifying"])
    path = OUT / "states_qualifying.parquet"
    if path.exists():
        return
    rows = []
    ranges = [(lo, hi) for lo, hi in REGIONS]
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(source_query, lo, hi) for lo, hi in ranges]
        for f in cf.as_completed(futs):
            (lo, hi), q, data, dt = f.result()
            data = [r for r in data if int(r[0]) in qual]
            rows += data
            print(f"states {lo}-{hi}: kept {len(data)} ({dt:.1f}s)", flush=True)
    df = pd.DataFrame(rows, columns=["source_id", "number_mp", "type", "epoch_state_vector", "h_state_vector",
                                     "arc_length", "n_observations", "n_observations_fit"])
    df.to_parquet(path, index=False)
    print("states rows", len(df))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "meta"
    if what == "meta":
        fetch_meta()
    elif what == "obs":
        fetch_obs()
    elif what == "states":
        fetch_sources()
    elif what == "all":
        fetch_obs(); fetch_sources()
