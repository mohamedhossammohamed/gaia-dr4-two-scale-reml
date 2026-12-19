#!/usr/bin/env python3
"""Fetch Gaia DR4 orbit residual columns for the pre-registered qualifying sample.

Ponytail: same chunked threaded TAP pattern as fetch_sample.py; caches parquet shards + combined.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
OUT = Path("data/sample")
REGIONS = [(lo, lo + 79) for lo in range(1, 1121, 80)] + [
    (8500, 8560), (90000, 90150), (100000, 100214),
    (110000, 110214), (120000, 120214), (130000, 130214),
]
# split intervals into <=80 chunks
def make_chunks():
    chunks = []
    for lo, hi in REGIONS:
        step = 80 if hi - lo + 1 > 100 else min(80, hi - lo + 1)
        a = lo
        while a <= hi:
            b = min(hi, a + step - 1)
            chunks.append((a, b))
            a = b + 1
    return chunks

COLS = """o.source_id, o.transit_id, o.epoch, o.ra_orbit_residual, o.dec_orbit_residual,
o.al_orbit_residual, o.ac_orbit_residual"""


def tap_json(query: str, timeout: int = 300, retries: int = 3):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(TAP, params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
                                          "QUERY": query}, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = (r.status_code, r.text[:200])
        except Exception as e:
            last = str(e)
        time.sleep(2 + 2 * attempt)
    raise RuntimeError(f"TAP failed: {last}")


def query_chunk(lo, hi, qual):
    q = f"""SELECT TOP 300000 {COLS}
FROM gaiadr4.sso_observation o JOIN gaiadr4.sso_source s ON o.source_id=s.source_id
WHERE s.type=3 AND s.number_mp BETWEEN {lo} AND {hi}
AND o.astrometric_outcome_transit=1 AND o.astrometric_outcome_ccd=1
AND o.obs_rejected_by_fit='false'"""
    d = tap_json(q)
    data = [r for r in d["data"] if int(r[0]) in qual]
    df = pd.DataFrame(data, columns=["source_id", "transit_id", "epoch", "ra_orbit_residual",
                                     "dec_orbit_residual", "al_orbit_residual", "ac_orbit_residual"])
    return lo, hi, df


def main():
    meta = json.load(open(OUT / "sample_sources.json"))
    qual = set(int(s["source_id"]) for s in meta["qualifying"])
    chunks = make_chunks()
    todo = [(lo, hi) for lo, hi in chunks if not (OUT / f"resid_{lo}_{hi}.parquet").exists()]
    print("resid chunks todo", len(todo), "of", len(chunks), flush=True)
    if todo:
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(query_chunk, lo, hi, qual) for lo, hi in todo]
            for f in cf.as_completed(futs):
                lo, hi, df = f.result()
                path = OUT / f"resid_{lo}_{hi}.parquet"
                df.to_parquet(path, index=False)
                print(f"resid {lo}-{hi}: rows={len(df)} -> {path.name}", flush=True)
    files = sorted(OUT.glob("resid_*_*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates(
        subset=["source_id", "transit_id", "epoch"])
    df.to_parquet(OUT / "orbit_residuals.parquet", index=False)
    print("combined residual rows", len(df), "sources", df.source_id.nunique(),
          "transits", df.groupby(["source_id", "transit_id"]).ngroups, flush=True)


if __name__ == "__main__":
    main()
