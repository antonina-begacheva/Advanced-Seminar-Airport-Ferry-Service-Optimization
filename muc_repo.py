"""
Runs Generation.py and writes the two files load_antonina.py reads.
Optionally replaces the stylized layout with real stand positions from OpenStreetMap.

    python muc_repo.py                               # stylized layout
    python muc_repo.py --osm muc_osm.tsv             # real stand positions
    python load_antonina.py data_muc --vehicles 20

muc_osm.tsv is the tab-separated result of this query, run on https://overpass-turbo.eu
(data (c) OpenStreetMap contributors, ODbL):

    [out:csv(::lat,::lon,ref,aeroway)][timeout:60];
    nwr["aeroway"="parking_position"](48.33,11.73,48.38,11.83);
    out center;

Assumptions of the OSM import (check them against the airport's apron chart):
  - contact / remote follows the stand number (CONTACT and REMOTE below); OSM has no jet bridges
  - stands below 200 belong to T1, the others to T2
  - each terminal's bus gate sits at the centre of its terminal/pier contact stands
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import Generation as muc

LAT0, LON0 = 48.354, 11.786  # airport reference point

# Stand numbers by type: inferred from the stand rows in OSM, NOT from an official chart.
CONTACT = [range(101, 122),                    # Terminal 1
           range(201, 225),                    # Terminal 2 pier
           range(243, 257), range(301, 319)]   # satellite, west and east side
REMOTE = [range(131, 136), range(151, 197),    # T1 apron west
          range(231, 235), range(261, 264),    # south of T2
          range(321, 331), range(341, 350)]    # apron east of the satellite


def load_osm(path):
    d = pd.read_csv(path, sep=r"\s+" if "\t" not in open(path).read() else "\t", dtype={"ref": str})
    d.columns = [c.lstrip("@:") for c in d.columns]
    d = d[(d.aeroway == "parking_position") & d.ref.fillna("").str.match(r"^\d{3}")].copy()
    d["no"] = d.ref.str[:3].astype(int)
    # 207A / 207B / 207X are variants of one physical stand -> one entry per number
    s = d.groupby("no", as_index=False)[["lat", "lon"]].mean()
    contact = s.no.apply(lambda n: any(n in r for r in CONTACT))
    remote = s.no.apply(lambda n: any(n in r for r in REMOTE))
    s = s[contact | remote].copy()  # drops general aviation, cargo, maintenance
    s["kind"] = np.where(contact[s.index], "contact", "remote")
    s["terminal"] = np.where(s.no < 200, "T1", "T2")
    s["side"] = np.where(s.terminal == "T1", "west", "east")
    s["x"] = (s.lon - LON0) * 111_320 * np.cos(np.radians(LAT0))
    s["y"] = (s.lat - LAT0) * 111_320
    # the generator recognises contact stands by the leading "C"
    s["stand_id"] = np.where(s.kind == "contact", "C_", "R_") + s.no.astype(str)
    gates = {}
    for t, nos in (("T1", range(101, 122)), ("T2", range(201, 225))):
        c = s[s.no.isin(nos)]
        if c.empty:
            raise SystemExit(f"No contact stands for {t} in {path}")
        gates[t] = (float(c.x.mean()), float(c.y.mean()))
    return s[["stand_id", "kind", "side", "terminal", "x", "y"]].reset_index(drop=True), gates


def to_repo_format(flights, stochastic):
    f = flights.copy()
    if stochastic:  # use the chance-constrained windows [E_i, L_i]
        f["earliest_start"], f["latest_start"] = f["E_i"], f["L_i"]
    bad = f.latest_start < f.earliest_start
    if bad.any():
        raise SystemExit(f"{int(bad.sum())} flights have an empty time window.")
    cols = ["flight_id", "flight_type", "scheduled_time", "actual_time", "deviation",
            "start_location", "end_location", "q_i", "earliest_start", "latest_start", "duration"]
    return f[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", help="tab-separated Overpass result, see above")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start-hour", type=int, default=6)
    ap.add_argument("--end-hour", type=int, default=10)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--out", default="data_muc")
    a = ap.parse_args()

    cfg = muc.Config(seed=a.seed, start=a.start_hour * 60, end=a.end_hour * 60)
    if a.osm:
        layout, gates = load_osm(a.osm)
        muc.T_GATES = gates
        muc.build_layout = lambda cfg: layout
        print(layout.groupby(["terminal", "kind"]).size().to_string())

    inst = muc.generate_instance(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    to_repo_format(inst["flights"], a.stochastic).to_csv(out / "synthetic_flights.csv", index=False)
    inst["ttm"].to_csv(out / "travel_time_matrix.csv")
    inst["layout"].to_csv(out / "stands.csv", index=False)
    print(f"{len(inst['flights'])} bus flights, {int(inst['flights'].q_i.sum())} virtual flights -> {out}/")


if __name__ == "__main__":
    main()
