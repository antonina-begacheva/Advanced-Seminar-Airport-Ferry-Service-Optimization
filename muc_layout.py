"""
Fetch real MUC stand / terminal coordinates from OpenStreetMap (Overpass API).

UNTESTED: written without network access in the build environment. Run it locally,
inspect the output CSV, and check the OSM tags (aeroway=parking_position, aeroway=gate,
aeroway=terminal) against what the MUC mapping actually uses.

Usage:  python fetch_muc_layout_osm.py  ->  muc_osm_raw.csv
Next step: replace build_layout() in muc_instance_generator.py with a loader that turns
the (lat, lon) of each parking_position into metres (x, y) relative to the airport centre
and classifies contact vs remote (e.g. by distance to the nearest terminal polygon or
by the `ref` numbers: MUC stands 1xx = T1, 2xx = T2/satellite).
"""
import json
import urllib.parse
import urllib.request

import pandas as pd

QUERY = """
[out:json][timeout:60];
area["icao"="EDDM"]->.a;
(
  nwr["aeroway"="parking_position"](area.a);
  nwr["aeroway"="gate"](area.a);
  nwr["aeroway"="terminal"](area.a);
);
out center tags;
"""


def main():
    data = urllib.parse.urlencode({"data": QUERY}).encode()
    with urllib.request.urlopen("https://overpass-api.de/api/interpreter", data=data, timeout=90) as r:
        els = json.load(r)["elements"]
    rows = []
    for e in els:
        c = e.get("center") or {"lat": e.get("lat"), "lon": e.get("lon")}
        t = e.get("tags", {})
        rows.append(dict(osm_id=e["id"], aeroway=t.get("aeroway"), ref=t.get("ref"),
                         name=t.get("name"), lat=c["lat"], lon=c["lon"]))
    df = pd.DataFrame(rows)
    df.to_csv("muc_osm_raw.csv", index=False)
    print(df.aeroway.value_counts())


if __name__ == "__main__":
    main()
