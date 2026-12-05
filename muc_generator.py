"""
MUC ferry-bus instance generator
================================
Builds instances for the two-stage ferry-vehicle model of Han, Zhao & Kong
(EJOR 307, 2023) on a Munich Airport (MUC/EDDM) layout.

Pipeline (each step can be fed with real data, otherwise a documented fallback runs):

  1. Rotations (aircraft turnarounds) in the peak window
        real:     OpenSky flight list  -> load_opensky_rotations()
        fallback: stylized morning-peak profile (hourly rates, night-stoppers, long layovers)
  2. Stand assignment: contact stand (no bus) if one is free, otherwise remote stand (bus).
        -> the bus share is an OUTPUT of stand capacity + p_remote_pref, not a hand-set number
  3. Bus demand per bus flight: q_i = ceil(seats * load_factor / bus_capacity)
  4. Travel-time matrix between terminal bus gates and remote stands (layout, circuity, speed)
  5. Time windows [e_i, l_i] as in the paper (arrival 10 min, departure 20 min) and
     deviations xi1 / xi2:
        real:     BTS on-time data    -> DevModel.from_samples()
        fallback: quantile table read off Table 7 of the paper (Beijing Capital)
  6. Export: flights.csv (bus flights = set F), all_movements.csv, stands.csv,
             travel_time_matrix.csv, meta.json

Times are minutes after midnight (local time).

!! Everything marked ASSUMPTION is NOT empirical. Layout coordinates are stylized,
   not surveyed: replace them with OSM / AIP data (see fetch_muc_layout_osm.py).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------


@dataclass
class Config:
    seed: int = 42

    # Peak window (paper: morning peak 06:00-10:00)
    start: int = 6 * 60
    end: int = 10 * 60

    # ---- Stand inventory -------------------------------------------------------------
    # Anchored on public figures: ~162 aircraft stands in total, 83 passenger boarding
    # bridges, T2 pier 24 bridges, satellite 27 contact stands (39 bridges).
    # T1 contact stands = 83 - 24 - 39 = 20 (derived, approximate). The split of the
    # remaining ~91 remote stands between west / east apron is an ASSUMPTION.
    n_contact_t1: int = 20
    n_contact_t2_pier: int = 24
    n_contact_sat: int = 27
    n_remote_west: int = 45
    n_remote_east: int = 46

    # Share of rotations that belong to Lufthansa group / Star Alliance (-> Terminal 2).
    # ASSUMPTION (replace with real airline mix from OpenSky callsigns).
    p_t2: float = 0.60
    # Probability that a rotation is put on a remote stand even if a contact stand is free
    # (airline cost choice, towing, stand restrictions ...). ASSUMPTION / scenario parameter.
    p_remote_pref: float = 0.25
    stand_buffer: int = 10  # min between two aircraft on the same stand

    # ---- Synthetic schedule (only used without OpenSky data) -------------------------
    # Rotation-arrival rates per hour. ASSUMPTION, calibrated so that the window holds
    # ~230 movements (MUC 2025: 337,438 movements/yr = ~925/day = ~38/h average).
    arr_rate_before_05: float = 8.0
    arr_rate_05_06: float = 14.0
    arr_rate_peak: float = 28.0
    n_nightstop: int = 45            # aircraft overnighting, first departure in the morning
    nightstop_dep_range: tuple = (5 * 60 + 45, 9 * 60 + 30)
    nightstop_dep_mode: int = 6 * 60 + 45
    p_long_layover: float = 0.15     # arrival whose aircraft leaves after the window

    # ---- Bus demand ------------------------------------------------------------------
    load_factor: float = 0.80
    bus_capacity: int = 80           # effective pax per apron bus. ASSUMPTION
    q_max: int = 6

    # ---- Bus travel -------------------------------------------------------------------
    bus_speed_kmh: float = 25.0      # ASSUMPTION
    circuity: float = 1.30           # road distance / straight line. ASSUMPTION
    fixed_ride_min: float = 1.0      # stop/door handling per leg. ASSUMPTION
    load_min_narrow: int = 3
    load_min_wide: int = 5
    unload_min: int = 2

    # ---- Time windows (paper: l - e = 10 for arrivals, 20 for departures) --------------
    arr_window: int = 10
    dep_window: int = 20
    dep_earliest_before_std: int = 45   # e_i = STD - 45. ASSUMPTION (paper gives no offset)
    # confidence levels used to build E_i, L_i (paper: alpha1 = 0.6, alpha2 = 0.7)
    alpha1: float = 0.6
    alpha2: float = 0.7

    # ---- OpenSky conversion (only with real data) -------------------------------------
    taxi_in_min: int = 6             # lastseen (touch-down) -> on-block. ASSUMPTION
    dep_offset_min: int = 0          # firstseen -> off-block proxy. ASSUMPTION
    max_turnaround_min: int = 720


# --------------------------------------------------------------------------------------
# 1. Aircraft types. Typical seat counts are ASSUMPTIONS (airline-specific in reality).
# --------------------------------------------------------------------------------------

# type: (seats, wide-body, mean turnaround in min)
AC = {
    "CRJ9": (90, 0, 40), "E195": (120, 0, 45), "A319": (140, 0, 50), "A320": (170, 0, 55),
    "A20N": (180, 0, 55), "B738": (170, 0, 55), "A321": (200, 0, 60), "A21N": (200, 0, 60),
    "A333": (270, 1, 100), "A359": (300, 1, 105), "B788": (250, 1, 100),
    "A346": (280, 1, 120), "B77W": (350, 1, 120), "B748": (360, 1, 130), "A388": (510, 1, 150),
}
DEFAULT_TYPE = "A320"

# Fleet mix per airline group. ASSUMPTION.
MIX_T2 = {"A320": .22, "A321": .15, "A319": .10, "E195": .08, "CRJ9": .08, "A359": .08,
          "A346": .04, "A333": .04, "B748": .05, "A388": .04, "B788": .04, "B738": .08}
MIX_T1 = {"A320": .24, "B738": .20, "A321": .14, "A319": .08, "E195": .05, "A21N": .06,
          "A20N": .05, "A333": .05, "B788": .05, "B77W": .05, "A359": .03}

# Callsign prefixes treated as Lufthansa group / Star Alliance -> Terminal 2.
# ASSUMPTION, extend/check manually (used only in the OpenSky loader).
STAR_PREFIXES = {"DLH", "CLH", "AUA", "SWR", "EDW", "LOT", "SAS", "UAL", "ACA", "THA", "SIA",
                 "ANA", "TAP", "ETH", "AIC", "MSR", "CCA", "AEE", "BEL", "THY", "CSA", "ASA"}


def _norm(d: dict) -> tuple[list, np.ndarray]:
    k = list(d)
    p = np.array([d[x] for x in k], float)
    return k, p / p.sum()


# --------------------------------------------------------------------------------------
# 2. Deviation model (xi1 arrival, xi2 departure)
# --------------------------------------------------------------------------------------

# Quantile points read off Table 7 of the paper (Beijing Capital):
#   arrival   P(xi1 <= theta1) = alpha  -> q(alpha);  P(xi1 >= theta2) = alpha -> q(1-alpha)
#   departure analogously.  Tails (p <= .05, p >= .95) are ASSUMED.
PEK_ARR = ([0, .05, .2, .3, .4, .6, .7, .8, .95, 1], [-40, -30, -23, -18, -13, -3, 5, 18, 50, 90])
PEK_DEP = ([0, .05, .2, .3, .4, .6, .7, .8, .95, 1], [-10, 0, 10, 14, 17, 25, 30, 40, 75, 120])


class DevModel:
    """Deviation distribution actual - scheduled (minutes) for arrivals and departures."""

    def __init__(self, arr, dep, source: str):
        self.arr, self.dep, self.source = arr, dep, source

    @classmethod
    def paper_pek(cls):
        return cls(PEK_ARR, PEK_DEP, "paper_pek (Table 7, tails assumed)")

    @classmethod
    def from_samples(cls, arr_samples, dep_samples, source="empirical", clip=(-60, 180)):
        """Empirical model, e.g. from BTS ARR_DELAY / DEP_DELAY."""
        out = []
        ps = np.linspace(0, 1, 101)
        for s in (arr_samples, dep_samples):
            s = np.clip(np.asarray(s, float)[~np.isnan(s)], *clip)
            out.append((list(ps), list(np.quantile(s, ps))))
        return cls(out[0], out[1], source)

    def _tab(self, kind):
        return self.arr if kind == "arrival" else self.dep

    def quantile(self, kind: str, p: float) -> float:
        ps, vs = self._tab(kind)
        return float(np.interp(p, ps, vs))

    def sample(self, kind: str, rng) -> int:
        return int(round(self.quantile(kind, rng.random())))

    def thetas(self, alpha1: float, alpha2: float) -> dict:
        return {
            "theta1": self.quantile("arrival", alpha1),
            "theta2": self.quantile("arrival", 1 - alpha1),
            "theta3": self.quantile("departure", alpha2),
            "theta4": self.quantile("departure", 1 - alpha2),
        }


def load_bts_deviations(csv_path: str, origin_or_dest: str | None = None) -> DevModel:
    """BTS On-Time Performance download (needs columns ARR_DELAY, DEP_DELAY).

    Optionally filter to one airport (columns ORIGIN / DEST). NOTE: BTS is US-only; it gives
    a realistic *shape* of deviations, not MUC's own punctuality.
    """
    df = pd.read_csv(csv_path, usecols=lambda c: c in {"ARR_DELAY", "DEP_DELAY", "ORIGIN", "DEST"})
    if origin_or_dest:
        df = df[(df.get("ORIGIN") == origin_or_dest) | (df.get("DEST") == origin_or_dest)]
    return DevModel.from_samples(df["ARR_DELAY"].dropna().values,
                                 df["DEP_DELAY"].dropna().values,
                                 source=f"BTS:{Path(csv_path).name}")


# --------------------------------------------------------------------------------------
# 3. Layout: stands + terminal bus gates + travel times (stylized coordinates, metres)
# --------------------------------------------------------------------------------------

T_GATES = {"T1": (-700.0, 0.0), "T2": (700.0, 0.0)}   # terminal bus-gate locations


def build_layout(cfg: Config) -> pd.DataFrame:
    rows = []

    def add(sid, kind, side, term, x, y):
        rows.append(dict(stand_id=sid, kind=kind, side=side, terminal=term, x=x, y=y))

    ys = lambda n, h: np.linspace(-h, h, n)
    for i, y in enumerate(ys(cfg.n_contact_t1, 380)):
        add(f"C1_{i + 1:02d}", "contact", "west", "T1", -950.0, y)
    for i, y in enumerate(ys(cfg.n_contact_t2_pier, 380)):
        add(f"C2_{i + 1:02d}", "contact", "east", "T2", 950.0, y)
    for i, y in enumerate(ys(cfg.n_contact_sat, 330)):
        add(f"CS_{i + 1:02d}", "contact", "east", "T2", 1500.0 + (60 if i % 2 else -60), y)

    def remote_grid(xs, gate, n, exclude=None):
        cand = [(x, y) for x in xs for y in np.arange(-800, 801, 160)
                if not (exclude and exclude(x, y))]
        cand.sort(key=lambda p: math.hypot(p[0] - gate[0], p[1] - gate[1]))
        return cand[:n]

    west = remote_grid(np.arange(-2400, -1149, 150), T_GATES["T1"], cfg.n_remote_west)
    sat_box = lambda x, y: 1350 <= x <= 1700 and abs(y) < 450
    east = remote_grid(np.arange(1050, 2700, 150), T_GATES["T2"], cfg.n_remote_east, sat_box)
    for i, (x, y) in enumerate(west):
        add(f"RW_{i + 1:02d}", "remote", "west", "T1", float(x), float(y))
    for i, (x, y) in enumerate(east):
        add(f"RE_{i + 1:02d}", "remote", "east", "T2", float(x), float(y))
    return pd.DataFrame(rows)


def travel_time_matrix(layout: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Integer minutes between terminal bus gates and remote stands (ceil)."""
    locs = {f"{t}_BUS": xy for t, xy in T_GATES.items()}
    for r in layout[layout.kind == "remote"].itertuples():
        locs[r.stand_id] = (r.x, r.y)
    names = list(locs)
    xy = np.array([locs[n] for n in names])
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    t = d * cfg.circuity / (cfg.bus_speed_kmh / 3.6) / 60 + cfg.fixed_ride_min
    t = np.ceil(t - 1e-9).astype(int)
    np.fill_diagonal(t, 0)
    return pd.DataFrame(t, index=names, columns=names)


# --------------------------------------------------------------------------------------
# 4. Rotations
#    columns: rot_id, ac_type, group (T1/T2), arr_time, dep_time, has_arr, has_dep
#    times = scheduled on-block / off-block (minutes after midnight)
# --------------------------------------------------------------------------------------


def synth_rotations(cfg: Config, rng) -> pd.DataFrame:
    rows = []
    rid = 0

    def pick_type(group):
        k, p = _norm(MIX_T2 if group == "T2" else MIX_T1)
        return str(rng.choice(k, p=p))

    def turnaround(t):
        _, wide, mean = AC[t]
        return int(max(mean * 0.7, rng.normal(mean, mean * 0.12)))

    # (a) regular turnarounds: arrivals over an extended window
    t = cfg.start - 240.0
    while t < cfg.end:
        h = t / 60
        rate = cfg.arr_rate_before_05 if h < 5 else cfg.arr_rate_05_06 if h < 6 else cfg.arr_rate_peak
        t += rng.exponential(60 / rate)
        if t >= cfg.end:
            break
        group = "T2" if rng.random() < cfg.p_t2 else "T1"
        ac = pick_type(group)
        ta = turnaround(ac)
        if rng.random() < cfg.p_long_layover:
            ta = int(rng.uniform(240, 600))
        rows.append(dict(rot_id=rid, ac_type=ac, group=group, arr_time=int(t),
                         dep_time=int(t) + ta, has_arr=True, has_dep=True))
        rid += 1

    # (b) night-stoppers: departure in the morning, arrival the evening before
    lo, hi = cfg.nightstop_dep_range
    for _ in range(cfg.n_nightstop):
        dep = int(rng.triangular(lo, cfg.nightstop_dep_mode, hi))
        group = "T2" if rng.random() < cfg.p_t2 else "T1"
        ac = pick_type(group)
        rows.append(dict(rot_id=rid, ac_type=ac, group=group,
                         arr_time=dep - 60, dep_time=dep, has_arr=False, has_dep=True))
        rid += 1
    return pd.DataFrame(rows)


def load_opensky_rotations(csv_path: str, date: str, cfg: Config, icao="EDDM") -> pd.DataFrame:
    """Build rotations from an OpenSky flight list (Zenodo / Impala export).

    Needs columns: callsign, registration, typecode, origin, destination, firstseen, lastseen.
    Arrival time = lastseen + taxi_in, departure time = firstseen + dep_offset (proxies!).
    Arrival and next departure of the same registration within max_turnaround -> rotation.
    """
    df = pd.read_csv(csv_path)
    for c in ("firstseen", "lastseen"):
        df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert("Europe/Berlin")
    day0 = pd.Timestamp(date, tz="Europe/Berlin")

    def mins(ts):
        return (ts - day0).total_seconds() / 60

    arr = df[df.destination == icao].copy()
    arr["t"] = [mins(x) + cfg.taxi_in_min for x in arr.lastseen]
    arr["kind"] = "A"
    dep = df[df.origin == icao].copy()
    dep["t"] = [mins(x) + cfg.dep_offset_min for x in dep.firstseen]
    dep["kind"] = "D"
    mv = pd.concat([arr, dep]).dropna(subset=["registration"]).sort_values("t")
    mv = mv[(mv.t > -600) & (mv.t < 24 * 60 + 600)]

    rows, rid = [], 0

    def grp(callsign):
        return "T2" if str(callsign)[:3] in STAR_PREFIXES else "T1"

    for reg, g in mv.groupby("registration"):
        g = g.sort_values("t").reset_index(drop=True)
        i = 0
        while i < len(g):
            r = g.loc[i]
            ac = r.typecode if isinstance(r.typecode, str) and r.typecode in AC else DEFAULT_TYPE
            if r.kind == "A":
                nxt = g.loc[i + 1] if i + 1 < len(g) else None
                if nxt is not None and nxt.kind == "D" and nxt.t - r.t <= cfg.max_turnaround_min:
                    rows.append(dict(rot_id=rid, ac_type=ac, group=grp(nxt.callsign),
                                     arr_time=int(r.t), dep_time=int(nxt.t), has_arr=True, has_dep=True))
                    i += 2
                else:  # arrival only: stays on stand
                    rows.append(dict(rot_id=rid, ac_type=ac, group=grp(r.callsign),
                                     arr_time=int(r.t), dep_time=int(r.t) + cfg.max_turnaround_min,
                                     has_arr=True, has_dep=False))
                    i += 1
            else:  # departure without arrival: night-stopper
                rows.append(dict(rot_id=rid, ac_type=ac, group=grp(r.callsign),
                                 arr_time=int(r.t) - 60, dep_time=int(r.t), has_arr=False, has_dep=True))
                i += 1
            rid += 1
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 5. Stand assignment (contact first, remote on overflow / by preference)
# --------------------------------------------------------------------------------------


def assign_stands(rot: pd.DataFrame, layout: pd.DataFrame, cfg: Config, rng) -> pd.DataFrame:
    occ: dict[str, list[tuple[int, int]]] = {s: [] for s in layout.stand_id}
    by_term = {
        ("contact", "T1"): layout[(layout.kind == "contact") & (layout.terminal == "T1")].stand_id.tolist(),
        ("contact", "T2"): layout[(layout.kind == "contact") & (layout.terminal == "T2")].stand_id.tolist(),
        ("remote", "west"): layout[(layout.kind == "remote") & (layout.side == "west")].stand_id.tolist(),
        ("remote", "east"): layout[(layout.kind == "remote") & (layout.side == "east")].stand_id.tolist(),
    }

    def free(s, a, b):
        return all(b + cfg.stand_buffer <= x or a >= y + cfg.stand_buffer for x, y in occ[s])

    stand, kind = {}, {}
    overflow = 0
    for r in rot.sort_values("arr_time").itertuples():
        a, b = r.arr_time, r.dep_time
        chosen = None
        if rng.random() >= cfg.p_remote_pref:
            cand = [s for s in by_term[("contact", r.group)] if free(s, a, b)]
            if cand:
                chosen = str(rng.choice(cand))
        if chosen is None:
            home, other = ("west", "east") if r.group == "T1" else ("east", "west")
            for side in (home, other):
                cand = [s for s in by_term[("remote", side)] if free(s, a, b)]
                if cand:
                    chosen = str(rng.choice(cand))
                    overflow += side != home
                    break
        if chosen is None:  # should not happen with ~90 remote stands
            raise RuntimeError(f"No stand for rotation {r.rot_id}: increase remote stands")
        occ[chosen].append((a, b))
        stand[r.rot_id] = chosen
        kind[r.rot_id] = "contact" if chosen.startswith("C") else "remote"
    out = rot.copy()
    out["stand"] = out.rot_id.map(stand)
    out["stand_type"] = out.rot_id.map(kind)
    out.attrs["overflow_to_other_apron"] = overflow
    return out


# --------------------------------------------------------------------------------------
# 6. Movements and bus flights
# --------------------------------------------------------------------------------------


def build_movements(rot: pd.DataFrame, cfg: Config, dev: DevModel, ttm: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for r in rot.itertuples():
        seats, wide, _ = AC.get(r.ac_type, AC[DEFAULT_TYPE])
        q = int(min(cfg.q_max, max(1, math.ceil(seats * cfg.load_factor / cfg.bus_capacity))))
        for ftype, t, has in (("arrival", r.arr_time, r.has_arr), ("departure", r.dep_time, r.has_dep)):
            if not has or not (cfg.start <= t < cfg.end):
                continue
            rows.append(dict(rot_id=r.rot_id, flight_type=ftype, ac_type=r.ac_type, wide_body=wide,
                             seats=seats, terminal=r.group, stand=r.stand, stand_type=r.stand_type,
                             scheduled_time=int(t), q_i=q))
    mv = pd.DataFrame(rows).sort_values(["scheduled_time", "rot_id"]).reset_index(drop=True)
    mv["flight_id"] = [f"F{i + 1:03d}" for i in range(len(mv))]
    mv["deviation"] = [dev.sample(t, rng) for t in mv.flight_type]
    mv["actual_time"] = mv.scheduled_time + mv.deviation
    mv["needs_bus"] = mv.stand_type == "remote"

    # bus flights: locations, duration, windows
    gate = mv.terminal.map(lambda t: f"{t}_BUS")
    mv["start_location"] = np.where(mv.flight_type == "arrival", mv.stand, gate)
    mv["end_location"] = np.where(mv.flight_type == "arrival", gate, mv.stand)

    def dur(row):
        if not row.needs_bus:
            return np.nan
        ride = ttm.loc[f"{row.terminal}_BUS", row.stand]
        load = cfg.load_min_wide if row.wide_body else cfg.load_min_narrow
        return int(load + ride + cfg.unload_min)

    mv["duration"] = mv.apply(dur, axis=1)
    is_arr = mv.flight_type == "arrival"
    mv["earliest_start"] = np.where(is_arr, mv.scheduled_time,
                                    mv.scheduled_time - cfg.dep_earliest_before_std)       # e_i
    mv["latest_start"] = mv.earliest_start + np.where(is_arr, cfg.arr_window, cfg.dep_window)  # l_i

    th = dev.thetas(cfg.alpha1, cfg.alpha2)
    E = np.where(is_arr, mv.earliest_start + math.ceil(th["theta1"]), mv.earliest_start + math.ceil(th["theta3"]))
    L = np.where(is_arr, mv.latest_start + math.floor(th["theta2"]), mv.latest_start + math.floor(th["theta4"]))
    mv["E_i"], mv["L_i"] = E.astype(int), L.astype(int)
    return mv


# --------------------------------------------------------------------------------------
# 7. Instance and I/O
# --------------------------------------------------------------------------------------

FLIGHT_COLS = ["flight_id", "flight_type", "ac_type", "terminal", "stand", "scheduled_time", "actual_time",
               "deviation", "start_location", "end_location", "q_i", "duration",
               "earliest_start", "latest_start", "E_i", "L_i"]


def generate_instance(cfg: Config, dev: DevModel | None = None, rotations: pd.DataFrame | None = None):
    rng = np.random.default_rng(cfg.seed)
    dev = dev or DevModel.paper_pek()
    layout = build_layout(cfg)
    ttm = travel_time_matrix(layout, cfg)
    source = "opensky" if rotations is not None else "synthetic"
    rot = rotations if rotations is not None else synth_rotations(cfg, rng)
    rot = assign_stands(rot, layout, cfg, rng)
    mv = build_movements(rot, cfg, dev, ttm, rng)
    flights = mv[mv.needs_bus][FLIGHT_COLS].reset_index(drop=True)
    flights["duration"] = flights["duration"].astype(int)

    th = dev.thetas(cfg.alpha1, cfg.alpha2)
    meta = dict(
        schedule_source=source, deviation_source=dev.source, config=asdict(cfg), thetas=th,
        n_movements_window=int(len(mv)), n_bus_flights=int(len(flights)),
        bus_share_of_movements=float(len(flights) / max(1, len(mv))),
        n_virtual_flights=int(flights.q_i.sum()),
        mean_q_bus_flights=float(flights.q_i.mean()) if len(flights) else None,
        overflow_to_other_apron=int(rot.attrs.get("overflow_to_other_apron", 0)),
        windows_feasible=bool((flights.L_i >= flights.E_i).all()) if len(flights) else True,
    )
    return dict(flights=flights, movements=mv, layout=layout, ttm=ttm, meta=meta, rotations=rot)


def pair_travel_times(flights: pd.DataFrame, ttm: pd.DataFrame) -> np.ndarray:
    """t_ij of the paper: travel time of an empty bus from d_i (end of i) to p_j (start of j)."""
    d = flights.end_location.values
    p = flights.start_location.values
    return ttm.loc[d, p].values.astype(int)


def export(inst: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    inst["flights"].to_csv(out / "flights.csv", index=False)
    inst["movements"].to_csv(out / "all_movements.csv", index=False)
    inst["layout"].to_csv(out / "stands.csv", index=False)
    inst["ttm"].to_csv(out / "travel_time_matrix.csv")
    (out / "meta.json").write_text(json.dumps(inst["meta"], indent=2, default=str))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lay = inst["layout"]
        fig, ax = plt.subplots(figsize=(10, 4))
        for kind, c in (("contact", "tab:blue"), ("remote", "tab:orange")):
            s = lay[lay.kind == kind]
            ax.scatter(s.x, s.y, s=14, c=c, label=f"{kind} stands")
        for t, (x, y) in T_GATES.items():
            ax.scatter([x], [y], marker="s", s=80, c="k")
            ax.annotate(t + " bus gate", (x, y), textcoords="offset points", xytext=(5, 8))
        ax.set_aspect("equal"); ax.legend(); ax.set_title("Stylized MUC layout (NOT surveyed)")
        fig.savefig(out / "layout.png", dpi=130, bbox_inches="tight")
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="instance_muc")
    ap.add_argument("--p-remote-pref", type=float, default=None)
    ap.add_argument("--opensky", help="OpenSky flight-list CSV (needs --date)")
    ap.add_argument("--date", help="YYYY-MM-DD, local date for the OpenSky file")
    ap.add_argument("--bts", help="BTS on-time CSV for empirical deviations")
    a = ap.parse_args()

    cfg = Config(seed=a.seed)
    if a.p_remote_pref is not None:
        cfg.p_remote_pref = a.p_remote_pref
    dev = load_bts_deviations(a.bts) if a.bts else DevModel.paper_pek()
    rot = load_opensky_rotations(a.opensky, a.date, cfg) if a.opensky else None
    inst = generate_instance(cfg, dev, rot)
    export(inst, Path(a.out))
    m = inst["meta"]
    print(json.dumps({k: m[k] for k in m if k != "config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
