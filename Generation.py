"""
MUC ferry-bus instance generator  (v2, rebuilt from scratch)
============================================================
Instances for the two-stage ferry-vehicle model of Han, Zhao & Kong (EJOR 307, 2023)
on a Munich Airport (MUC/EDDM) layout.

Design rule: every number is either
    [obs26]  observed by us in 2026 (hand count of the MUC flight board, 19.11.2026)
    [off25]  official MUC figure for 2025
    [paper]  taken from Han et al. (2023)
    [assum]  an explicit assumption (listed in assumptions.csv, with the way to replace it)
No pre-COVID data is used anywhere.

Pipeline
  1. Rotations (one aircraft = arrival + departure on ONE stand)
       board mode  : --board board.csv  -> arrivals/departures of one real day are paired
       synthetic   : departure-first from the observed hourly departure counts
  2. Stand assignment: contact stand (bridge, no bus) if free, else remote stand (bus).
       The bus share is an OUTPUT of stand capacity + p_remote_pref.
  3. Bus demand per bus flight: q_i = ceil(seats * load_factor / bus_capacity)
  4. Travel-time matrix terminal bus gate <-> remote stands (stylized layout, replace by OSM)
  5. Windows [e_i, l_i] (paper: arrival 10 min, departure 20 min) with the rotation rule
       (boarding window starts after the deplaning window of the same aircraft has ended)
     and [E_i, L_i] = [e_i + theta, l_i + theta] from the chance-constraint quantiles.
  6. Fleet bounds: lower bound (forced overlap) and upper bound (sum q_i) for the bus fleet.
  7. Export: flights.csv (set F), all_movements.csv, stands.csv, travel_time_matrix.csv,
     meta.json, assumptions.csv, layout.png

Times are minutes after midnight, local time.

board.csv columns:  kind (A/D), scheduled (HH:MM), terminal (T1/T2), and optional
                    actual (HH:MM), ac_type (ICAO, e.g. A320).  With `actual` filled for
                    >= 30 flights per kind, the deviation model is estimated from it.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------------------


@dataclass
class Config:
    seed: int = 42
    start: int = 6 * 60                  # instance window [start, end)
    end: int = 10 * 60
    terminals: tuple = ("T1", "T2")      # ("T2",) = T2-only mode (as in the reference paper)

    # ---- Stands -----------------------------------------------------------------------
    # [off25]/[obs26] contact: T1 21 bridges (one A380 gate has 3 -> ~20 stands), T2 pier 24,
    # satellite 27 stands (39 bridges). Remote: west apron 60, east apron ~47 (75 T2 stands
    # minus 24 pier minus 4 Commuterhof). Sources disagree (162 vs ~178 stands in total).
    n_contact_t1: int = 20
    n_contact_t2_pier: int = 24
    n_contact_sat: int = 27
    n_remote_west: int = 60
    n_remote_east: int = 47
    p_t2: float = 0.60                   # [assum] share of rotations handled at T2
    p_remote_pref: float = 0.25          # [assum] remote stand although a contact stand is free
    stand_buffer: int = 10               # [assum] min gap between two aircraft on a stand

    # ---- Schedule ---------------------------------------------------------------------
    ops_start: int = 6 * 60              # [obs26] no night operations
    time_grid: int = 5                   # [obs26] scheduled times are multiples of 5 min
    max_per_slot: int = 6                # [obs26] up to 6 flights at exactly the same time
    slot_concentration: float = 3.0      # [assum] Dirichlet clumping of the 5-min slots
    # [obs26] hand-counted departures per hour 06..22 on 19.11.2026 (sum 385)
    dep_counts: tuple = (5, 22, 29, 23, 19, 48, 22, 11, 16, 43, 21, 33, 20, 15, 13, 33, 12)
    p_long_layover: float = 0.15         # [assum]
    max_turnaround_min: int = 720
    ground_sigma: float = 0.25           # [assum] lognormal sigma of ground times
    min_ground_narrow: int = 35          # [assum] hard minimum ground time
    min_ground_wide: int = 70            # [assum]

    # ---- Bus demand and travel --------------------------------------------------------
    load_factor: float = 0.80            # [assum]
    bus_capacity: int = 80               # [assum] effective pax per apron bus
    q_max: int = 6
    bus_speed_kmh: float = 25.0          # [assum]
    circuity: float = 1.30               # [assum] road / straight-line distance
    fixed_ride_min: float = 1.0          # [assum]
    load_min_narrow: int = 3             # [assum]
    load_min_wide: int = 5               # [assum]
    unload_min: int = 2                  # [assum]

    # ---- Windows ----------------------------------------------------------------------
    arr_window: int = 10                 # [paper] l - e for arrivals
    dep_window: int = 20                 # [paper] l - e for departures
    dep_lead: int = 45                   # [assum] earliest boarding bus = STD - dep_lead
    alpha1: float = 0.6                  # [paper]
    alpha2: float = 0.7                  # [paper]


ASSUMPTION_NOTES = {
    "p_t2": "count T1/T2 departures on the flight board (or MUC data)",
    "p_remote_pref": "scenario parameter; real value = share of bus-boarded flights on the board",
    "stand_buffer": "scenario parameter",
    "slot_concentration": "tune until the 5-min histogram looks like the board",
    "p_long_layover": "needs arrivals per hour (board) or registrations",
    "ground_sigma": "estimate from paired arrival/departure of one registration",
    "min_ground_narrow": "estimate from the board / airline data",
    "min_ground_wide": "estimate from the board / airline data",
    "load_factor": "airline load factors, MUC passenger statistics",
    "bus_capacity": "bus type used at MUC (airport / ground handler data)",
    "bus_speed_kmh": "apron speed limit, ground handler data",
    "circuity": "measure on the OSM apron road network",
    "fixed_ride_min": "ground handler data",
    "load_min_narrow": "ground handler data",
    "load_min_wide": "ground handler data",
    "unload_min": "ground handler data",
    "dep_lead": "gate-closing / boarding start rules of the airlines",
    "n_remote_west": "sources conflict (60 stated for the west apron)",
    "n_remote_east": "derived: 75 - 24 - 4",
}


def provenance(cfg: Config) -> pd.DataFrame:
    rows = []
    src = {"seed": "-", "start": "choice", "end": "choice", "terminals": "choice",
           "ops_start": "obs26", "time_grid": "obs26", "max_per_slot": "obs26",
           "dep_counts": "obs26", "n_contact_t1": "off25 (derived)",
           "n_contact_t2_pier": "off25", "n_contact_sat": "off25",
           "n_remote_west": "off25", "n_remote_east": "off25 (derived)",
           "arr_window": "paper", "dep_window": "paper", "alpha1": "paper", "alpha2": "paper",
           "q_max": "choice", "max_turnaround_min": "choice"}
    for k, v in asdict(cfg).items():
        rows.append(dict(parameter=k, value=str(v), source=src.get(k, "assumption"),
                         how_to_replace=ASSUMPTION_NOTES.get(k, "")))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 1. Aircraft types  (seats are typical values = assumption; mean ground time in min)
# --------------------------------------------------------------------------------------

AC = {  # type: (seats, wide-body, mean ground time)
    "CRJ9": (90, 0, 40), "E195": (120, 0, 45), "A319": (140, 0, 50), "A320": (170, 0, 55),
    "A20N": (180, 0, 55), "B738": (170, 0, 55), "A321": (200, 0, 60), "A21N": (200, 0, 60),
    "A333": (270, 1, 100), "A359": (300, 1, 105), "B788": (250, 1, 100),
    "A346": (280, 1, 120), "B77W": (350, 1, 120), "B748": (360, 1, 130), "A388": (510, 1, 150),
}
DEFAULT_TYPE = "A320"
MIX_T2 = {"A320": .22, "A321": .15, "A319": .10, "E195": .08, "CRJ9": .08, "A359": .08,
          "A346": .04, "A333": .04, "B748": .05, "A388": .04, "B788": .04, "B738": .08}
MIX_T1 = {"A320": .24, "B738": .20, "A321": .14, "A319": .08, "E195": .05, "A21N": .06,
          "A20N": .05, "A333": .05, "B788": .05, "B77W": .05, "A359": .03}   # [assum] both mixes


def _norm(d):
    k = list(d)
    p = np.array([d[x] for x in k], float)
    return k, p / p.sum()


def pick_type(group, rng):
    k, p = _norm(MIX_T2 if group == "T2" else MIX_T1)
    return str(rng.choice(k, p=p))


def min_ground(ac, cfg):
    return cfg.min_ground_wide if AC.get(ac, AC[DEFAULT_TYPE])[1] else cfg.min_ground_narrow


def draw_ground(ac, cfg, rng):
    mean = AC.get(ac, AC[DEFAULT_TYPE])[2]
    g = rng.lognormal(math.log(mean) - cfg.ground_sigma ** 2 / 2, cfg.ground_sigma)
    return int(max(min_ground(ac, cfg), round(g)))


# --------------------------------------------------------------------------------------
# 2. Deviation model (xi1 arrival, xi2 departure)
# --------------------------------------------------------------------------------------

# Quantile points of Table 7 in the paper (Beijing Capital). Tails are assumed.
PEK_ARR = ([0, .05, .2, .3, .4, .6, .7, .8, .95, 1], [-40, -30, -23, -18, -13, -3, 5, 18, 50, 90])
PEK_DEP = ([0, .05, .2, .3, .4, .6, .7, .8, .95, 1], [-10, 0, 10, 14, 17, 25, 30, 40, 75, 120])


class DevModel:
    def __init__(self, arr, dep, source):
        self.arr, self.dep, self.source = arr, dep, source

    @classmethod
    def paper_pek(cls):
        return cls(PEK_ARR, PEK_DEP, "paper Table 7 (Beijing; tails assumed)")

    @classmethod
    def from_samples(cls, arr, dep, source, clip=(-60, 180)):
        ps = np.linspace(0, 1, 101)
        out = []
        for s in (arr, dep):
            s = np.asarray(s, float)
            s = np.clip(s[~np.isnan(s)], *clip)
            out.append((list(ps), list(np.quantile(s, ps))))
        return cls(out[0], out[1], source)

    def quantile(self, kind, p):
        ps, vs = self.arr if kind == "arrival" else self.dep
        return float(np.interp(p, ps, vs))

    def sample(self, kind, rng):
        return int(round(self.quantile(kind, rng.random())))

    def thetas(self, a1, a2):
        return {"theta1": self.quantile("arrival", a1), "theta2": self.quantile("arrival", 1 - a1),
                "theta3": self.quantile("departure", a2), "theta4": self.quantile("departure", 1 - a2)}


def load_bts_deviations(csv_path):
    """BTS On-Time Performance (US only, gives a realistic SHAPE; use a 2024/2025 month)."""
    df = pd.read_csv(csv_path, usecols=lambda c: c in {"ARR_DELAY", "DEP_DELAY"})
    return DevModel.from_samples(df.ARR_DELAY.dropna().values, df.DEP_DELAY.dropna().values,
                                 f"BTS:{Path(csv_path).name}")


# --------------------------------------------------------------------------------------
# 3. Layout and travel times (stylized coordinates in metres -> replace with OSM)
# --------------------------------------------------------------------------------------

T_GATES = {"T1": (-700.0, 0.0), "T2": (700.0, 0.0)}


def build_layout(cfg):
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

    def grid(xs, gate, n, exclude=None):
        cand = [(x, y) for x in xs for y in np.arange(-900, 901, 150)
                if not (exclude and exclude(x, y))]
        cand.sort(key=lambda p: math.hypot(p[0] - gate[0], p[1] - gate[1]))
        return cand[:n]

    west = grid(np.arange(-2700, -1149, 150), T_GATES["T1"], cfg.n_remote_west)
    sat = lambda x, y: 1350 <= x <= 1700 and abs(y) < 450
    east = grid(np.arange(1050, 2700, 150), T_GATES["T2"], cfg.n_remote_east, sat)
    for i, (x, y) in enumerate(west):
        add(f"RW_{i + 1:02d}", "remote", "west", "T1", float(x), float(y))
    for i, (x, y) in enumerate(east):
        add(f"RE_{i + 1:02d}", "remote", "east", "T2", float(x), float(y))
    return pd.DataFrame(rows)


def travel_time_matrix(layout, cfg):
    locs = {f"{t}_BUS": xy for t, xy in T_GATES.items()}
    for r in layout[layout.kind == "remote"].itertuples():
        locs[r.stand_id] = (r.x, r.y)
    names = list(locs)
    xy = np.array([locs[n] for n in names])
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    t = np.ceil(d * cfg.circuity / (cfg.bus_speed_kmh / 3.6) / 60 + cfg.fixed_ride_min - 1e-9).astype(int)
    np.fill_diagonal(t, 0)
    return pd.DataFrame(t, index=names, columns=names)


# --------------------------------------------------------------------------------------
# 4. Rotations: columns rot_id, ac_type, group, arr_time, dep_time, has_arr, has_dep
# --------------------------------------------------------------------------------------


def synth_rotations(cfg, rng):
    """Departure-first schedule from observed hourly departure counts.

    Each departure belongs to an aircraft that arrived earlier the same day
    (arrival = departure - ground time) or is a night-stopper (arrival would be before
    ops_start). Night-stoppers need an evening arrival the day before: they are added as
    arrival-only rotations so that the stand occupation at the start of the day is right.
    """
    rows, rid, n_night = [], 0, 0
    g, h0 = cfg.time_grid, cfg.ops_start // 60
    for k, n in enumerate(cfg.dep_counts):
        w = rng.dirichlet(np.full(60 // g, cfg.slot_concentration))
        used = np.zeros(60 // g, int)
        slots = []
        for _ in range(int(n)):
            ww = np.where(used < cfg.max_per_slot, w, 0.0)
            s = int(rng.choice(60 // g, p=ww / ww.sum()))
            used[s] += 1
            slots.append(s)
        for s in slots:
            dep = (h0 + k) * 60 + g * s
            group = "T2" if rng.random() < cfg.p_t2 else "T1"
            ac = pick_type(group, rng)
            ta = draw_ground(ac, cfg, rng)
            if rng.random() < cfg.p_long_layover:
                ta = int(rng.uniform(240, 600))
            arr, has_arr = g * int(round((dep - ta) / g)), True
            if arr < cfg.ops_start:
                arr, has_arr = dep - 60, False
                n_night += 1
            rows.append(dict(rot_id=rid, ac_type=ac, group=group, arr_time=arr, dep_time=dep,
                             has_arr=has_arr, has_dep=True))
            rid += 1
    for _ in range(n_night):
        arr = g * int(round(rng.triangular(17 * 60, 20 * 60, 22 * 60 + 30) / g))
        group = "T2" if rng.random() < cfg.p_t2 else "T1"
        rows.append(dict(rot_id=rid, ac_type=pick_type(group, rng), group=group, arr_time=arr,
                         dep_time=30 * 60, has_arr=True, has_dep=False))
        rid += 1
    return pd.DataFrame(rows)


def _hhmm(s):
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    s = str(s).strip()
    if ":" in s:
        h, m = s.split(":")[:2]
        return int(h) * 60 + int(m)
    return float(s)


def load_board(csv_path):
    b = pd.read_csv(csv_path)
    b["kind"] = b["kind"].str.upper().str[0]
    b["sched"] = b["scheduled"].map(_hhmm)
    b["act"] = b["actual"].map(_hhmm) if "actual" in b else np.nan
    if "ac_type" not in b:
        b["ac_type"] = np.nan
    return b


def board_deviation_model(board, min_n=30):
    """Estimate xi1 / xi2 from the board's actual vs scheduled time (None if too few)."""
    a = board[(board.kind == "A") & board.act.notna()]
    d = board[(board.kind == "D") & board.act.notna()]
    if len(a) < min_n or len(d) < min_n:
        return None
    return DevModel.from_samples((a.act - a.sched).values, (d.act - d.sched).values,
                                 f"flight board ({len(a)} arr / {len(d)} dep)")


def pair_board(board, cfg, rng):
    """Pair arrivals and departures of one day into rotations (no registrations available).

    For each departure (chronologically) the unmatched earlier arrival of the same terminal
    whose ground time is closest to a type-specific drawn target ground time is chosen.
    Unmatched departures = night-stoppers, unmatched arrivals = aircraft staying overnight.
    """
    arr = board[board.kind == "A"].sort_values("sched").to_dict("records")
    dep = board[board.kind == "D"].sort_values("sched").to_dict("records")
    used = set()
    rows, rid = [], 0
    for d in dep:
        grp = d.get("terminal") if d.get("terminal") in ("T1", "T2") else ("T2" if rng.random() < cfg.p_t2 else "T1")
        ac = d["ac_type"] if isinstance(d["ac_type"], str) and d["ac_type"] in AC else pick_type(grp, rng)
        target = draw_ground(ac, cfg, rng)
        best, bc = None, 1e9
        for i, a in enumerate(arr):
            gt = d["sched"] - a["sched"]
            if i in used or a.get("terminal") != d.get("terminal") or gt < min_ground(ac, cfg) \
                    or gt > cfg.max_turnaround_min:
                continue
            c = abs(gt - target)
            if isinstance(a["ac_type"], str) and isinstance(d["ac_type"], str) and a["ac_type"] != d["ac_type"]:
                c += 1000
            if c < bc:
                best, bc = i, c
        if best is None:
            rows.append(dict(rot_id=rid, ac_type=ac, group=grp, arr_time=int(d["sched"]) - 60,
                             dep_time=int(d["sched"]), has_arr=False, has_dep=True))
        else:
            used.add(best)
            rows.append(dict(rot_id=rid, ac_type=ac, group=grp, arr_time=int(arr[best]["sched"]),
                             dep_time=int(d["sched"]), has_arr=True, has_dep=True))
        rid += 1
    for i, a in enumerate(arr):
        if i in used:
            continue
        grp = a.get("terminal") if a.get("terminal") in ("T1", "T2") else "T2"
        ac = a["ac_type"] if isinstance(a["ac_type"], str) and a["ac_type"] in AC else pick_type(grp, rng)
        rows.append(dict(rot_id=rid, ac_type=ac, group=grp, arr_time=int(a["sched"]),
                         dep_time=30 * 60, has_arr=True, has_dep=False))
        rid += 1
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 5. Stand assignment
# --------------------------------------------------------------------------------------


def assign_stands(rot, layout, cfg, rng):
    occ = {s: [] for s in layout.stand_id}
    sel = lambda kind, col, val: layout[(layout.kind == kind) & (layout[col] == val)].stand_id.tolist()
    contact = {"T1": sel("contact", "terminal", "T1"), "T2": sel("contact", "terminal", "T2")}
    remote = {"west": sel("remote", "side", "west"), "east": sel("remote", "side", "east")}

    def free(s, a, b):
        return all(b + cfg.stand_buffer <= x or a >= y + cfg.stand_buffer for x, y in occ[s])

    stand, kind, overflow = {}, {}, 0
    for r in rot.sort_values("arr_time").itertuples():
        a, b = r.arr_time, r.dep_time
        chosen = None
        if rng.random() >= cfg.p_remote_pref:
            cand = [s for s in contact[r.group] if free(s, a, b)]
            if cand:
                chosen = str(rng.choice(cand))
        if chosen is None:
            home, other = ("west", "east") if r.group == "T1" else ("east", "west")
            for side in (home, other):
                cand = [s for s in remote[side] if free(s, a, b)]
                if cand:
                    chosen = str(rng.choice(cand))
                    overflow += side != home
                    break
        if chosen is None:
            raise RuntimeError(f"No stand for rotation {r.rot_id}")
        occ[chosen].append((a, b))
        stand[r.rot_id] = chosen
        kind[r.rot_id] = "contact" if chosen.startswith("C") else "remote"
    out = rot.copy()
    out["stand"] = out.rot_id.map(stand)
    out["stand_type"] = out.rot_id.map(kind)
    out.attrs["overflow"] = overflow
    return out


# --------------------------------------------------------------------------------------
# 6. Movements, bus flights, windows
# --------------------------------------------------------------------------------------


def build_movements(rot, cfg, dev, ttm, rng):
    th = dev.thetas(cfg.alpha1, cfg.alpha2)
    rows = []
    for r in rot.itertuples():
        seats, wide, _ = AC.get(r.ac_type, AC[DEFAULT_TYPE])
        q = int(min(cfg.q_max, max(1, math.ceil(seats * cfg.load_factor / cfg.bus_capacity))))
        remote = r.stand_type == "remote"
        gate = f"{r.group}_BUS"
        ride = int(ttm.loc[gate, r.stand]) if remote else 0
        dur = int((cfg.load_min_wide if wide else cfg.load_min_narrow) + ride + cfg.unload_min) if remote else 0
        # arrival window
        a_e = r.arr_time
        a_l = a_e + cfg.arr_window
        # departure window with the rotation rule: boarding starts after deplaning has ended
        d_e = r.dep_time - cfg.dep_lead
        if r.has_arr:
            d_e = max(d_e, a_l + dur)
        if d_e + cfg.dep_window + dur > r.dep_time:          # not enough ground time
            d_e = r.dep_time - cfg.dep_window - dur
        d_l = d_e + cfg.dep_window
        for ftype, t, has, e, l in (("arrival", r.arr_time, r.has_arr, a_e, a_l),
                                    ("departure", r.dep_time, r.has_dep, d_e, d_l)):
            if not has or not (cfg.start <= t < cfg.end):
                continue
            arr = ftype == "arrival"
            E = e + math.ceil(th["theta1"] if arr else th["theta3"])
            L = l + math.floor(th["theta2"] if arr else th["theta4"])
            rows.append(dict(rot_id=r.rot_id, flight_type=ftype, ac_type=r.ac_type, wide_body=wide,
                             seats=seats, terminal=r.group, stand=r.stand, stand_type=r.stand_type,
                             scheduled_time=int(t), q_i=q, needs_bus=remote,
                             start_location=r.stand if arr else gate,
                             end_location=gate if arr else r.stand,
                             duration=dur if remote else np.nan,
                             earliest_start=int(e), latest_start=int(l), E_i=int(E), L_i=int(L)))
    mv = pd.DataFrame(rows).sort_values(["scheduled_time", "rot_id"]).reset_index(drop=True)
    mv["flight_id"] = [f"F{i + 1:03d}" for i in range(len(mv))]
    mv["deviation"] = [dev.sample(t, rng) for t in mv.flight_type]
    mv["actual_time"] = mv.scheduled_time + mv.deviation
    return mv


def fleet_bounds(f):
    """LB: buses that are forced busy at the same time (every bus flight occupies its bus
    during [L_i, E_i + d_i) whatever start time is chosen); UB: sum q_i (one bus per virtual flight)."""
    if f.empty:
        return 0, 0
    lo = int(f.L_i.min()) - 1
    hi = int((f.E_i + f.duration).max()) + 1
    load = np.zeros(hi - lo + 1, int)
    for r in f.itertuples():
        a, b = r.L_i, r.E_i + r.duration
        if a < b:
            load[a - lo:b - lo] += r.q_i
    return int(load.max()), int(f.q_i.sum())


def rotation_rule_stats(mv):
    """Share of remote rotations (both movements in the window) whose boarding window starts
    after the deplaning window of the same aircraft has ended. A violation means the ground
    time is too short for the paper's window widths (10 / 20 min) plus the ride times; those
    departure windows are clamped to end before STD and kept (flagged here)."""
    bus = mv[mv.needs_bus]
    p = bus.pivot_table(index="rot_id", columns="flight_type",
                        values=["earliest_start", "latest_start", "duration"]).dropna()
    if p.empty:
        return dict(n_rotations_both_legs=0, share_rotation_rule_violated=None)
    bad = p[("earliest_start", "departure")] < p[("latest_start", "arrival")] + p[("duration", "arrival")]
    return dict(n_rotations_both_legs=int(len(p)), share_rotation_rule_violated=float(bad.mean()))


FLIGHT_COLS = ["flight_id", "flight_type", "ac_type", "terminal", "stand", "scheduled_time",
               "actual_time", "deviation", "start_location", "end_location", "q_i", "duration",
               "earliest_start", "latest_start", "E_i", "L_i"]


def generate_instance(cfg, dev=None, board=None):
    rng = np.random.default_rng(cfg.seed)
    layout = build_layout(cfg)
    ttm = travel_time_matrix(layout, cfg)
    if board is not None:
        dev = dev or board_deviation_model(board) or DevModel.paper_pek()
        rot, source = pair_board(board, cfg, rng), "flight board (paired)"
    else:
        dev = dev or DevModel.paper_pek()
        rot, source = synth_rotations(cfg, rng), "synthetic, departure-first from observed hourly counts"
    rot = rot[rot.group.isin(cfg.terminals)].reset_index(drop=True)
    rot = assign_stands(rot, layout, cfg, rng)
    mv = build_movements(rot, cfg, dev, ttm, rng)
    flights = mv[mv.needs_bus][FLIGHT_COLS].reset_index(drop=True)
    flights["duration"] = flights["duration"].astype(int)
    lb, ub = fleet_bounds(flights)
    meta = dict(
        schedule_source=source, deviation_source=dev.source, thetas=dev.thetas(cfg.alpha1, cfg.alpha2),
        n_movements_window=int(len(mv)), n_bus_flights=int(len(flights)),
        bus_share_of_movements=float(len(flights) / max(1, len(mv))),
        n_virtual_flights=int(flights.q_i.sum()),
        mean_q_bus_flights=float(flights.q_i.mean()) if len(flights) else None,
        fleet_lower_bound=lb, fleet_upper_bound=ub,
        fleet_levels=sorted({lb, math.ceil(1.25 * lb), math.ceil(1.5 * lb), ub}),
        overflow_to_other_apron=int(rot.attrs.get("overflow", 0)),
        **rotation_rule_stats(mv),
        windows_feasible=bool((flights.L_i >= flights.E_i).all()) if len(flights) else True,
    )
    return dict(flights=flights, movements=mv, layout=layout, ttm=ttm, meta=meta, rotations=rot)


def pair_travel_times(flights, ttm):
    """t_ij: empty-bus travel time from the end location of i to the start location of j."""
    return ttm.loc[flights.end_location.values, flights.start_location.values].values.astype(int)


def export(inst, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    inst["flights"].to_csv(out / "flights.csv", index=False)
    inst["movements"].to_csv(out / "all_movements.csv", index=False)
    inst["layout"].to_csv(out / "stands.csv", index=False)
    inst["ttm"].to_csv(out / "travel_time_matrix.csv")
    provenance(cfg).to_csv(out / "assumptions.csv", index=False)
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
    except Exception as e:
        print("plot skipped:", e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "instance_muc"), help="output folder (default: next to this script)")
    ap.add_argument("--p-remote-pref", type=float)
    ap.add_argument("--start-hour", type=int)
    ap.add_argument("--end-hour", type=int)
    ap.add_argument("--t2-only", action="store_true")
    ap.add_argument("--board", help="flight-board CSV of one real day (see module docstring)")
    ap.add_argument("--bts", help="BTS on-time CSV (recent month) for empirical deviations")
    a = ap.parse_args()

    cfg = Config(seed=a.seed)
    if a.p_remote_pref is not None:
        cfg.p_remote_pref = a.p_remote_pref
    if a.start_hour is not None:
        cfg.start = a.start_hour * 60
    if a.end_hour is not None:
        cfg.end = a.end_hour * 60
    if a.t2_only:
        cfg.terminals = ("T2",)
    dev = load_bts_deviations(a.bts) if a.bts else None
    board = load_board(a.board) if a.board else None
    inst = generate_instance(cfg, dev, board)
    export(inst, cfg, Path(a.out))
    print(f"written to: {Path(a.out).resolve()}")
    print(json.dumps(inst["meta"], indent=2, default=str))


if __name__ == "__main__":
    main()
