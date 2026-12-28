"""
Model II answers the same question as Model I:
Given a fixed number of buses, how many flights can be served on time,
and which bus serves which flights in which order?
Formulation: minimum-cost flow on the capacity network G1
(Han, Zhao, Kong 2023, EJOR 307, Section 2.2).
"""

import gurobipy as gp
from gurobipy import GRB
from data import test_instance, load_data, travel_time

# =====================================================================
# STEP 1: DATA (from data.py, shared with Model I)
# =====================================================================
flights, travel, num_buses = load_data("instance_muc", num_buses=10)
# flights, travel, num_buses = load_data("data", num_buses=5)   # TO DO: activate once Antonina's file is ready

# =====================================================================
# STEP 2: NODES of capacity network G1  (paper p. 1107, Fig. 2)
# "s" = source (depot), "t" = sink (depot)
# ("p", i, k) = service of flight i STARTS at minute E_i + k
# ("d", i, k) = service of flight i ENDS   at minute E_i + k + dur_i
# =====================================================================
nodes = ["s", "t"]
for i in flights:
    for k in range(flights[i]["L"] - flights[i]["E"] + 1):   # k = 0, 1, ..., L_i - E_i
        nodes.append(("p", i, k))
        nodes.append(("d", i, k))

print("Nodes:", len(nodes))

# =====================================================================
# STEP 3: ARCS of G1 with capacity and cost  (paper p. 1107-1108, (18), (19))
#   dispatch  s      -> p_i^k   cap q_i   cost +1   bus leaves the depot      (Model I: x0)
#   service   p_i^k  -> d_i^k   cap q_i   cost -2   flight i served at E_i+k
#   transfer  d_i^h  -> p_j^k   cap q_i   cost  0   bus goes on from i to j   (Model I: x)
#   return    d_i^k  -> t       cap q_i   cost  0   bus returns to the depot  (Model I: xQ)
#   virtual   s      -> t       cap |V|   cost  0   unused buses
# Transfer arcs only exist if E_i + h + dur_i + t_ij <= E_j + k
# -> replaces the big-M time constraint (9) of Model I
# =====================================================================
arcs = []

def add_arc(frm, to, cap, cost, kind, flight=None, start=None):
    """Stores one arc as a dictionary."""
    arcs.append({"from": frm, "to": to, "cap": cap, "cost": cost,
                 "type": kind, "flight": flight, "start": start})

# Dispatch, service and return arcs (per flight and start minute)
for i in flights:
    E, L, q = flights[i]["E"], flights[i]["L"], flights[i]["q"]
    for k in range(L - E + 1):
        add_arc("s", ("p", i, k), q, 1, "dispatch")                                  # bus leaves depot
        add_arc(("p", i, k), ("d", i, k), q, -2, "service", flight=i, start=E + k)   # flight is served
        add_arc(("d", i, k), "t", q, 0, "return")                                    # bus returns to depot

# Transfer arcs: a bus can serve j after i  <=>  E_i + h + dur_i + t_ij <= E_j + k
for i in flights:
    for j in flights:
        if i == j:                                     # not the same flight twice
            continue
        t_ij = travel_time(flights, travel, i, j)
        for h in range(flights[i]["L"] - flights[i]["E"] + 1):
            ready = flights[i]["E"] + h + flights[i]["dur"] + t_ij    # bus arrives at start location of j
            k_min = max(0, ready - flights[j]["E"])                   # earliest start index of j still possible
            for k in range(k_min, flights[j]["L"] - flights[j]["E"] + 1):
                add_arc(("d", i, h), ("p", j, k), flights[i]["q"], 0, "transfer")

# Virtual arc: unused buses go directly from source to sink
add_arc("s", "t", num_buses, 0, "virtual")

print("Arcs:", len(arcs))

# =====================================================================
# STEP 4: CREATE MODEL (same as Model I)
# =====================================================================
m = gp.Model("Model_II")

# =====================================================================
# STEP 5: VARIABLES - flow x[a] on every arc a  (paper (23), (24))
# x[a] = number of buses using arc a, integer, 0 <= x[a] <= capacity of a
# =====================================================================
x = {a: m.addVar(lb=0, ub=arcs[a]["cap"], vtype=GRB.INTEGER) for a in range(len(arcs))}

m.update()
print("Number of variables:", m.NumVars)

# =====================================================================
# STEP 6: OBJECTIVE FUNCTION (20): min sum over all arcs of cost * flow
# dispatch +1 per bus, service -2 per served flight -> same meaning as (1) in Model I
# =====================================================================
m.setObjective(gp.quicksum(arcs[a]["cost"] * x[a] for a in x), GRB.MINIMIZE)

# =====================================================================
# STEP 7: CONSTRAINTS
# (23) capacity and (24) integrality are already set as variable bounds (Step 5)
# =====================================================================

# Helper lists: which arcs leave / enter each node, and service arcs per flight
out_arcs = {n: [] for n in nodes}
in_arcs = {n: [] for n in nodes}
service_arcs = {i: [] for i in flights}
for a in range(len(arcs)):
    out_arcs[arcs[a]["from"]].append(a)
    in_arcs[arcs[a]["to"]].append(a)
    if arcs[a]["type"] == "service":
        service_arcs[arcs[a]["flight"]].append(a)

# (21) Flow balance: outflow - inflow = supply of node
#      supply = |V| at source s, -|V| at sink t, 0 at all other nodes
for n in nodes:
    if n == "s":
        supply = num_buses
    elif n == "t":
        supply = -num_buses
    else:
        supply = 0
    m.addConstr(gp.quicksum(x[a] for a in out_arcs[n])
                - gp.quicksum(x[a] for a in in_arcs[n]) == supply)

# (22) Each flight is served by at most q_i buses (summed over all its start minutes)
for i in flights:
    m.addConstr(gp.quicksum(x[a] for a in service_arcs[i]) <= flights[i]["q"])

m.update()
print("Number of constraints:", m.NumConstrs)

# =====================================================================
# STEP 8: SOLVE (same as Model I)
# =====================================================================
m.optimize()
if m.Status != GRB.OPTIMAL:
    raise SystemExit(f"No optimal solution, status {m.Status}")
print("Objective value:", m.ObjVal)
print("Runtime (s):", round(m.Runtime, 3))

# =====================================================================
# STEP 9: READ SOLUTION (same output as Model I)
# =====================================================================
flow = {a: round(x[a].X) for a in x}             # integer flow on every arc

# Served / unserved per flight and number of buses used
served = {i: 0 for i in flights}
for a in flow:
    if arcs[a]["type"] == "service":
        served[arcs[a]["flight"]] += flow[a]
unserved = {i: flights[i]["q"] - served[i] for i in flights if served[i] < flights[i]["q"]}
n_buses_used = sum(flow[a] for a in flow if arcs[a]["type"] == "dispatch")

# Routes: split the flow into single buses
# Each bus starts on a dispatch arc and follows arcs with remaining flow until the sink t
remaining = dict(flow)
routes = []
for a in out_arcs["s"]:
    if arcs[a]["type"] != "dispatch":
        continue                                  # skip the virtual arc (unused buses)
    while remaining[a] > 0:                       # one bus per unit of flow
        remaining[a] -= 1
        node, route = arcs[a]["to"], []
        while node != "t":                        # follow the bus until it is back at the depot
            nxt = next(b for b in out_arcs[node] if remaining[b] > 0)
            remaining[nxt] -= 1
            if arcs[nxt]["type"] == "service":
                route.append((arcs[nxt]["flight"], arcs[nxt]["start"]))   # (flight, start time)
            node = arcs[nxt]["to"]
        routes.append(route)

# Output (incl. T_E and L_E for stage 2)
print("\n===== RESULT MODEL II =====")
print("Served:    ", sum(served.values()), "of", sum(f["q"] for f in flights.values()))
print("Unserved (flight: count):", unserved)
print("Buses used:", n_buses_used, "of", num_buses)
for k, route in enumerate(routes, start=1):
    last_flight, last_start = route[-1]
    T_E = last_start + flights[last_flight]["dur"]     # time the bus finishes (stage 2: T_E_v)
    L_E = flights[last_flight]["d"]                    # location where it finishes (stage 2: L_E_v)
    text = " -> ".join(f"{i} @ {s}" for i, s in route)
    print(f"Bus {k}: Depot -> {text} -> Depot   (finished at {T_E} in {L_E})")