"""
Model I answers the question:
Given a fixed number of buses, how many flights can be served on time,
and which bus serves which flights in which order?

PURPOSE
-------
A fixed fleet of |V| identical ferry vehicles (apron buses) must serve
flights parked at remote stands. Not all flights can be served on time.
Model I decides
  (1) which flights are served on time,
  (2) the route of each vehicle (sequence of flights it serves),
  (3) the service start time of each served flight within its window.
Flights not served on time are passed to stage 2 (Models IV/V, delay).
"""

import gurobipy as gp
from gurobipy import GRB

# STEP 1: Instances

# (a) test instance (will be deleted once the real instances work)

num_buses = 1
#q = buses needed
#E/L = earliest/latest service start
#dur = service duration, p/d = start/end location of service

flights = {
    "A": {"q" : 1, "E": 0, "L": 2, "dur": 10, "p": "S1", "d": "T"},
    "B": {"q": 1, "E": 14, "L": 15, "dur": 10, "p": "T", "d": "S2"},
    "C": {"q": 1, "E": 16, "L": 18, "dur": 10, "p": "S1", "d": "T"},
}

# Travel times between locations in minutes (for now 5)
locations = ["S1", "S2", "T"]
travel ={(a, b): 5 for a in locations for b in locations} #Fahrzeit für jedes Ortspaar

# (b) Real Instances from Generator
# flights, travel, num_buses = load_data("data/...")

# STEP 2: Virtual flights
# Each real flight i is split into q_i virtual flights (i, 0), ..., (i, q_i - 1).
# Each virtual flight needs exactly one bus.
# What jobs exists, Gurobi will later solve whether each of these jobs can be actually served

V_flights = []
for i in flights:
    for r in range(flights[i]["q"]): # how many buses flight i requires, one virtual flight per required bus
        V_flights.append((i, r)) # adds virtual flight as tuple (flight name, index)

print(V_flights) # entfernen wenn echte Instanzen kommen

# STEP 3: Arcs
# An arc (vi, vj) means: a bus could serve job vj directly after job vi.
# Whether an arc is actually used is decided by the model (variable x).
def travel_time(i, j):
    """Travel time t_ij from the end location of flight i to the start location of flight j."""
    return travel[(flights[i]["d"], flights[j]["p"])]

arcs = []
for vi in V_flights:                    # job the bus comes from
    for vj in V_flights:                # job the bus goes to next
        if vi[0] != vj[0]:              # only jobs of DIFFERENT real flights
            arcs.append((vi, vj))       # add arc as tuple (from-job, to-job)

print(len(arcs))
print(arcs) # entfernen wenn echte Instanzen kommen

# Step 4: Create Model
m = gp.Model("Model_I")

# Step 5: Variables
# x[vi, vj] = 1 if bus serves job vj directly after job vi, binary
# x0[vi] = 1 if bus leaves depot to serve vi first, binary
# xQ [vi] = 1 if bus returns to depot after serving vi, binary
# t[vi] = service start time of vi, continuous

x  = {(vi, vj): m.addVar(vtype=GRB.BINARY) for (vi, vj) in arcs}   # bus goes from vi directly to vj
x0 = {vi: m.addVar(vtype=GRB.BINARY) for vi in V_flights}          # bus starts at depot and serves vi first
xQ = {vi: m.addVar(vtype=GRB.BINARY) for vi in V_flights}          # bus returns to depot after vi
t  = {vi: m.addVar(lb=flights[vi[0]]["E"], ub=flights[vi[0]]["L"])  # start time of vi within [E_i, L_i]
      for vi in V_flights}

m.update()
print("Number of variables:", m.NumVars)

# Step 6: Objective function
served     = gp.quicksum(x.values()) + gp.quicksum(xQ.values())
dispatched = gp.quicksum(x0.values())

m.setObjective(-2 * served + 1 * dispatched, GRB.MINIMIZE)

# Step 7: Constraints

# (2) At most |V| buses leave the airport
m.addConstr(gp.quicksum(x0.values()) <= num_buses, name="max_buses")
# (3) Each job is served at most once
for vi in V_flights:
    out_flow = gp.quicksum(x[a] for a in arcs if a[0] == vi) + xQ[vi]
    m.addConstr(out_flow <= 1, name=f"serve_once_{vi[0]}{vi[1]}")
# (4) Flow balance: a bus that arrives at a job also leaves it
for vi in V_flights:
    out_flow = gp.quicksum(x[a] for a in arcs if a[0] == vi) + xQ[vi]
    in_flow  = gp.quicksum(x[a] for a in arcs if a[1] == vi) + x0[vi]
    m.addConstr(out_flow == in_flow, name=f"flow_{vi[0]}{vi[1]}")

# (9) Time compatibility: if vj follows vi, the bus must reach vj in time
#     t_vi + dur_i + t_ij <= t_vj + M * (1 - x[vi, vj])
for (vi, vj) in arcs:
    i, j = vi[0], vj[0]                                    # real flights
    dur_i = flights[i]["dur"]
    t_ij  = travel_time(i, j)
    M     = flights[i]["L"] + dur_i + t_ij - flights[j]["E"]   # smallest valid big-M
    m.addConstr(t[vi] + dur_i + t_ij <= t[vj] + M * (1 - x[vi, vj]),
                name=f"time_{vi[0]}{vi[1]}_{vj[0]}{vj[1]}")

m.update()
print("Number of constraints:", m.NumConstrs)

# Step 8: Solve the Model
m.optimize()
if m.Status == GRB.OPTIMAL:
    print("Objective value:", m.ObjVal)
else:
    print("No optimal solution, status:", m.Status)

# Step 9: Read the solution, important for the upcoming models
# Served / unserved jobs: served, if outgoing arc exists
served_jobs = []
for vi in V_flights:
    out_value = sum(x[a].X for a in arcs if a[0] == vi) + xQ[vi].X
    if out_value > 0.5:
        served_jobs.append(vi)

unserved_jobs = [vi for vi in V_flights if vi not in served_jobs]

# number of buses used
n_buses_used = sum(1 for vi in V_flights if x0[vi].X > 0.5)

# Routes: start at each job a bus leaves the depot for, then follow the arcs
routes = []
for vi in V_flights:
    if x0[vi].X > 0.5:                          # a bus starts here
        route = []
        current = vi
        while current is not None:
            route.append((current, t[current].X))   # (job, start time)
            next_job = None
            for (a, b) in arcs:                 # find the arc leaving the current job
                if a == current and x[a, b].X > 0.5:
                    next_job = b
            current = next_job                  # None -> bus returns to the depot
        routes.append(route)

# Output
print("\n===== RESULT MODEL I =====")
print("Served jobs:  ", len(served_jobs), "of", len(V_flights))
print("Unserved jobs:", unserved_jobs)
print("Buses used:   ", n_buses_used, "of", num_buses)
for k, route in enumerate(routes, start=1):
    text = " -> ".join(f"{job[0]}{job[1]} @ {start:.0f}" for job, start in route)
    print(f"Bus {k}: Depot -> {text} -> Depot")
