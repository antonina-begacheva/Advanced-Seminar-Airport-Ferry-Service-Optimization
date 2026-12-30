"""
Shared data for Model I and Model II.
Both models get the same three objects:
  flights   = {flight_id: {"q", "E", "L", "dur", "p", "d"}}
  travel    = {(from_location, to_location): minutes}
  num_buses = number of available buses |V|
"""
import csv
from pathlib import Path


def test_instance():
    """Small hand-made instance. Known optimum with 1 bus: 2 flights served, objective -3."""
    num_buses = 1

    # q = buses needed, E/L = earliest/latest service start,
    # dur = service duration, p/d = start/end location of the service
    flights = {
        "A": {"q": 1, "E": 0,  "L": 2,  "dur": 10, "p": "S1", "d": "T"},
        "B": {"q": 1, "E": 14, "L": 15, "dur": 10, "p": "T",  "d": "S2"},
        "C": {"q": 1, "E": 16, "L": 18, "dur": 10, "p": "S1", "d": "T"},
    }

    # Travel times between locations in minutes (for now: always 5)
    locations = ["S1", "S2", "T"]
    travel = {(a, b): 5 for a in locations for b in locations}

    return flights, travel, num_buses


def load_data(data_dir, num_buses, use_theta=True):
    """
    Reads one instance of Antonina's generator (Generation.py).
    Expects in data_dir: flights.csv and travel_time_matrix.csv

    use_theta=True : windows [E_i, L_i] incl. flight uncertainty (paper (13)-(16))
    use_theta=False: original windows [e_i, l_i] without uncertainty (for Num2_US, Table 8)

    Returns the same format as test_instance():
      flights   = {flight_id: {"q", "E", "L", "dur", "p", "d"}}
      travel    = {(from_location, to_location): minutes}
      num_buses = number of available buses |V|
    """
    data_dir = Path(data_dir)

    # Flights: one row = one flight that needs buses (set F)
    flights = {}
    with open(data_dir / "flights.csv", newline="") as f:
        for row in csv.DictReader(f):
            if use_theta:
                E, L = int(row["E_i"]), int(row["L_i"])
            else:
                E, L = int(row["earliest_start"]), int(row["latest_start"])
            flights[row["flight_id"]] = {
                "q":   int(row["q_i"]),
                "E":   E,
                "L":   L,
                "dur": int(row["duration"]),
                "p":   row["start_location"],
                "d":   row["end_location"],
            }

    # Travel times: first row = target locations, first column = start location
    travel = {}
    with open(data_dir / "travel_time_matrix.csv", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)[1:]
        for row in reader:
            for to_loc, value in zip(header, row[1:]):
                travel[(row[0], to_loc)] = int(float(value))

    return flights, travel, num_buses


def travel_time(flights, travel, i, j):
    """Travel time t_ij from the end location of flight i to the start location of flight j."""
    return travel[(flights[i]["d"], flights[j]["p"])]