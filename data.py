"""
Shared data for Model I and Model II.
Both models get the same three objects:
  flights   = {flight_id: {"q", "E", "L", "dur", "p", "d"}}
  travel    = {(from_location, to_location): minutes}
  num_buses = number of available buses |V|
"""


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


def load_data(data_dir, num_buses):
    """
    PLACEHOLDER - will be replaced once Antonina's instance file is ready.

    #TO DO: Agree with Antonina on
      - file name(s) and format (CSV? JSON?)
      - column names and time unit (minutes?)
      - are E and L already incl. theta (uncertainty)?

    MUST RETURN (same format as test_instance()):
      flights   = {flight_id: {"q": int, "E": int, "L": int, "dur": int, "p": str, "d": str}}
      travel    = {(from_location, to_location): int minutes}   # for ALL locations used in flights
      num_buses = int
    """
    raise NotImplementedError("load_data() is not implemented yet - use test_instance() for now")


def travel_time(flights, travel, i, j):
    """Travel time t_ij from the end location of flight i to the start location of flight j."""
    return travel[(flights[i]["d"], flights[j]["p"])]