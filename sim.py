# file: simulation.py
import random
import networkx as nx
import osmnx as ox

class Taxi:
    def __init__(self, taxi_id, node, battery=100):
        self.id = taxi_id
        self.node = node
        self.battery = battery
        self.busy = False

class Request:
    def __init__(self, req_id, pickup, dropoff, time):
        self.id = req_id
        self.pickup = pickup
        self.dropoff = dropoff
        self.time = time

class Simulation:
    def __init__(self, taxis, graph, requests):
        self.G = graph
        self.nodes = list(graph.nodes)
        self.taxis = taxis
        self.requests = list(requests)  # copy so each sim runs independently
        self.time = 0
        self.wait_times = []
        self.deadheading = 0
        self.total_distance = 0

    def distance(self, a, b):
        try:
            return nx.shortest_path_length(self.G, a, b, weight="length")
        except nx.NetworkXNoPath:
            return float("inf")

    def step_rule_based(self):
        if not self.requests:
            return
        req = self.requests.pop(0)
        best_taxi, best_dist = None, float("inf")
        for taxi in self.taxis:
            if not taxi.busy:
                d = self.distance(taxi.node, req.pickup)
                if d < best_dist:
                    best_taxi, best_dist = taxi, d
        if best_taxi:
            self.wait_times.append(best_dist)
            self.deadheading += best_dist
            trip_dist = self.distance(req.pickup, req.dropoff)
            self.total_distance += best_dist + trip_dist
            best_taxi.node = req.dropoff
            best_taxi.battery -= (best_dist + trip_dist)

    def run_rule_based(self):
        while self.requests:
            self.time += 1
            self.step_rule_based()
        avg_wait = sum(self.wait_times)/len(self.wait_times) if self.wait_times else 0
        deadhead_pct = self.deadheading/self.total_distance if self.total_distance > 0 else 0
        return avg_wait, self.deadheading, deadhead_pct
