# file: simulation_ai.py
import numpy as np
import networkx as nx
from sim import Taxi
from ai_model import DispatchModel

class SimulationAI:
    def __init__(self, taxis, graph, requests):
        self.G = graph
        self.nodes = list(graph.nodes)
        self.taxis = taxis
        self.requests = list(requests)  # copy so each sim runs independently
        self.time = 0
        self.wait_times = []
        self.deadheading = 0
        self.total_distance = 0
        self.model = DispatchModel(len(taxis))
        self.states, self.actions = [], []

    def distance(self, a, b):
        try:
            return nx.shortest_path_length(self.G, a, b, weight="length")
        except nx.NetworkXNoPath:
            return float("inf")

    def get_state(self, req):
        taxi_dists = []
        for taxi in self.taxis:
            d = self.distance(taxi.node, req.pickup)
            taxi_dists.append(min(d, 10000)/10000)
        return np.array(taxi_dists + [hash(req.pickup)%1000/1000, hash(req.dropoff)%1000/1000])

    def step_ai(self):
        if not self.requests:
            return
        req = self.requests.pop(0)
        state = self.get_state(req)
        action = self.model.predict_action(state)
        chosen_taxi = self.taxis[action]
        d_pickup = self.distance(chosen_taxi.node, req.pickup)
        d_trip = self.distance(req.pickup, req.dropoff)
        self.wait_times.append(d_pickup)
        self.deadheading += d_pickup
        self.total_distance += d_pickup + d_trip
        chosen_taxi.node = req.dropoff
        chosen_taxi.battery -= (d_pickup + d_trip)
        self.states.append(state)
        self.actions.append(action)

    def run_ai(self):
        while self.requests:
            self.time += 1
            self.step_ai()
        self.model.train(self.states, self.actions)
        avg_wait = sum(self.wait_times)/len(self.wait_times) if self.wait_times else 0
        deadhead_pct = self.deadheading/self.total_distance if self.total_distance > 0 else 0
        return avg_wait, self.deadheading, deadhead_pct
