# file: main.py
import random
import osmnx as ox
from sim import Simulation, Taxi, Request
from simulation_ai import SimulationAI

# Prepare common environment
place = "Pula, Croatia"
G = ox.graph_from_place(place, network_type="drive")
nodes = list(G.nodes)

# Generate identical taxis
num_taxis = 3
initial_taxis = [Taxi(i, random.choice(nodes)) for i in range(num_taxis)]

# Generate identical requests
requests = []
for i in range(20):
    pickup = random.choice(nodes)
    dropoff = random.choice(nodes)
    requests.append(Request(i, pickup, dropoff, time=i))

# Run rule-based
taxis_rb = [Taxi(t.id, t.node, t.battery) for t in initial_taxis]
sim = Simulation(taxis_rb, G, requests)
avg_wait, deadheading, deadhead_pct = sim.run_rule_based()
print("Rule-based:", avg_wait, deadheading, deadhead_pct)

# Run AI-based
taxis_ai = [Taxi(t.id, t.node, t.battery) for t in initial_taxis]
sim_ai = SimulationAI(taxis_ai, G, requests)
avg_wait_ai, deadheading_ai, deadhead_pct_ai = sim_ai.run_ai()
print("AI-based:", avg_wait_ai, deadheading_ai, deadhead_pct_ai)
