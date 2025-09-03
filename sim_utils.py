# sim_utils.py
 
import copy
import os
import random
from collections import deque, defaultdict
from datetime import datetime, timedelta
from typing import Any
from dataclasses import dataclass
import networkx as nx
import osmnx as ox
import numpy as np
import tensorflow as tf
from enum import Enum, auto
from typing import Optional
# Constants
DEFAULT_PLACE = "Pula, Croatia"
DEVICE = "cpu"

# ─── Map & Routing Utilities ─────────────────────────────────────

def load_map(place=DEFAULT_PLACE, network_type='drive'):
    return ox.graph_from_place(place, network_type=network_type)

def shortest_path(graph, origin, destination, weight='length'):
    try:
        return nx.shortest_path(graph, origin, destination, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []

# ─── Robotaxi Agent ──────────────────────────────────────────────
 
class TaxiStatus(Enum):
    IDLE = auto()
    TO_PICKUP = auto()
    TO_DROPOFF = auto()
    CHARGING = auto()
    REBALANCING = auto()
    OFFLINE = auto()

class Robotaxi:
    def __init__(
        self,
        start_node,
        taxi_id=None,
        battery_capacity=100.0,
        charge_rate=1.0,
        consumption_rate=0.5,
        max_idle_steps=50,
    ):
        self.taxi_id = taxi_id or id(self)
        self.current_node = start_node
        self.status = TaxiStatus.IDLE
        self.path = []
        self.request = None

        # Battery management
        self.battery = battery_capacity
        self.battery_capacity = battery_capacity
        self.charge_rate = charge_rate
        self.consumption_rate = consumption_rate

        # Time and performance tracking
        self.idle_steps = 0
        self.max_idle_steps = max_idle_steps
        self.total_distance_traveled = 0
        self.completed_requests = 0

        # Optional fields for strategy
        self.last_action = None
        self.last_reward = 0

    def assign_request(self, request, graph):
        path_to_pickup = shortest_path(graph, self.current_node, request.pickup_node)
        path_to_dropoff = shortest_path(graph, request.pickup_node, request.dropoff_node)
        self.path = path_to_pickup + path_to_dropoff
        self.status = TaxiStatus.TO_PICKUP
        self.request = request
        self.idle_steps = 0

    def step(self):
        if self.status == TaxiStatus.CHARGING:
            self.battery = min(self.battery + self.charge_rate, self.battery_capacity)
            return

        if not self.path:
            if self.status in [TaxiStatus.TO_PICKUP, TaxiStatus.TO_DROPOFF]:
                self.status = TaxiStatus.IDLE
                self.request = None
                self.completed_requests += 1
            else:
                self.idle_steps += 1
            return

        # Move to next node
        self.current_node = self.path.pop(0)
        self.battery = max(self.battery - self.consumption_rate, 0)
        self.total_distance_traveled += 1

        # Battery empty: go to charging
        if self.battery <= 0:
            self.status = TaxiStatus.CHARGING
            self.path = []
            return

        # Update status based on position
        if self.status == TaxiStatus.TO_PICKUP and self.current_node == self.request.pickup_node:
            self.status = TaxiStatus.TO_DROPOFF
        elif self.status == TaxiStatus.TO_DROPOFF and self.current_node == self.request.dropoff_node:
            self.status = TaxiStatus.IDLE
            self.request = None



class TaxiFleet:
    def __init__(self, graph, num_taxis=10, battery=100.0):
        self.graph = graph
        self.taxis = []
        nodes = list(graph.nodes)
        for i in range(num_taxis):
            start_node = random.choice(nodes)
            taxi = Robotaxi(start_node, taxi_id=i, battery=battery)
            self.taxis.append(taxi)

    def get_idle_taxis(self):
        return [taxi for taxi in self.taxis if taxi.status == 'idle']
    
    
    def get_deep_copy(self):
         return copy.deepcopy(self)


# ─── Delivery Request ────────────────────────────────────────────

class DeliveryRequest:
    def __init__(self, pickup_node, dropoff_node, graph, requested_time=None):
        self.pickup_node = pickup_node
        self.dropoff_node = dropoff_node
        self.requested_time = requested_time or datetime.now()
        self.distance = self.compute_distance(graph)

    def compute_distance(self, graph):
        path = shortest_path(graph, self.pickup_node, self.dropoff_node)
        return len(path) if path else float('inf')

# ─── Request Generator ───────────────────────────────────────────

def generate_requests(n: object, graph: object) -> list[DeliveryRequest]:
    base_date = datetime(2025, 7, 11)  # Simulated Friday
    nodes = list(graph.nodes)
    requests: list[DeliveryRequest] = []

    for _ in range(n):
        pickup = random.choice(nodes)
        dropoff = random.choice(nodes)
        while dropoff == pickup:
            dropoff = random.choice(nodes)


        if random.random() < 0.7:
            minutes = random.randint(960, 1140)  # 16:00 to 19:00
        else:
            minutes = random.randint(0, 1439)

        requested_time = base_date + timedelta(minutes=minutes)
        request = DeliveryRequest(pickup, dropoff, graph, requested_time)
        requests.append(request)

    return requests

# ─── Dispatchers ─────────────────────────────────────────────────

class Dispatcher:
    def __init__(self, strategy="nearest"):
        self.strategy = strategy

    def assign(self, taxis, requests, graph):
        assignments = []
        idle_taxis = [t for t in taxis if t.status == 'idle']
        for req in requests:
            best = None
            best_dist = float('inf')
            for taxi in idle_taxis:
                path = shortest_path(graph, taxi.current_node, req.pickup_node)
                dist = len(path)
                if 0 < dist < best_dist:
                    best = taxi
                    best_dist = dist
            if best:
                assignments.append((best, req))
                idle_taxis.remove(best)
        return assignments

# ─── Simulation Runner ───────────────────────────────────────────

@dataclass
class SimulationRunResult:
    avg_wait_time: float
    total_requests: int
    taxis: list[Robotaxi]
    max_steps: int

    def __post_init__(self):
        if self.total_requests == 0:
            self.avg_wait_time = self.max_steps
        else:
            self.avg_wait_time = self.avg_wait_time / self.total_requests if self.total_requests > 0 else self.max_steps


class Simulation:
    def __init__(self, dispatcher, graph, seed=None):
        self.dispatcher = dispatcher
        self.graph = graph
        if seed is not None:
            random.seed(seed)

    def run(self, taxis, requests=None, max_steps=1000):
        num_taxis = len(taxis)
        start_nodes = random.sample(list(self.graph.nodes), num_taxis)

        # Build request schedule: {step -> [requests]}
        request_schedule = defaultdict(list)
        issued = {}
        for req in requests:
            minutes_since_midnight = req.requested_time.hour * 60 + req.requested_time.minute
            time_step = max(0, minutes_since_midnight - 960)  # offset to simulate 16:00 as step 0
            request_schedule[time_step].append(req)
            issued[id(req)] = time_step

        time = 0
        wait_times = []
        pending = []

        while time < max_steps:
            # Inject requests scheduled for this time step
            pending += request_schedule.get(time, [])

            # Assign requests
            assignments = self.dispatcher.assign(taxis, pending, self.graph)
            for taxi, req in assignments:
                taxi.assign_request(req, self.graph)
                wait_times.append(time - issued[id(req)])
                pending.remove(req)

            for taxi in taxis:
                taxi.step()

            time += 1


        return SimulationRunResult(
            avg_wait_time=sum(wait_times),
            total_requests=len(wait_times),
            taxis=taxis,
            max_steps=max_steps
        )

# ─── DQN Dispatcher Placeholder ──────────────────────────────────

class DQNModel(tf.keras.Model):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.dense1 = tf.keras.layers.Dense(128, activation='relu')
        self.dense2 = tf.keras.layers.Dense(128, activation='relu')
        self.output_layer = tf.keras.layers.Dense(action_size, activation=None)

    def build(self, input_shape):
        # This ensures layers are built with correct input dimensions
        self.dense1.build(input_shape)
        self.dense2.build(self.dense1.compute_output_shape(input_shape))
        self.output_layer.build(self.dense2.compute_output_shape(input_shape))
        super().build(input_shape)  # Important: set self.built = True


    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        return self.output_layer(x)

class AIDispatcher(Dispatcher):
    def __init__(self, state_size, action_size, epsilon=1.0):
        super().__init__(strategy="dqn")
        self.state_size = state_size
        self.model = DQNModel(state_size, action_size)
        self.model.build(input_shape=(None, state_size))
        self.epsilon = epsilon
        self.action_size = action_size
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        self.loss_fn = tf.keras.losses.MeanSquaredError()
        self.memory = deque(maxlen=10000)
        self.batch_size = 64
        self.gamma = 0.95
        self.state_encoder = self.default_encoder


    def default_encoder(self, taxis, requests, graph):
        return np.random.rand(1, self.state_size)

    def select_action(self, state):
        if np.random.rand() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)
        q_values = self.model(state_tensor)
        return int(tf.argmax(q_values[0]).numpy())

    def assign(self, taxis, requests, graph):
        state = self.state_encoder(taxis, requests, graph)
        action_index = self.select_action(state)
        reward = 1.0  # Placeholder
        next_state = self.state_encoder(taxis, requests, graph)
        self.memory.append((state, action_index, reward, next_state))
        self.train_step()
        return super().assign(taxis, requests, graph)

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states = zip(*batch)
        states = tf.convert_to_tensor(np.vstack(states), dtype=tf.float32)
        next_states = tf.convert_to_tensor(np.vstack(next_states), dtype=tf.float32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        with tf.GradientTape() as tape:
            q_values = self.model(states)
            indices = tf.stack([tf.range(self.batch_size), actions], axis=1)
            selected_q = tf.gather_nd(q_values, indices)
            next_q = self.model(next_states)
            max_next_q = tf.reduce_max(next_q, axis=1)
            target_q = rewards + self.gamma * max_next_q
            loss = self.loss_fn(target_q, selected_q)
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        self.epsilon = max(0.1, self.epsilon * 0.995)




