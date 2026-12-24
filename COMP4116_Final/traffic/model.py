"""Load a directed network. Flows and capacities use vehicles/hour throughout."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import networkx as nx


@dataclass(frozen=True)
class Road:
    id: str
    source: str
    target: str
    road_type: str
    free_flow_minutes: float
    capacity_vehicles_per_hour: float
    toll_candidate: bool = False


@dataclass(frozen=True)
class Demand:
    origin: str
    destination: str
    vehicles_per_hour: float
    traveler_class: str = "all"
    value_of_time_dollars_per_hour: Optional[float] = None


@dataclass
class Network:
    graph: nx.DiGraph
    roads: List[Road]
    demand: List[Demand]
    value_of_time_dollars_per_hour: float = 20.0
    bpr_alpha: float = 0.15
    bpr_beta: float = 4.0


def traveler_groups(network):
    """Return stable class order, positive values of time, and each class's OD rows."""
    groups = {}
    for item in network.demand:
        name = item.traveler_class
        value = network.value_of_time_dollars_per_hour if item.value_of_time_dollars_per_hour is None else item.value_of_time_dollars_per_hour
        if not isinstance(name, str) or not name or not math.isfinite(value) or value <= 0:
            raise ValueError("Each traveler class needs a nonempty name and positive finite value of time.")
        if name in groups and groups[name][0] != value:
            raise ValueError("A traveler_class must use one consistent value of time.")
        if name not in groups:
            groups[name] = (value, [])
        groups[name][1].append(item)
    return [(name, groups[name][0], groups[name][1]) for name in sorted(groups)]


def uses_traveler_classes(network):
    return any(item.traveler_class != "all" or item.value_of_time_dollars_per_hour is not None for item in network.demand)


def load_network(path: Path) -> Network:
    data = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.DiGraph()
    for node in data["nodes"]:
        if node["id"] in graph:
            raise ValueError("Node IDs must be unique.")
        position = node["position"]
        if len(position) != 2 or not all(math.isfinite(v) for v in position):
            raise ValueError("Each node needs two finite position coordinates.")
        graph.add_node(node["id"], position=position)
    roads = [Road(**edge) for edge in data["edges"]]
    if not roads or len({road.id for road in roads}) != len(roads):
        raise ValueError("Provide roads with unique IDs.")
    for index, road in enumerate(roads):
        if road.source not in graph or road.target not in graph:
            raise ValueError("Road endpoints must be declared nodes.")
        if road.source == road.target or graph.has_edge(road.source, road.target):
            raise ValueError("Use distinct directed edges; split parallel roads with intermediate nodes.")
        values = (road.free_flow_minutes, road.capacity_vehicles_per_hour)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Road travel times and hourly capacities must be positive and finite.")
        if road.road_type not in {"highway", "arterial", "connector"}:
            raise ValueError("road_type must be highway, arterial, or connector.")
        graph.add_edge(road.source, road.target, index=index)
    demand = [Demand(**item) for item in data["demand"]]
    if not demand:
        raise ValueError("Provide at least one origin-destination demand.")
    for item in demand:
        if not math.isfinite(item.vehicles_per_hour) or item.vehicles_per_hour <= 0:
            raise ValueError("Hourly demand must be positive and finite.")
        if item.origin == item.destination:
            raise ValueError("Demand endpoints must differ.")
        if item.origin not in graph or item.destination not in graph:
            raise ValueError("Demand endpoints must be declared nodes.")
        if not nx.has_path(graph, item.origin, item.destination):
            raise ValueError("Every demand needs a directed route to its destination.")
    network = Network(
        graph, roads, demand,
        data.get("value_of_time_dollars_per_hour", 20.0),
        data.get("bpr_alpha", 0.15), data.get("bpr_beta", 4.0),
    )
    vot, alpha, beta = (network.value_of_time_dollars_per_hour,
                        network.bpr_alpha, network.bpr_beta)
    if not all(math.isfinite(v) for v in (vot, alpha, beta)) or vot <= 0 or alpha < 0 or beta < 1:
        raise ValueError("Require finite value of time > 0, BPR alpha >= 0, beta >= 1.")
    traveler_groups(network)
    return network
