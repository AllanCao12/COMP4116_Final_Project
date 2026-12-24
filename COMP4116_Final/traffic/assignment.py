"""Homogeneous Wardrop assignment using the standard Frank-Wolfe algorithm.

This computes selfish routing, not the system-optimal traffic allocation.
Fixed tolls enter route costs but never count as physical travel time.
"""

from dataclasses import dataclass
from collections import defaultdict
from time import perf_counter
from typing import Dict, Optional

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from traffic.model import Network, uses_traveler_classes


@dataclass
class Assignment:
    flows: np.ndarray
    travel_minutes: np.ndarray
    toll_dollars: np.ndarray
    relative_gap: float
    iterations: int
    converged: bool
    class_flows: Optional[np.ndarray] = None
    class_ids: Optional[tuple] = None
    class_values_of_time: Optional[np.ndarray] = None
    class_relative_gaps: Optional[np.ndarray] = None


def warm_flows(result):
    return result.flows if result.class_flows is None else result.class_flows


def travel_times(network: Network, flows: np.ndarray) -> np.ndarray:
    free = np.array([road.free_flow_minutes for road in network.roads])
    capacity = np.array([road.capacity_vehicles_per_hour for road in network.roads])
    return free * (1 + network.bpr_alpha * (flows / capacity) ** network.bpr_beta)


def shortest_path_load(network: Network, costs: np.ndarray) -> np.ndarray:
    for source, target, attributes in network.graph.edges(data=True):
        attributes["cost"] = float(costs[attributes["index"]])
    loaded = np.zeros(len(network.roads))
    by_origin = defaultdict(list)
    for demand in network.demand:
        by_origin[demand.origin].append(demand)
    for origin, demands in by_origin.items():
        predecessors = None
        if len(demands) > 1:
            predecessors, _ = nx.dijkstra_predecessor_and_distance(network.graph, origin, weight="cost")
        for demand in demands:
            if predecessors is None:
                path = nx.shortest_path(network.graph, origin, demand.destination, weight="cost")
            else:
                if demand.destination not in predecessors:
                    raise nx.NetworkXNoPath(f"No path from {origin} to {demand.destination}")
                path = [demand.destination]
                while path[-1] != origin:
                    path.append(predecessors[path[-1]][0])
                path.reverse()
            for source, target in zip(path, path[1:]):
                loaded[network.graph[source][target]["index"]] += demand.vehicles_per_hour
    return loaded


class ShortestPathLoader:
    """Batch C-backed Dijkstra for larger OD matrices; identical flow-loading rule."""

    def __init__(self, network, use_sparse=None):
        self.network = network
        self.use_sparse = len(network.demand) > 3 if use_sparse is None else use_sparse
        if not self.use_sparse:
            return
        nodes = list(network.graph)
        indices = {node: index for index, node in enumerate(nodes)}
        self.size = len(nodes)
        sources = np.array([indices[road.source] for road in network.roads], dtype=np.int32)
        targets = np.array([indices[road.target] for road in network.roads], dtype=np.int32)
        self.order = np.lexsort((targets, sources))
        self.columns = targets[self.order]
        self.indptr = np.concatenate(([0], np.cumsum(np.bincount(sources, minlength=self.size)))).astype(np.int32)
        by_origin = defaultdict(list)
        for demand in network.demand:
            by_origin[indices[demand.origin]].append((indices[demand.destination], demand.vehicles_per_hour))
        self.origins = list(by_origin)
        self.groups = list(by_origin.values())
        self.edge_index = {(source, target): index for index, (source, target) in enumerate(zip(sources, targets))}

    def load(self, costs):
        if not self.use_sparse:
            return shortest_path_load(self.network, costs)
        matrix = csr_matrix((costs[self.order], self.columns, self.indptr), shape=(self.size, self.size))
        _, predecessors = dijkstra(matrix, directed=True, indices=self.origins, return_predecessors=True)
        loaded = np.zeros(len(self.network.roads))
        for row, (origin, demands) in enumerate(zip(self.origins, self.groups)):
            for destination, demand in demands:
                target = destination
                while target != origin:
                    source = int(predecessors[row, target])
                    if source < 0:
                        raise nx.NetworkXNoPath("An OD pair has no directed route.")
                    loaded[self.edge_index[source, target]] += demand
                    target = source
        return loaded


def assign_traffic(
    network: Network,
    tolls: Optional[Dict[str, float]] = None,
    tolerance: float = 1e-7,
    max_iterations: int = 10000,
    progress_every: int = 0,
    initial_flows: Optional[np.ndarray] = None,
) -> Assignment:
    if uses_traveler_classes(network):
        from traffic.multiclass import assign_multiclass
        return assign_multiclass(network, tolls, tolerance, max_iterations, progress_every, initial_flows)
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Use a positive tolerance and iteration limit.")
    if progress_every < 0:
        raise ValueError("progress_every must be nonnegative; use 0 for no progress output.")
    started = perf_counter()
    tolls = {} if tolls is None else tolls
    candidates = {road.id for road in network.roads if road.toll_candidate}
    if set(tolls) - candidates:
        raise ValueError("Tolls must refer to road IDs marked toll_candidate.")
    if any(not np.isfinite(value) or value < 0 for value in tolls.values()):
        raise ValueError("Tolls must be finite, nonnegative dollars per vehicle.")
    dollars = np.array([tolls.get(road.id, 0.0) for road in network.roads])
    toll_minutes = 60 * dollars / network.value_of_time_dollars_per_hour
    # The city network has thousands of edges. Build these fixed arrays once,
    # rather than rebuilding them at every line-search evaluation.
    free = np.array([road.free_flow_minutes for road in network.roads])
    capacity = np.array([road.capacity_vehicles_per_hour for road in network.roads])

    def times_at(volume):
        return free * (1 + network.bpr_alpha * (volume / capacity) ** network.bpr_beta)

    router = ShortestPathLoader(network)
    if initial_flows is None:
        flows = router.load(free + toll_minutes)
    else:
        # Used only for warm starts from this same network and OD matrix.
        # The caller must preserve OD feasibility; aggregate balance is checked
        # here but cannot by itself certify a multi-commodity decomposition.
        flows = np.asarray(initial_flows, dtype=float).copy()
        if flows.shape != free.shape or not np.all(np.isfinite(flows)) or np.any(flows < 0):
            raise ValueError("Initial flows must be a finite, nonnegative vector matching the road array.")
        balance = defaultdict(float)
        expected = defaultdict(float)
        for road, flow in zip(network.roads, flows):
            balance[road.source] += flow
            balance[road.target] -= flow
        for item in network.demand:
            expected[item.origin] += item.vehicles_per_hour
            expected[item.destination] -= item.vehicles_per_hour
        scale = max(1.0, sum(item.vehicles_per_hour for item in network.demand))
        if any(abs(balance[node] - expected[node]) > 1e-8 * scale for node in network.graph):
            raise ValueError("Initial flows do not conserve this network's demand.")
    for iteration in range(max_iterations + 1):
        times = times_at(flows)
        costs = times + toll_minutes
        alternative = router.load(costs)
        current_cost = float(np.sum(flows * costs))
        gap = max(0.0, float(np.sum((flows - alternative) * costs))) / current_cost
        if progress_every and (iteration % progress_every == 0 or gap <= tolerance or iteration == max_iterations):
            print(f"[{perf_counter() - started:.1f}s] Iteration {iteration:,}/{max_iterations:,} | "
                  f"relative gap: {gap:.3e} | target: {tolerance:.1e}", flush=True)
        if gap <= tolerance or iteration == max_iterations:
            return Assignment(flows, times, dollars, gap, iteration, gap <= tolerance)
        direction = alternative - flows

        # Exact one-dimensional line search for the convex Beckmann potential.
        # Its derivative along the feasible direction is d . generalized_cost(x + step*d).
        if np.sum(direction * (times_at(alternative) + toll_minutes)) <= 0:
            step = 1.0
        else:
            lower, upper = 0.0, 1.0
            for _ in range(50):
                middle = (lower + upper) / 2
                derivative = np.sum(direction * (times_at(flows + middle * direction) + toll_minutes))
                if derivative > 0:
                    upper = middle
                else:
                    lower = middle
            step = (lower + upper) / 2
        flows += step * direction
    raise RuntimeError("Unreachable assignment state.")
