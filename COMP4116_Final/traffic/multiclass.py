"""Class-specific Wardrop routing with shared congestion and different time values.

Minimize sum_e integral_0^X_e t_e(s) ds + sum_ke f_ke * 60*p_e/v_k.
The gradient for a class is its travel time plus its own toll in minutes.
Every class conserves its OD demand, and every class must meet the gap target.
"""

from collections import defaultdict
from dataclasses import replace
from time import perf_counter

import numpy as np

from traffic.assignment import Assignment, ShortestPathLoader
from traffic.model import traveler_groups


def assign_multiclass(network, tolls=None, tolerance=1e-7, max_iterations=10000,
                      progress_every=0, initial_flows=None):
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1 or progress_every < 0:
        raise ValueError("Use positive tolerance/iteration limit and a nonnegative progress interval.")
    tolls = {} if tolls is None else tolls
    if set(tolls) - {road.id for road in network.roads if road.toll_candidate}:
        raise ValueError("Tolls must refer to road IDs marked toll_candidate.")
    if any(not np.isfinite(value) or value < 0 for value in tolls.values()):
        raise ValueError("Tolls must be finite and nonnegative.")
    groups = traveler_groups(network)
    values = np.array([group[1] for group in groups])
    routers = [ShortestPathLoader(replace(network, demand=group[2])) for group in groups]
    dollars = np.array([tolls.get(road.id, 0.0) for road in network.roads])
    minutes = 60 * dollars[None, :] / values[:, None]
    free = np.array([road.free_flow_minutes for road in network.roads])
    capacity = np.array([road.capacity_vehicles_per_hour for road in network.roads])

    def times_at(total):
        return free * (1 + network.bpr_alpha * (total / capacity) ** network.bpr_beta)

    if initial_flows is None:
        flows = np.stack([router.load(free + price) for router, price in zip(routers, minutes)])
    else:
        flows = np.asarray(initial_flows, dtype=float).copy()
        if flows.shape != minutes.shape or not np.all(np.isfinite(flows)) or np.any(flows < 0):
            raise ValueError("Multiclass warm starts require a finite, nonnegative class-by-road flow matrix; aggregate flows alone cannot certify class feasibility.")
        for class_flows, (_, _, demands) in zip(flows, groups):
            balance, expected = defaultdict(float), defaultdict(float)
            for road, flow in zip(network.roads, class_flows):
                balance[road.source] += flow
                balance[road.target] -= flow
            for item in demands:
                expected[item.origin] += item.vehicles_per_hour
                expected[item.destination] -= item.vehicles_per_hour
            scale = max(1.0, sum(item.vehicles_per_hour for item in demands))
            if any(abs(balance[node] - expected[node]) > 1e-8 * scale for node in network.graph):
                raise ValueError("Initial class flows do not conserve that class's demand.")
    started = perf_counter()
    for iteration in range(max_iterations + 1):
        total = flows.sum(axis=0)
        times = times_at(total)
        costs = times[None, :] + minutes
        alternative = np.stack([router.load(cost) for router, cost in zip(routers, costs)])
        current = np.sum(flows * costs, axis=1)
        gaps = np.maximum(0.0, np.sum((flows - alternative) * costs, axis=1)) / current
        gap = float(gaps.max())
        if progress_every and (iteration % progress_every == 0 or gap <= tolerance or iteration == max_iterations):
            print(f"[{perf_counter()-started:.1f}s] Multiclass iteration {iteration}/{max_iterations}; max class gap {gap:.3e}", flush=True)
        if gap <= tolerance or iteration == max_iterations:
            return Assignment(total, times, dollars, gap, iteration, gap <= tolerance,
                              flows, tuple(group[0] for group in groups), values, gaps)
        direction = alternative - flows
        total_direction = direction.sum(axis=0)
        toll_derivative = float(np.sum(direction * minutes))

        def derivative(step):
            return float(np.sum(total_direction * times_at(total + step * total_direction))) + toll_derivative

        if derivative(1) <= 0:
            step = 1.0
        else:
            lower, upper = 0.0, 1.0
            for _ in range(50):
                middle = (lower + upper) / 2
                if derivative(middle) > 0:
                    upper = middle
                else:
                    lower = middle
            step = (lower + upper) / 2
        flows += step * direction
    raise RuntimeError("Unreachable multiclass assignment state.")
