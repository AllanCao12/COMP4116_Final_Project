"""Shared physical travel-time and congestion-delay metrics for policy comparisons."""

import numpy as np

from traffic.assignment import assign_traffic


def assignment_metrics(network, result):
    """Toll payments affect route choice, but never count as physical travel time."""
    free = np.array([road.free_flow_minutes for road in network.roads])
    arterial = np.array([road.road_type == "arterial" for road in network.roads])
    delay = result.flows * (result.travel_minutes - free)
    demand = sum(item.vehicles_per_hour for item in network.demand)
    total_time = float(np.dot(result.flows, result.travel_minutes))
    metrics = {
        "demand_vehicles_per_hour": demand,
        "total_travel_vehicle_minutes_per_hour": total_time,
        "average_trip_minutes": total_time / demand,
        "total_delay_vehicle_minutes_per_hour": float(delay.sum()),
        "arterial_delay_vehicle_minutes_per_hour": float(delay[arterial].sum()),
        "toll_revenue_dollars_per_hour": float(np.dot(result.flows, result.toll_dollars)),
        "relative_gap": result.relative_gap,
        "iterations": result.iterations,
        "converged": result.converged,
    }
    if result.class_flows is not None:
        classes = []
        for name, value, flows, gap in zip(result.class_ids, result.class_values_of_time, result.class_flows, result.class_relative_gaps):
            volume = sum(item.vehicles_per_hour for item in network.demand if item.traveler_class == name)
            physical = float(np.sum(flows * result.travel_minutes))
            revenue = float(np.sum(flows * result.toll_dollars))
            classes.append({"traveler_class": name, "value_of_time_dollars_per_hour": float(value),
                            "demand_vehicles_per_hour": volume, "average_trip_minutes": physical / volume,
                            "average_toll_dollars_per_trip": revenue / volume,
                            "average_generalized_minutes": (physical + 60 * revenue / value) / volume,
                            "total_travel_vehicle_minutes_per_hour": physical, "toll_revenue_dollars_per_hour": revenue,
                            "arterial_delay_vehicle_minutes_per_hour": float(np.sum(flows[arterial] * (result.travel_minutes[arterial] - free[arterial]))),
                            "relative_gap": float(gap)})
        metrics.update(traveler_classes=classes, gap_definition="maximum relative gap across traveler classes")
    return metrics


def evaluate_policy(network, tolls=None, tolerance=0.001, max_iterations=2000):
    result = assign_traffic(network, tolls, tolerance=tolerance, max_iterations=max_iterations)
    return result, assignment_metrics(network, result)
