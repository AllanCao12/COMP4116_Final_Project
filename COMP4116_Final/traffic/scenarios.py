"""Build explicitly synthetic OD matrices with distributed origins and destinations."""

import copy
import math
from collections import defaultdict

import networkx as nx

from traffic.geo import xy


def scenario_name(multiplier):
    return f"{multiplier:g}".replace(".", "p") + "x"


def distributed_scenarios(source, settings):
    if source.get("coordinate_reference_system") != "EPSG:4326":
        raise ValueError("Scenario snapping expects EPSG:4326 node positions.")
    positions = {node["id"]: node["position"] for node in source["nodes"]}
    graph = nx.DiGraph()
    graph.add_edges_from((edge["source"], edge["target"]) for edge in source["edges"])
    largest = max(nx.strongly_connected_components(graph), key=len)
    available = set(node for node in largest if not node.startswith("parallel"))
    snap_limit = settings.get("maximum_snap_metres", 2000)
    if not math.isfinite(snap_limit) or snap_limit <= 0:
        raise ValueError("maximum_snap_metres must be positive and finite.")
    zones = {}
    for zone_id, zone in settings["zones"].items():
        if not available:
            raise ValueError("Not enough distinct usable junctions for all zones.")
        node = min(sorted(available), key=lambda item: math.dist(xy(zone["position"]), xy(positions[item])))
        distance = math.dist(xy(zone["position"]), xy(positions[node]))
        if distance > snap_limit:
            raise ValueError(f"Zone {zone_id} is {distance:.0f} m from an available junction; check its point or study area.")
        available.remove(node)
        zones[zone_id] = {"node_id": node, "label": zone["label"], "requested_position": zone["position"],
                          "snapped_position": positions[node], "snap_distance_metres": distance}
    base_flows = defaultdict(float)
    group_totals = defaultdict(float)
    for group in settings["groups"]:
        hourly = group["vehicles_per_hour"]
        if not math.isfinite(hourly) or hourly <= 0:
            raise ValueError("Every group's hourly demand must be positive and finite.")
        distributions = []
        for key in ("origins", "destinations"):
            weights = group[key]
            if not weights or any(zone not in zones for zone in weights):
                raise ValueError("Each group must reference nonempty, declared origin and destination zones.")
            if any(not math.isfinite(weight) or weight <= 0 for weight in weights.values()):
                raise ValueError("Zone weights must be positive and finite.")
            total = sum(weights.values())
            distributions.append({zone: weight / total for zone, weight in weights.items()})
        for origin, origin_weight in distributions[0].items():
            for destination, destination_weight in distributions[1].items():
                a, b = zones[origin]["node_id"], zones[destination]["node_id"]
                if a == b:
                    raise ValueError("A group's origin and destination snapped to the same junction.")
                base_flows[a, b] += hourly * origin_weight * destination_weight
        group_totals[group.get("kind", "other")] += hourly
    if not base_flows:
        raise ValueError("At least one demand group is required.")
    multipliers = sorted(set(float(value) for value in settings["multipliers"]))
    if not multipliers or any(not math.isfinite(value) or value <= 0 for value in multipliers):
        raise ValueError("Demand multipliers must be positive and finite.")
    scenarios = []
    for multiplier in multipliers:
        data = copy.deepcopy(source)
        data["description"] = f"Synthetic distributed Ottawa peak-hour scenario ({multiplier:g}x demand); assumed speeds, capacities, trip totals and zone weights. Not calibrated city traffic."
        data["demand"] = [{"origin": a, "destination": b, "vehicles_per_hour": flow * multiplier}
                          for (a, b), flow in sorted(base_flows.items())]
        data["scenario"] = {"name": scenario_name(multiplier), "multiplier": multiplier,
                            "total_vehicles_per_hour": sum(base_flows.values()) * multiplier,
                            "hourly_demand_by_kind": {kind: total * multiplier for kind, total in group_totals.items()},
                            "demand_source": "synthetic assumptions", "zones": zones}
        node_labels = {zone["node_id"]: zone["label"] for zone in zones.values()}
        for node in data["nodes"]:
            node.pop("label", None)
            if node["id"] in node_labels:
                node["label"] = node_labels[node["id"]]
        scenarios.append(data)
    return scenarios
