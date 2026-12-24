"""Convert selected Ottawa GeoJSON to the synthetic network's simulation schema."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import networkx as nx

from traffic.geo import line_parts, load_collection, road_class, write_json, xy
from traffic.model import load_network


ROOT = Path(__file__).resolve().parent


def flow_directions(value):
    text = re.sub(r"[^A-Z]", "", str(value or "").upper())
    if text in {"FT", "FROMTO"}:
        return ["forward"]
    if text in {"TF", "TOFROM"}:
        return ["reverse"]
    if text in {"", "BOTH", "BOTHWAYS", "TWOWAY", "BIDIRECTIONAL"}:
        return ["forward", "reverse"]
    raise ValueError("Unrecognized FLOW direction: " + repr(value))


def profile_name(properties):
    classification = road_class(properties)
    name = str(properties.get("FULL_ROADNAME_EN") or properties.get("ROAD_NAME") or "")
    if classification in {"provincial highway", "city freeway"}:
        return "ramp" if re.search(r"\bramp", name, re.IGNORECASE) else "highway"
    return {"arterial road": "arterial", "major collector road": "major_collector",
            "collector road": "collector", "local road": "local"}.get(classification, "other")


def length_metres(coordinates):
    return sum(math.dist(xy(a), xy(b)) for a, b in zip(coordinates, coordinates[1:]))


def half_position(coordinates):
    target = length_metres(coordinates) / 2
    traversed = 0.0
    for start, end in zip(coordinates, coordinates[1:]):
        length = math.dist(xy(start), xy(end))
        if length > 0 and traversed + length >= target:
            fraction = (target - traversed) / length
            return [start[axis] + fraction * (end[axis] - start[axis]) for axis in (0, 1)]
        traversed += length
    return list(coordinates[0][:2])


def convert_collection(collection, settings):
    precision = settings.get("coordinate_precision", 6)
    if not isinstance(precision, int) or not 5 <= precision <= 8:
        raise ValueError("coordinate_precision must be an integer between 5 and 8.")
    profiles = settings["profiles"]
    for name, profile in profiles.items():
        for key in ("speed_kph", "capacity_vehicles_per_hour"):
            if not math.isfinite(profile[key]) or profile[key] <= 0:
                raise ValueError(name + " needs positive finite " + key)
        if profile["road_type"] not in {"highway", "arterial", "connector"}:
            raise ValueError("Invalid model road_type for " + name)
        if not isinstance(profile["toll_candidate"], bool):
            raise ValueError("toll_candidate must be true or false.")
    nodes, edges, lookup = [], [], []
    junctions, positions = {}, {}
    graph = nx.DiGraph()
    counts = Counter()

    def junction(coordinate):
        key = tuple(round(value, precision) for value in coordinate[:2])
        if key not in junctions:
            node_id = "n" + str(len(junctions) + 1).zfill(6)
            junctions[key] = node_id
            position = list(coordinate[:2])
            nodes.append({"id": node_id, "position": position})
            positions[node_id] = position
            graph.add_node(node_id)
        return junctions[key]

    def add_directed(source, target, minutes, profile, details, distance):
        candidates = [(source, target, minutes, profile["toll_candidate"], distance)]
        if graph.has_edge(source, target):
            # The existing loader uses a DiGraph. Preserve an alternative road
            # with a private intermediate node instead of overwriting an edge.
            node_id = "parallel" + str(counts["parallel_directed_roads_split"] + 1).zfill(6)
            counts["parallel_directed_roads_split"] += 1
            coordinate = half_position(details["coordinates"])
            positions[node_id] = coordinate
            nodes.append({"id": node_id, "position": coordinate})
            candidates = [(source, node_id, minutes / 2, profile["toll_candidate"], distance / 2),
                          (node_id, target, minutes / 2, False, distance / 2)]
        for start, end, travel, toll_candidate, part_distance in candidates:
            edge_id = "e" + str(len(edges) + 1).zfill(6)
            edges.append({"id": edge_id, "source": start, "target": end,
                          "road_type": profile["road_type"], "free_flow_minutes": travel,
                          "capacity_vehicles_per_hour": profile["capacity_vehicles_per_hour"],
                          "toll_candidate": toll_candidate})
            graph.add_edge(start, end)
            lookup.append({"edge_id": edge_id, "road_segment_id": details["segment_id"],
                           "road_name": details["name"], "city_road_class": details["classification"],
                           "profile": details["profile"], "direction": details["direction"],
                           "length_metres": round(part_distance, 3), "source_feature_index": details["index"]})

    for index, feature in enumerate(collection["features"]):
        properties = feature.get("properties") or {}
        directions = flow_directions(properties.get("FLOW"))
        counts["two_way_source_features" if len(directions) == 2 else "one_way_source_features"] += 1
        name = profile_name(properties)
        profile = profiles[name]
        parts = line_parts(feature)
        if not parts:
            counts["skipped_non_line_features"] += 1
        for part in parts:
            if length_metres(part) <= 0:
                counts["skipped_zero_length_parts"] += 1
                continue
            sections = [part]
            key = lambda coordinate: tuple(round(value, precision) for value in coordinate[:2])
            if key(part[0]) == key(part[-1]):
                middle = max(range(len(part)), key=lambda i: math.dist(xy(part[0]), xy(part[i])))
                if key(part[middle]) == key(part[0]):
                    counts["skipped_parts_below_coordinate_precision"] += 1
                    continue
                sections = [part[:middle + 1], part[middle:]]
                counts["closed_parts_split"] += 1
            for section in sections:
                source, target = junction(section[0]), junction(section[-1])
                distance = length_metres(section)
                minutes = distance / (profile["speed_kph"] * 1000) * 60
                for direction in directions:
                    forward = direction == "forward"
                    details = {"name": properties.get("FULL_ROADNAME_EN") or properties.get("ROAD_NAME") or "",
                               "segment_id": properties.get("RD_SEGMENT_ID", index), "index": index,
                               "classification": road_class(properties), "profile": name,
                               "direction": direction, "coordinates": section if forward else list(reversed(section))}
                    add_directed(source if forward else target, target if forward else source,
                                 minutes, profile, details, distance)
    if not edges:
        raise ValueError("No usable road edges were found.")
    components = list(nx.strongly_connected_components(graph))
    largest = max(components, key=len)
    # Use actual endpoint junctions for demo OD locations, not private nodes
    # inserted solely to represent parallel roads.
    available_junctions = sorted(largest.intersection(junctions.values()))
    if len(available_junctions) < 2:
        raise ValueError("No mutually reachable pair of road junctions was found.")
    maximum_snap = settings.get("maximum_demand_snap_metres", 2000)
    if not math.isfinite(maximum_snap) or maximum_snap <= 0:
        raise ValueError("maximum_demand_snap_metres must be positive and finite.")
    labels, demand, demand_details = {}, [], []
    for item in settings["demand"]:
        value = item["vehicles_per_hour"]
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Demo hourly demand must be positive and finite.")
        snapped = {}
        details = {"vehicles_per_hour": value, "source": "synthetic illustrative demand"}
        for end in ("origin", "destination"):
            requested = item[end + "_position"]
            closest = min(available_junctions, key=lambda node: math.dist(xy(requested), xy(positions[node])))
            distance = math.dist(xy(requested), xy(positions[closest]))
            if distance > maximum_snap:
                raise ValueError(item[end + "_name"] + f" is {distance:.0f} m from a usable junction; check the study area or demand settings.")
            snapped[end] = closest
            labels.setdefault(closest, []).append(item[end + "_name"])
            details[end] = {"name": item[end + "_name"], "node_id": closest,
                            "requested_position": requested, "snapped_position": positions[closest],
                            "snap_distance_metres": round(distance, 2)}
        if snapped["origin"] == snapped["destination"]:
            raise ValueError("A demand origin and destination snapped to the same junction.")
        demand.append(dict(snapped, vehicles_per_hour=value))
        demand_details.append(details)
    if not demand:
        raise ValueError("Provide at least one illustrative OD demand in the settings file.")
    for node in nodes:
        if node["id"] in labels:
            node["label"] = "/".join(dict.fromkeys(labels[node["id"]]))
    network = {
        "description": "Ottawa road geometry with illustrative class-based speeds/capacities and synthetic commuter demand. This is an exploratory model, not a calibrated Ottawa traffic forecast.",
        "coordinate_reference_system": "EPSG:4326",
        "value_of_time_dollars_per_hour": settings.get("value_of_time_dollars_per_hour", 20.0),
        "bpr_alpha": settings.get("bpr_alpha", 0.15), "bpr_beta": settings.get("bpr_beta", 4.0),
        "nodes": nodes, "edges": edges, "demand": demand,
    }
    report = {"input_road_features": len(collection["features"]), "nodes": len(nodes), "directed_edges": len(edges),
              "toll_candidate_edges": sum(edge["toll_candidate"] for edge in edges),
              "weak_components": nx.number_weakly_connected_components(graph), "strong_components": len(components),
              "largest_strong_component_nodes": len(largest), "handling": dict(counts), "demand": demand_details,
              "settings_used": settings,
              "assumptions": [
                  "Only shared segment endpoints are joined; geometric crossings are not automatically intersections.",
                  "Endpoint coordinates are rounded to the configured precision for junction matching.",
                  "From-To follows geometry vertex order; To-From reverses it; missing FLOW is assumed two-way.",
                  "Speeds and per-direction capacities are class-based assumptions, not observed values.",
                  "Free-flow time is polyline length divided by assumed speed; no intersection delay is added.",
                  "Daily traffic counts were used for selection, not converted into hourly capacity or OD demand.",
                  "All components are retained, but demo OD endpoints snap within the largest strongly connected component.",
                  "Parallel alternatives and closed loops are represented with extra nodes to fit the existing simple directed graph.",
                  "No turn restrictions, traffic signals, queue spillback, or additional geometric intersection splitting is modeled.",
              ]}
    return network, report, lookup


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "ottawa" / "selected_roads.geojson")
    parser.add_argument("--settings", type=Path, default=ROOT / "data" / "ottawa_conversion_settings.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "ottawa" / "network.json")
    args = parser.parse_args(argv)
    try:
        collection = load_collection(args.input)
        settings = json.loads(args.settings.read_text(encoding="utf-8"))
        network, report, lookup = convert_collection(collection, settings)
        report["input_file"] = str(args.input.resolve())
        report["settings_file"] = str(args.settings.resolve())
        write_json(args.output, network)
        validated = load_network(args.output)
        write_json(args.output.with_name(args.output.stem + "_conversion_report.json"), report)
        with args.output.with_name(args.output.stem + "_edge_lookup.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(lookup[0]))
            writer.writeheader()
            writer.writerows(lookup)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "Error: " + str(error) + "\n")
    print(f"Converted {len(collection['features']):,} source road segments into {len(validated.graph):,} nodes and {len(validated.roads):,} directed edges.")
    print(f"Illustrative demand: {sum(item.vehicles_per_hour for item in validated.demand):,.0f} vehicles/hour across {len(validated.demand)} OD pairs.")
    print("Saved: " + str(args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
