"""Run a baseline (or a manually specified fixed toll) and save inspectable output."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "generated/matplotlib_config"))
import matplotlib

matplotlib.use("Agg")  # Save figures without opening a desktop window.
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np

from traffic.assignment import assign_traffic
from traffic.evaluation import assignment_metrics
from traffic.model import load_network
from traffic.reproducibility import RunRecorder


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", type=Path, default=ROOT / "generated" / "reference__uniform_20.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "baseline")
    parser.add_argument("--toll", action="append", default=[], metavar="ROAD_ID=DOLLARS")
    parser.add_argument("--tolerance", type=float, default=1e-7, help="Equilibrium relative-gap tolerance")
    parser.add_argument("--max-iterations", type=int, default=10000)
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print convergence progress every N iterations; 0 disables it")
    args = parser.parse_args()
    print(f"Loading network: {args.network}", flush=True)
    network = load_network(args.network)
    print(f"Loaded {len(network.graph):,} nodes and {len(network.roads):,} directed edges. Starting assignment...", flush=True)
    source_data = json.loads(args.network.read_text(encoding="utf-8"))
    recorder = RunRecorder("baseline_or_fixed_toll", args.output, [args.network], vars(args))
    tolls = {}
    try:
        for specification in args.toll:
            road_id, dollars = specification.split("=", 1)
            if road_id in tolls:
                raise ValueError("Specify each road toll once.")
            tolls[road_id] = float(dollars)
        result = assign_traffic(network, tolls, tolerance=args.tolerance, max_iterations=args.max_iterations,
                                progress_every=args.progress_every)
    except ValueError as error:
        recorder.finish("failed", {"error": str(error)})
        parser.error(str(error))
    if not result.converged:
        recorder.finish("unconverged", {"relative_gap": result.relative_gap, "iterations": result.iterations})
        raise SystemExit(f"Assignment stopped after {result.iterations:,} iterations with relative gap "
                         f"{result.relative_gap:.3e} (target {args.tolerance:.1e}); no experiment output was saved.")
    print("Assignment converged. Saving results and drawing the network...", flush=True)
    demand = sum(item.vehicles_per_hour for item in network.demand)
    free = np.array([road.free_flow_minutes for road in network.roads])
    delay = result.flows * (result.travel_minutes - free)
    metrics = assignment_metrics(network, result)
    total_minutes = metrics["total_travel_vehicle_minutes_per_hour"]
    summary = {
        "network_description": source_data.get("description", ""),
        "model": "static " + ("multiclass" if result.class_flows is not None else "homogeneous") + " nonatomic Wardrop equilibrium; BPR; Frank-Wolfe",
        **metrics,
        "requested_relative_gap_tolerance": args.tolerance,
        "tolls_dollars_per_vehicle": tolls,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "road_flows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["road_id", "source", "target", "road_type", "flow_vehicles_per_hour",
                         "capacity_vehicles_per_hour", "volume_capacity_ratio", "free_flow_minutes",
                         "travel_minutes", "delay_vehicle_minutes_per_hour", "toll_dollars_per_vehicle"])
        for index, road in enumerate(network.roads):
            writer.writerow([road.id, road.source, road.target, road.road_type, result.flows[index],
                             road.capacity_vehicles_per_hour, result.flows[index] / road.capacity_vehicles_per_hour,
                             road.free_flow_minutes, result.travel_minutes[index], delay[index], result.toll_dollars[index]])
    positions = nx.get_node_attributes(network.graph, "position")
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = {"highway": "#2563eb", "arterial": "#d97706", "connector": "#64748b"}
    if len(network.roads) <= 60:
        for road in network.roads:
            nx.draw_networkx_edges(network.graph, positions, edgelist=[(road.source, road.target)],
                                   edge_color=colors[road.road_type], width=2.5, arrowsize=20,
                                   node_size=950, ax=ax)
        nx.draw_networkx_nodes(network.graph, positions, node_size=950, node_color="#e2e8f0", ax=ax)
        nx.draw_networkx_labels(network.graph, positions,
                                labels={node: node.replace("_", "\n") for node in network.graph},
                                font_size=8, ax=ax)
        edge_labels = {(road.source, road.target): f"{road.id}\n{result.flows[i]:.0f} veh/h | {result.travel_minutes[i]:.1f} min"
                       for i, road in enumerate(network.roads)}
        nx.draw_networkx_edge_labels(network.graph, positions, edge_labels=edge_labels, font_size=7, ax=ax)
    else:
        # Draw the large graph in one collection instead of thousands of arrows
        # and labels. Complete per-edge values remain available in the CSV.
        lines = [[positions[road.source], positions[road.target]] for road in network.roads]
        ax.add_collection(LineCollection(lines, colors=[colors[road.road_type] for road in network.roads], linewidths=0.55))
        ax.autoscale()
        locations = {item.origin for item in network.demand} | {item.destination for item in network.demand}
        labels = {node["id"]: node.get("label", node["id"]) for node in source_data["nodes"]}
        for node in sorted(locations):
            x, y = positions[node]
            ax.scatter([x], [y], s=25, color="#15803d", zorder=3)
            ax.annotate(labels[node], (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        if source_data.get("coordinate_reference_system") == "EPSG:4326":
            average_latitude = sum(position[1] for position in positions.values()) / len(positions)
            ax.set_aspect(1 / math.cos(math.radians(average_latitude)))
    ax.set_title("Road network - selfish route assignment\nBlue: highways | Orange: arterials | Gray: connectors", pad=18)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(args.output / "network.png", dpi=170)
    plt.close(fig)
    print(f"Demand: {demand:,.0f} vehicles/hour")
    print(f"Average trip: {summary['average_trip_minutes']:.2f} minutes")
    print(f"Total travel time: {total_minutes:,.2f} vehicle-minutes per hour")
    print(f"Arterial congestion delay: {summary['arterial_delay_vehicle_minutes_per_hour']:,.2f} vehicle-minutes per hour")
    print(f"Equilibrium relative gap: {result.relative_gap:.2e} ({result.iterations} iterations)")
    print(f"Saved: {args.output.resolve()}")
    recorder.finish("complete", {"average_trip_minutes": summary["average_trip_minutes"], "tolls": tolls,
                                 "relative_gap": result.relative_gap})


if __name__ == "__main__":
    main()
