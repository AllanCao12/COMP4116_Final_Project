"""Build inputs and reproduce the baseline, reported policies, or toll search."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from convert_ottawa_network import convert_collection
from traffic.advanced_search import PolicyEvaluator, feasible, stability
from traffic.assignment import warm_flows
from traffic.geo import load_collection, write_json
from traffic.model import load_network
from traffic.reproducibility import ROOT, RunRecorder
from traffic.road_protection import RoadDelayGroups, road_cap_check
from traffic.sensitivity import sensitivity_cases


os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "generated/matplotlib_config"))
CASES = ["reference_20", "kanata_heavy_20", "barrhaven_heavy_20"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_inputs():
    """Regenerate modeled networks from real city geometry and small settings."""
    output = ROOT / "generated"
    inputs = [ROOT / "data" / name for name in ["selected_roads.geojson",
              "ottawa_conversion_settings.json", "distributed_demand_settings.json",
              "sensitivity_settings.json"]]
    recorder = RunRecorder("submission_input_build", output, inputs, {"action": "prepare"},
                           ["Real selected city geometry is supplied; synthetic demand is generated on demand."])
    try:
        source, report, lookup = convert_collection(load_collection(inputs[0]), read_json(inputs[1]))
        config = read_json(inputs[3])
        config["distributions"] = [d for d in config["distributions"]
                                   if d["name"] in ["reference", "kanata_heavy", "barrhaven_heavy"]]
        config["value_of_time_profiles"] = [p for p in config["value_of_time_profiles"]
                                             if p["name"] == "uniform_20"]
        cases = sensitivity_cases(source, read_json(inputs[2]), config)
        for case in cases:
            data = case["data"]
            data["edge_lookup_file"] = "network_edge_lookup.csv"
            path = output / (case["case_id"] + ".json")
            write_json(path, data)
            network = load_network(path)
            if len(network.graph) != 4972 or len(network.roads) != 10115:
                raise ValueError("Rebuilt road graph differs from the retained study dimensions.")
            if len(network.demand) != 26 or sum(d.vehicles_per_hour for d in network.demand) != 12000:
                raise ValueError("Expected 26 OD pairs and 12,000 trips/hour.")
        with (output / "network_edge_lookup.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(lookup[0]))
            writer.writeheader()
            writer.writerows(lookup)
        write_json(output / "conversion_report.json", report)
        recorder.finish("complete", {"cases": [c["case_id"] for c in cases], "nodes": 4972,
                                     "directed_edges": 10115, "demand_per_case": 12000})
        print("Prepared three 12,000-trip/hour networks from the supplied city geometry.", flush=True)
    except Exception as error:
        recorder.finish("failed", {"error": str(error)})
        raise


def plot_comparison(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Baseline", "Intermediate", "10% aggregate", "25% aggregate", "10% + road 50%"]
    baseline = rows[0]["average_trip_minutes"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, values, title, color in [
        (axes[0], [60 * (baseline - r["average_trip_minutes"]) for r in rows],
         "Mean physical travel time saved (seconds/trip)", "#245d91"),
        (axes[1], [r["arterial_delay_change_percent"] for r in rows],
         "Aggregate arterial congestion-delay change (%)", "#b45309")]:
        bars = axis.barh(labels, values, color=color)
        axis.invert_yaxis()
        axis.bar_label(bars, fmt="%.2f", padding=4)
        axis.set_xlim(0, max(max(values) * 1.25, 1))
        axis.set_title(title, fontsize=11)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Fresh reference-scenario reproduction: 12,000 trips/hour; $20/hour")
    figure.savefig(output / "policy_comparison.png", dpi=250)
    figure.savefig(output / "policy_comparison.pdf")
    plt.close(figure)


def reproduce_policies(output):
    network_path = ROOT / "generated/reference__uniform_20.json"
    policies_path = ROOT / "data/reported_policies.json"
    lookup_path = ROOT / "generated/network_edge_lookup.csv"
    recorder = RunRecorder("submission_fixed_policy_reproduction", output,
                           [network_path, policies_path, lookup_path], {"action": "policies"},
                           ["Fresh evaluation of declared reported policies, not a new search or cached-table replay.",
                            "Small floating-point and warm-start differences can affect the final numerical values."])
    try:
        network = load_network(network_path)
        with lookup_path.open(encoding="utf-8") as file:
            names = {row["edge_id"]: row["road_name"] for row in csv.DictReader(file)}
        evaluator = PolicyEvaluator(network, output / "cache", solver_progress=500,
                                    road_groups=RoadDelayGroups(network, names))
        rows = []
        for policy in read_json(policies_path)["policies"]:
            print("Evaluating " + policy["name"], flush=True)
            assigned, _ = evaluator.evaluate(policy["tolls"], .001, 3000)
            levels = []
            for tolerance in [1e-4, 5e-5]:
                for _ in range(2):
                    assigned, row = evaluator.evaluate(policy["tolls"], tolerance, 5000, warm_flows(assigned))
                    if row["converged"]:
                        break
                levels.append(row)
            row = dict(levels[-1])
            row["stable"], row["metric_changes"], row["movement"] = stability(levels[0], row, .005)
            row["name"] = policy["name"]
            row["expected_mean_minutes"] = policy["expected_mean_minutes"]
            row["difference_from_recorded_mean_minutes"] = row["average_trip_minutes"] - policy["expected_mean_minutes"]
            baseline = rows[0] if rows else row
            row["time_saving_percent"] = 100 * (1 - row["total_travel_vehicle_minutes_per_hour"] /
                                                  baseline["total_travel_vehicle_minutes_per_hour"])
            row["arterial_delay_change_percent"] = 100 * (row["arterial_delay_vehicle_minutes_per_hour"] /
                                                          baseline["arterial_delay_vehicle_minutes_per_hour"] - 1)
            row["raw_caps_met"] = feasible(row, baseline, policy["aggregate_cap"], road_cap=policy["road_cap"])
            row["road50_violation_count"] = len(road_cap_check(row, baseline, .5)["violations"])
            rows.append(row)
            write_json(output / "summary.json", {"status": "running", "rows": rows})
            print(f"  mean={row['average_trip_minutes']:.6f} min; saving={row['time_saving_percent']:.3f}%; "
                  f"arterial={row['arterial_delay_change_percent']:+.3f}%; stable={row['stable']}", flush=True)
        columns = ["name", "tolls", "average_trip_minutes", "time_saving_percent",
                   "arterial_delay_change_percent", "converged", "stable", "raw_caps_met",
                   "road50_violation_count", "expected_mean_minutes", "difference_from_recorded_mean_minutes"]
        with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, tolls=json.dumps(row["tolls"], sort_keys=True)))
        complete = all(row["converged"] and row["stable"] for row in rows)
        write_json(output / "summary.json", {"status": "complete" if complete else "unverified",
                                              "solver_calls": evaluator.solver_calls, "rows": rows})
        plot_comparison(rows, output)
        recorder.finish("complete" if complete else "unverified", {"rows": len(rows), "all_stable": complete,
                            "solver_calls": evaluator.solver_calls, "raw_caps_met": [r["raw_caps_met"] for r in rows]})
        if not complete:
            raise SystemExit("Some assignments did not pass convergence/stability; inspect summary.json.")
    except Exception as error:
        recorder.finish("failed", {"error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "baseline", "policies", "search"])
    parser.add_argument("--case", action="append", choices=CASES,
                        help="Defaults to reference_20; repeat for multiple search cases.")
    parser.add_argument("--output", type=Path, help="Fresh output folder; default results/ACTION")
    args = parser.parse_args()
    cases = args.case or ["reference_20"]
    if args.action in ["baseline", "policies"] and len(cases) != 1:
        parser.error("Baseline and policy reproduction take one case.")
    if args.action == "policies" and cases != ["reference_20"]:
        parser.error("The reported five-policy comparison uses reference_20.")
    prepare_inputs()
    output = (args.output or ROOT / "results" / args.action).resolve()
    if args.action == "baseline":
        distribution = cases[0][:-3]
        command = [sys.executable, str(ROOT / "run_baseline.py"), "--network",
                   str(ROOT / "generated" / (distribution + "__uniform_20.json")),
                   "--tolerance", "0.00005", "--max-iterations", "5000", "--output", str(output)]
        subprocess.run(command, cwd=ROOT, check=True)
    elif args.action == "policies":
        reproduce_policies(output)
    elif args.action == "search":
        command = [sys.executable, str(ROOT / "run_pair_selection_experiments.py"),
                   "--settings", str(ROOT / "data/pair_selection_settings.json"), "--output", str(output)]
        for case in cases:
            command += ["--case", case]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
