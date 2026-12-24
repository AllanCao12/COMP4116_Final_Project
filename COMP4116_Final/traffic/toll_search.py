"""Small, bounded search over one directed toll segment and its price.

Grid search is a first benchmark. It finds the best policy in the evaluated
candidate/price grid, not the global optimum over every road and continuous price.
"""

import math
from time import perf_counter

from traffic.evaluation import evaluate_policy


TOTAL_TIME = "total_travel_vehicle_minutes_per_hour"
ARTERIAL_DELAY = "arterial_delay_vehicle_minutes_per_hour"


def shortlist_candidates(network, baseline, count):
    if count < 1:
        raise ValueError("candidate_count must be positive.")
    candidates = []
    for index, road in enumerate(network.roads):
        flow = float(baseline.flows[index])
        if road.toll_candidate and flow > 1e-9:
            delay = flow * (float(baseline.travel_minutes[index]) - road.free_flow_minutes)
            candidates.append({"road_id": road.id, "baseline_flow_vehicles_per_hour": flow,
                               "baseline_delay_vehicle_minutes_per_hour": delay})
    candidates.sort(key=lambda item: (-item["baseline_delay_vehicle_minutes_per_hour"],
                                      -item["baseline_flow_vehicles_per_hour"], item["road_id"]))
    return candidates[:count]


def select_best_policies(evaluations, caps):
    baseline = next(item for item in evaluations if item["policy_id"] == "no_toll")
    if not baseline["converged"]:
        raise ValueError("The no-toll baseline must converge before comparing policies.")
    valid = [item for item in evaluations if item["converged"]]
    results = []
    for cap in [None] + list(caps):
        if cap is not None and (not math.isfinite(cap) or cap < 0):
            raise ValueError("Spillover caps must be finite, nonnegative fractions.")
        limit = None if cap is None else (1 + cap) * baseline[ARTERIAL_DELAY]
        # Roundoff allowance only; this does not compensate for solver error.
        epsilon = 1e-9 * max(1.0, baseline[ARTERIAL_DELAY])
        feasible = valid if cap is None else [item for item in valid if item[ARTERIAL_DELAY] <= limit + epsilon]
        best = min(feasible, key=lambda item: (item[TOTAL_TIME], item["toll_dollars_per_vehicle"], item["policy_id"]))
        results.append({"spillover_cap": cap, "maximum_arterial_delay_vehicle_minutes_per_hour": limit,
                        "feasible_policy_count": len(feasible), "best_policy": dict(best)})
    return results


def search_single_tolls(network, prices, caps=(0, 0.05, 0.10, 0.25), candidate_ids=None,
                        candidate_count=3, tolerance=0.001, max_iterations=2000,
                        road_names=None, progress=None, on_evaluation=None):
    prices = sorted(set(float(price) for price in prices))
    caps = sorted(set(float(cap) for cap in caps))
    if not prices or any(not math.isfinite(price) or price <= 0 for price in prices):
        raise ValueError("Provide positive, finite toll prices; no toll is always included separately.")
    if any(not math.isfinite(cap) or cap < 0 for cap in caps):
        raise ValueError("Spillover caps must be finite, nonnegative fractions.")
    eligible = {road.id for road in network.roads if road.toll_candidate}
    if candidate_ids is not None:
        candidate_ids = list(dict.fromkeys(candidate_ids))
        if not candidate_ids or set(candidate_ids) - eligible:
            raise ValueError("Explicit candidate IDs must name roads marked toll_candidate.")
    road_names = {} if road_names is None else road_names
    started = perf_counter()
    evaluations = []

    def announce(message):
        if progress is not None:
            progress(message)

    def record(policy_id, edge_id, price, metrics, seconds):
        row = {"policy_id": policy_id, "road_id": edge_id,
               "road_name": road_names.get(edge_id, "") if edge_id else "No toll",
               "toll_dollars_per_vehicle": price, **metrics, "solve_seconds": seconds}
        if evaluations:
            baseline_metrics = evaluations[0]
            row["travel_time_change_percent"] = 100 * (row[TOTAL_TIME] / baseline_metrics[TOTAL_TIME] - 1)
            base_delay = baseline_metrics[ARTERIAL_DELAY]
            row["arterial_delay_change_percent"] = (100 * (row[ARTERIAL_DELAY] / base_delay - 1)
                                                     if base_delay > 0 else 0.0 if row[ARTERIAL_DELAY] == 0 else None)
        else:
            row.update(travel_time_change_percent=0.0, arterial_delay_change_percent=0.0)
        evaluations.append(row)
        if on_evaluation is not None:
            on_evaluation(evaluations)
        return row

    announce("Solving a fresh no-toll baseline with the search's stopping settings...")
    policy_started = perf_counter()
    baseline_result, baseline_metrics = evaluate_policy(network, tolerance=tolerance, max_iterations=max_iterations)
    record("no_toll", "", 0.0, baseline_metrics, perf_counter() - policy_started)
    if not baseline_result.converged:
        raise ValueError(f"No-toll baseline did not converge (gap {baseline_result.relative_gap:.3e}). Increase --max-iterations or adjust --tolerance.")
    if candidate_ids is None:
        candidates = shortlist_candidates(network, baseline_result, candidate_count)
    else:
        indices = {road.id: index for index, road in enumerate(network.roads)}
        candidates = [{"road_id": edge_id,
                       "baseline_flow_vehicles_per_hour": float(baseline_result.flows[indices[edge_id]]),
                       "baseline_delay_vehicle_minutes_per_hour": float(baseline_result.flows[indices[edge_id]] *
                           (baseline_result.travel_minutes[indices[edge_id]] - network.roads[indices[edge_id]].free_flow_minutes))}
                      for edge_id in candidate_ids]
    if not candidates:
        raise ValueError("No used toll-candidate segments were found in the baseline.")
    for candidate in candidates:
        candidate["road_name"] = road_names.get(candidate["road_id"], "")
    total = len(candidates) * len(prices)
    announce(f"Testing {len(candidates)} locations x {len(prices)} prices = {total} toll policies.")
    for index, (candidate, price) in enumerate(((candidate, price) for candidate in candidates for price in prices), 1):
        edge_id = candidate["road_id"]
        announce(f"[{index}/{total}] {edge_id} {candidate['road_name']}: ${price:g}/vehicle")
        policy_started = perf_counter()
        _, metrics = evaluate_policy(network, {edge_id: price}, tolerance=tolerance, max_iterations=max_iterations)
        row = record(f"policy_{index:03d}", edge_id, price, metrics, perf_counter() - policy_started)
        status = "converged" if row["converged"] else "NOT CONVERGED; excluded from selection"
        arterial_change = row["arterial_delay_change_percent"]
        arterial_text = "undefined (zero-delay baseline)" if arterial_change is None else f"{arterial_change:+.2f}%"
        announce(f"  {status}; time {row['travel_time_change_percent']:+.3f}%; arterial delay {arterial_text}; gap {row['relative_gap']:.2e}; {row['solve_seconds']:.1f}s")
    return {"status": "complete", "baseline": evaluations[0], "candidates": candidates,
            "evaluations": evaluations, "best_policies": select_best_policies(evaluations, caps),
            "elapsed_seconds": perf_counter() - started,
            "scope": "One directed toll segment at a time; optimum only within the tested candidate/price grid.",
            "candidate_selection": "Explicit IDs, or highest baseline congestion delay among used eligible segments.",
            "comparison_note": "All solves use the same demand, network, common value of time, and stopping settings. Caps use aggregate arterial congestion delay, not every individual corridor. Numerical convergence is approximate."}
