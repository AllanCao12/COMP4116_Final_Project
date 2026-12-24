"""Cached multi-site neighborhood search and separate finalist verification.

Verification uses convergence plus observed metric stability and conservative
movement margins. These are numerical checks, not statistical confidence bounds.
"""

import hashlib
import json
import math
import zipfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from traffic.geo import xy
from traffic.assignment import Assignment, assign_traffic, warm_flows
from traffic.evaluation import assignment_metrics
from traffic.toll_search import ARTERIAL_DELAY, TOTAL_TIME, shortlist_candidates
from traffic.road_protection import ROAD_DELAYS, road_cap_check
from traffic.pair_selection import ConstraintAwarePairs


SOLVER_VERSION = "homogeneous-fw-sparse-v1"
METRICS = (TOTAL_TIME, ARTERIAL_DELAY)


def policy_key(tolls):
    items = []
    for edge, amount in tolls.items():
        price = float(amount)
        if not math.isfinite(price) or price < 0:
            raise ValueError("Toll prices must be finite and nonnegative.")
        if price > 0:
            rounded = round(price, 8)
            if rounded > 0:
                items.append((edge, rounded))
    return tuple(sorted(items))


def policy_id(tolls):
    key = policy_key(tolls)
    return "p_" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12] if key else "no_toll"


def network_fingerprint(network):
    demand = []
    multiclass = False
    for item in network.demand:
        row = {"origin": item.origin, "destination": item.destination, "vehicles_per_hour": item.vehicles_per_hour}
        if item.traveler_class != "all" or item.value_of_time_dollars_per_hour is not None:
            row.update(traveler_class=item.traveler_class, value_of_time_dollars_per_hour=item.value_of_time_dollars_per_hour)
            multiclass = True
        demand.append(row)
    value = {"roads": [asdict(road) for road in network.roads],
             "demand": demand,
             "value_of_time": network.value_of_time_dollars_per_hour,
             "alpha": network.bpr_alpha, "beta": network.bpr_beta,
             "solver": "multiclass-fw-shared-congestion-v1" if multiclass else SOLVER_VERSION}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class PolicyEvaluator:
    def __init__(self, network, cache_dir=None, solver_progress=0, road_groups=None):
        self.network = network
        self.fingerprint = network_fingerprint(network)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.memory = {}
        self.cache_hits = 0
        self.solver_calls = 0
        self.solver_progress = solver_progress
        self.road_groups = road_groups

    def evaluate(self, tolls, tolerance, max_iterations, initial_flows=None):
        key = (policy_key(tolls), float(tolerance), int(max_iterations))
        digest = hashlib.sha256(json.dumps([self.fingerprint, key]).encode()).hexdigest()
        cache = None if self.cache_dir is None else self.cache_dir / (digest + ".npz")
        previous = self.memory.get(key)
        if previous is None and cache is not None and cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as arrays:
                    metadata = json.loads(str(arrays["metadata"].item()))
                    if metadata["digest"] == digest:
                        previous = Assignment(arrays["flows"].copy(), arrays["times"].copy(), arrays["tolls"].copy(),
                                              metadata["relative_gap"], metadata["iterations"], metadata["converged"])
                        if "class_ids" in metadata:
                            previous.class_flows = arrays["class_flows"].copy()
                            previous.class_ids = tuple(metadata["class_ids"])
                            previous.class_values_of_time = np.array(metadata["class_values_of_time"])
                            previous.class_relative_gaps = np.array(metadata["class_relative_gaps"])
                        if previous.flows.shape != (len(self.network.roads),) or not np.all(np.isfinite(previous.flows)):
                            previous = None
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                previous = None
        started = perf_counter()
        cached = previous is not None and previous.converged
        if cached:
            self.cache_hits += 1
            result = previous
        else:
            if previous is not None:
                initial_flows = warm_flows(previous)
            self.solver_calls += 1
            result = assign_traffic(self.network, dict(policy_key(tolls)), tolerance=tolerance,
                                    max_iterations=max_iterations, progress_every=self.solver_progress,
                                    initial_flows=initial_flows)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                metadata = {"digest": digest, "relative_gap": result.relative_gap,
                            "iterations": result.iterations, "converged": result.converged}
                extra = {}
                if result.class_flows is not None:
                    extra["class_flows"] = result.class_flows
                    metadata.update(class_ids=result.class_ids, class_values_of_time=result.class_values_of_time.tolist(),
                                    class_relative_gaps=result.class_relative_gaps.tolist())
                temporary = cache.with_suffix(".tmp")
                with temporary.open("wb") as file:
                    np.savez_compressed(file, flows=result.flows, times=result.travel_minutes,
                                        tolls=result.toll_dollars, metadata=np.array(json.dumps(metadata)), **extra)
                temporary.replace(cache)
        self.memory[key] = result
        row = {"policy_id": policy_id(tolls), "tolls": dict(policy_key(tolls)), "toll_count": len(policy_key(tolls)),
               **assignment_metrics(self.network, result), "requested_tolerance": tolerance,
               "max_iterations": max_iterations, "cached": cached, "evaluation_seconds": perf_counter() - started}
        if self.road_groups is not None:
            row[ROAD_DELAYS] = self.road_groups.delays(result)
        return result, row


def diverse_candidates(network, baseline, count, road_names=None, minimum_spacing_metres=1500):
    if count < 1 or minimum_spacing_metres < 0 or not math.isfinite(minimum_spacing_metres):
        raise ValueError("Candidate count must be positive and spacing finite/nonnegative.")
    names = {} if road_names is None else road_names
    ranked = shortlist_candidates(network, baseline, len(network.roads))
    by_id = {road.id: road for road in network.roads}
    for item in ranked:
        road = by_id[item["road_id"]]
        a = network.graph.nodes[road.source].get("position")
        b = network.graph.nodes[road.target].get("position")
        item["position"] = None if a is None or b is None else [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
        item["road_name"] = names.get(road.id, "")
    selected, used, corridors = [], set(), set()

    def take(item, reason):
        selected.append(dict(item, selection_reason=reason))
        used.add(item["road_id"])

    for item in ranked:
        corridor = item["road_name"] or "unknown"
        if corridor not in corridors:
            take(item, "first_used_segment_on_corridor")
            corridors.add(corridor)
            if len(selected) == count:
                return selected
    for item in ranked:
        if item["road_id"] in used:
            continue
        position = item["position"]
        if position is None or all(other["position"] is None or math.dist(xy(position), xy(other["position"])) >= minimum_spacing_metres for other in selected):
            take(item, "spatial_spacing")
            if len(selected) == count:
                return selected
    for item in ranked:
        if item["road_id"] not in used:
            take(item, "spacing_relaxed_to_fill_shortlist")
            if len(selected) == count:
                break
    return selected


def feasible(row, baseline, cap, guard=0, road_cap=None):
    return row["converged"] and (cap is None or row[ARTERIAL_DELAY] <=
        (1 + cap + guard) * baseline[ARTERIAL_DELAY] + 1e-9 * max(1.0, baseline[ARTERIAL_DELAY])) and (
        not row["tolls"] or road_cap_check(row, baseline, road_cap, guard=guard)["passes"])


def ranked(rows):
    return sorted(rows, key=lambda row: (row[TOTAL_TIME], row["toll_count"], policy_key(row["tolls"])))


def screen_best(rows, caps, max_sites=None, road_cap=None):
    baseline = next(row for row in rows if not row["tolls"])
    choices = [row for row in rows if max_sites is None or row["toll_count"] <= max_sites]
    return [{"spillover_cap": cap, "policy": ranked([row for row in choices if feasible(row, baseline, cap, road_cap=road_cap)])[0]}
            for cap in [None] + list(caps)]


def neighbors(key, candidates, prices, max_sites, price_step):
    current = dict(key)
    proposals = set()
    maximum = max(prices)
    for edge in candidates:
        if edge in current:
            levels = set([0.0] + list(prices))
            if price_step > 0:
                levels.update([current[edge] - price_step, current[edge] + price_step])
        elif len(current) < max_sites:
            levels = set(prices)
        else:
            levels = set()
        for amount in levels:
            if 0 <= amount <= maximum:
                proposal = dict(current)
                proposal[edge] = amount
                proposals.add(policy_key(proposal))
    if len(current) == max_sites:
        for removed in current:
            for added in candidates:
                if added not in current:
                    for price in prices:
                        proposal = {edge: amount for edge, amount in current.items() if edge != removed}
                        proposal[added] = price
                        proposals.add(policy_key(proposal))
    proposals.discard(key)
    return proposals


def stability(previous, current, tolerance):
    changes = {}
    movement = {}
    for name in METRICS:
        movement[name] = abs(current[name] - previous[name])
        changes[name] = movement[name] / max(abs(previous[name]), abs(current[name]), 1e-12)
    stable = bool(previous["converged"] and current["converged"] and
                  current["requested_tolerance"] < previous["requested_tolerance"] and
                  all(value <= tolerance for value in changes.values()))
    if ROAD_DELAYS in previous or ROAD_DELAYS in current:
        if set(previous.get(ROAD_DELAYS, {})) != set(current.get(ROAD_DELAYS, {})):
            raise ValueError("Road groups changed between refinement levels.")
        movement[ROAD_DELAYS] = {name: abs(value-previous[ROAD_DELAYS][name]) for name, value in current[ROAD_DELAYS].items()}
    return stable, changes, movement


def verified_comparisons(final_rows, caps, road_cap=None):
    baseline = next(row for row in final_rows if not row["tolls"])
    result = []
    baseline_valid = baseline.get("stable", False) and baseline["converged"]
    for cap in [None] + list(caps):
        accepted, borderline = [], []
        if baseline_valid:
            accepted.append(baseline)
            for row in final_rows:
                if not row["tolls"] or not row.get("stable", False) or not row["converged"]:
                    continue
                # Require the improvement to exceed the observed movement of
                # both objectives between the last two refinement levels.
                improves = row[TOTAL_TIME] + row["movement"][TOTAL_TIME] < baseline[TOTAL_TIME] - baseline["movement"][TOTAL_TIME]
                margin_passes = cap is None or row[ARTERIAL_DELAY] + row["movement"][ARTERIAL_DELAY] <= (
                    (1 + cap) * max(0.0, baseline[ARTERIAL_DELAY] - baseline["movement"][ARTERIAL_DELAY]) +
                    1e-9 * max(1.0, baseline[ARTERIAL_DELAY]))
                road_passes = road_cap_check(row, baseline, road_cap, use_movement=True)["passes"]
                if improves and margin_passes and road_passes:
                    accepted.append(row)
                elif feasible(row, baseline, cap, road_cap=road_cap):
                    borderline.append(row["policy_id"])
        result.append({"spillover_cap": cap, "baseline_verified": baseline_valid,
                       "policy": ranked(accepted)[0] if accepted else None,
                       "borderline_policy_ids": borderline})
    return result


def search_multiple_tolls(network, prices=(0.5, 1, 1.5, 2), caps=(0, 0.05, 0.10, 0.25),
                          candidate_ids=None, candidate_count=4, road_names=None, minimum_spacing_metres=1500,
                          max_sites=2, evaluation_budget=40, starts=2, price_step=0.25,
                          screen_tolerance=0.001, screen_iterations=3000,
                          refine_tolerance=0.0001, refine_iterations=5000, refine_passes=3,
                          stability_tolerance=0.005, finalists_per_cap=2, evaluator=None,
                          progress=None, on_update=None, road_cap=None, screen_only=False,
                          pair_selection="neighborhood"):
    prices = sorted(set(float(price) for price in prices))
    caps = sorted(set(float(cap) for cap in caps))
    if not prices or any(not math.isfinite(price) or price <= 0 for price in prices):
        raise ValueError("Prices must be positive and finite.")
    if any(not math.isfinite(cap) or cap < 0 for cap in caps):
        raise ValueError("Caps must be finite nonnegative fractions.")
    if max_sites not in (1, 2) or min(evaluation_budget, starts, screen_iterations, refine_iterations, finalists_per_cap) < 1:
        raise ValueError("Use one or two toll sites and positive budgets/counts.")
    if refine_passes < 2 or not 0 < refine_tolerance < screen_tolerance or not 0 < stability_tolerance < 1:
        raise ValueError("Use at least two refinement passes, a tighter refinement target, and stability tolerance between 0 and 1.")
    if not math.isfinite(price_step) or price_step < 0:
        raise ValueError("Price refinement step must be finite and nonnegative.")
    if road_cap is not None and (not math.isfinite(road_cap) or road_cap < 0):
        raise ValueError("Road delay cap must be a finite nonnegative fraction.")
    if pair_selection not in ("neighborhood", "constraint_aware"):
        raise ValueError("Unknown pair-selection method.")
    if pair_selection == "constraint_aware" and (max_sites != 2 or price_step != 0):
        raise ValueError("Constraint-aware selection uses two-site grids; set max_sites=2 and price_step=0.")
    evaluator = evaluator or PolicyEvaluator(network)
    names = {} if road_names is None else road_names
    announce = progress if progress is not None else lambda message: None
    evaluations, history, assignments = [], [], {}

    def notify(stage):
        if on_update is not None:
            on_update({"status": "running", "stage": stage, "screening_evaluations": evaluations,
                       "refinement_history": history})

    def screen(key, baseline_flows=None):
        announce(f"Screen {len(evaluations) + 1}/{evaluation_budget}: {dict(key) or 'no toll'}")
        assignment, row = evaluator.evaluate(dict(key), screen_tolerance, screen_iterations, baseline_flows)
        assignments[key] = assignment
        evaluations.append(row)
        announce(f"  gap {row['relative_gap']:.2e}; {row['iterations']} iterations; "
                 f"{'converged' if row['converged'] else 'NOT CONVERGED'}; {row['evaluation_seconds']:.1f}s")
        notify("screening")
        return row

    baseline = screen(())
    if not baseline["converged"]:
        raise ValueError("Screening baseline failed to converge; increase --screen-iterations.")
    baseline_flows = warm_flows(assignments[()])
    if candidate_ids is None:
        candidates = diverse_candidates(network, assignments[()], candidate_count, names, minimum_spacing_metres)
    else:
        eligible = {road.id for road in network.roads if road.toll_candidate}
        candidate_ids = list(dict.fromkeys(candidate_ids))
        if not candidate_ids or set(candidate_ids) - eligible:
            raise ValueError("Explicit candidate IDs must be toll-eligible roads.")
        candidates = [{"road_id": edge, "road_name": names.get(edge, ""), "selection_reason": "explicit"} for edge in candidate_ids]
    if not candidates:
        raise ValueError("No used toll-candidate segments were found.")
    ids = [item["road_id"] for item in candidates]
    required = 1 + len(ids) * len(prices)
    if evaluation_budget < required:
        raise ValueError(f"Budget must be at least {required} to include no toll and all single-site benchmarks.")
    for edge in ids:
        for price in prices:
            screen(((edge, price),), baseline_flows)
    seen = {policy_key(row["tolls"]) for row in evaluations}
    pair_selector = ConstraintAwarePairs(ids, prices, caps, road_cap) if pair_selection == "constraint_aware" and len(ids)>1 else None
    selection_history = []
    termination = "evaluation_budget"
    while len(evaluations) < evaluation_budget:
        if pair_selection == "constraint_aware":
            next_key, detail = pair_selector.choose(evaluations) if pair_selector else (None,{"reason":"fewer_than_two_sites"})
            if next_key is None:
                termination = detail["reason"]
                break
            selection_history.append(dict(detail,tolls=dict(next_key)))
            screen(next_key, baseline_flows)
            seen.add(next_key)
            continue
        seeds = {}
        for cap in [None] + caps:
            # Keep unconstrained objective seeds for exploration, including
            # policies whose intermediate road spillover is infeasible.
            seed_road_cap = None if cap is None else road_cap
            for row in ranked([row for row in evaluations if feasible(row, baseline, cap, road_cap=seed_road_cap)])[:starts]:
                seeds[policy_key(row["tolls"])] = row
        single_effect = {policy_key(row["tolls"])[0]: row[TOTAL_TIME] - baseline[TOTAL_TIME]
                         for row in evaluations if row["toll_count"] == 1 and row["converged"]}

        def estimate(key):
            value = 0.0
            for edge, price in key:
                points = sorted([(0.0, 0.0)] + [(amount, effect) for (site, amount), effect in single_effect.items() if site == edge])
                value += float(np.interp(price, [point[0] for point in points], [point[1] for point in points]))
            return value

        proposals = {}
        for key, seed in seeds.items():
            anchor = seed[TOTAL_TIME] - estimate(key)
            for neighbor in neighbors(key, ids, prices, max_sites, price_step):
                if neighbor not in seen:
                    score = anchor + estimate(neighbor)
                    proposals[neighbor] = min(proposals.get(neighbor, math.inf), score)
        if not proposals:
            termination = "no_unseen_neighbors_of_selected_starts"
            break
        # Approximate scores order proposals only. Actual route assignments
        # decide every comparison; this estimate never replaces a solve.
        next_key = min(proposals, key=lambda key: (proposals[key], key))
        screen(next_key, baseline_flows)
        seen.add(next_key)
    coarse_best = screen_best(evaluations, caps, road_cap=road_cap)
    single_best = screen_best(evaluations, caps, max_sites=1, road_cap=road_cap)
    pool = {(): baseline}
    for cap in [None] + caps:
        # Include near-boundary candidates so coarse feasibility does not
        # exclude a promising finalist solely because of numerical movement.
        options = [row for row in evaluations if feasible(row, baseline, cap, guard=0.02, road_cap=road_cap)]
        for row in ranked(options)[:finalists_per_cap]:
            pool[policy_key(row["tolls"])] = row
    for item in coarse_best + single_best:
        pool[policy_key(item["policy"]["tolls"])] = item["policy"]
    if screen_only:
        return {"status": "screening_complete", "candidates": candidates,
                "screening_evaluations": evaluations, "multi_site_screening_best": coarse_best,
                "single_site_screening_best": single_best, "finalist_policies": [dict(key) for key in pool],
                "screening_policy_count": len(evaluations), "termination_reason": termination,
                "pair_selection":pair_selection,"selection_history":selection_history,
                "individual_road_delay_cap": road_cap}
    previous, final_rows = {}, []
    target = refine_tolerance
    for pass_index in range(refine_passes):
        current = {}
        for key in pool:
            announce(f"Refinement {pass_index + 1}/{refine_passes}, target {target:.1e}: {dict(key) or 'no toll'}")
            assignment, row = evaluator.evaluate(dict(key), target, refine_iterations, warm_flows(assignments[key]))
            assignments[key] = assignment
            row = dict(row, refinement_pass=pass_index + 1, stable=False)
            if key in previous:
                row["stable"], row["metric_changes"], row["movement"] = stability(previous[key], row, stability_tolerance)
            else:
                row.update(metric_changes=None, movement={name: 0.0 for name in METRICS})
            current[key] = row
            history.append(row)
            announce(f"  gap {row['relative_gap']:.2e}; stable={row['stable']}; converged={row['converged']}; {row['evaluation_seconds']:.1f}s")
            notify("refinement")
        final_rows = list(current.values())
        if all(row["stable"] for row in final_rows):
            break
        previous = current
        if current[()]["converged"]:
            target /= 2
    refined = verified_comparisons(final_rows, caps, road_cap=road_cap)
    unresolved = [row["policy_id"] for row in final_rows if not row["stable"] or not row["converged"]]
    return {"status": "complete", "verification_status": "verified" if not unresolved else "partial" if refined[0]["baseline_verified"] else "unresolved",
            "network_fingerprint": evaluator.fingerprint, "candidates": candidates,
            "screening_evaluations": evaluations, "single_site_screening_best": single_best,
            "multi_site_screening_best": coarse_best, "refinement_history": history,
            "refined_finalists": final_rows, "verified_best_policies": refined,
            "unresolved_policy_ids": unresolved, "termination_reason": termination,
            "screening_policy_count": len(evaluations), "solver_calls": evaluator.solver_calls,
            "cache_hits": evaluator.cache_hits,
            "individual_road_delay_cap": road_cap,
            "pair_selection":pair_selection,"selection_history":selection_history,
            "scope": f"Budgeted {pair_selection} search; best verified policy only among refined finalists, not a global optimum.",
            "verification_note": "Observed metric-change margins are numerical safeguards, not formal error bounds. Unresolved or borderline finalists are not reported as verified improvements."}
