"""Explicit per-road arterial-delay constraints alongside the aggregate cap."""

import math
import re

import numpy as np


ROAD_DELAYS = "road_delay_vehicle_minutes_per_hour"


class RoadDelayGroups:
    def __init__(self, network, names=None, unit="named_arterial"):
        if unit not in ("named_arterial", "directed_segment"):
            raise ValueError("Road protection unit must be named_arterial or directed_segment.")
        names = names or {}
        labels, indices, positions = {}, [], []
        for index, road in enumerate(network.roads):
            if road.road_type != "arterial":
                continue
            name = re.sub(r"\s+", " ", names.get(road.id, "").strip())
            key = name.casefold() if unit == "named_arterial" and name else "edge:" + road.id
            if key not in labels:
                labels[key] = (len(labels), name if unit == "named_arterial" and name else road.id)
            indices.append(index)
            positions.append(labels[key][0])
        self.labels = [value[1] for value in labels.values()]
        self.indices = np.array(indices, dtype=int)
        self.groups = np.array(positions, dtype=int)
        self.free = np.array([road.free_flow_minutes for road in network.roads])
        self.unit = unit

    def delays(self, result):
        delay = result.flows[self.indices] * (result.travel_minutes[self.indices] - self.free[self.indices])
        grouped = np.bincount(self.groups, weights=delay, minlength=len(self.labels))
        return {name: float(value) for name, value in zip(self.labels, grouped)}


def road_cap_check(row, baseline, cap, use_movement=False, guard=0):
    if cap is None:
        return {"passes": True, "violations": [], "protected_road_count": 0}
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("Road delay cap must be a finite nonnegative fraction.")
    before, after = baseline.get(ROAD_DELAYS), row.get(ROAD_DELAYS)
    if before is None or after is None or set(before) != set(after):
        raise ValueError("Per-road constraints require matching road-delay groups on the baseline and policy.")
    base_move = baseline.get("movement", {}).get(ROAD_DELAYS, {}) if use_movement else {}
    move = row.get("movement", {}).get(ROAD_DELAYS, {}) if use_movement else {}
    if use_movement and (set(base_move) != set(before) or set(move) != set(before)):
        raise ValueError("Verified road protection requires two-level movement for every protected road.")
    violations = []
    for name, original in before.items():
        lower = max(0.0, original - base_move.get(name, 0.0))
        upper = after[name] + move.get(name, 0.0)
        allowed = (1 + cap + guard) * lower
        epsilon = 1e-8 * max(1.0, abs(original))
        if upper > allowed + epsilon:
            violations.append({"road": name, "baseline_delay": original, "policy_delay": after[name],
                               "baseline_lower": lower, "policy_upper": upper, "allowed": allowed,
                               "excess": upper-allowed,
                               "raw_increase_percent": None if original <= 0 else 100*(after[name]/original-1),
                               "zero_baseline": original == 0})
    violations.sort(key=lambda item: -item["excess"])
    return {"passes": not violations, "violations": violations, "protected_road_count": len(before)}
