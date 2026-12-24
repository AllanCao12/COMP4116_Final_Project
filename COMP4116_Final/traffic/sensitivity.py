"""Controlled synthetic demand-distribution and value-of-time case construction."""

import copy
import math

from traffic.scenarios import distributed_scenarios


def sensitivity_cases(source, base_settings, config):
    cases = []
    for distribution in config["distributions"]:
        settings = copy.deepcopy(base_settings)
        settings["multipliers"] = [config["demand_multiplier"]]
        shares = distribution.get("commute_shares")
        if shares:
            groups = {group["name"]: group for group in settings["groups"]}
            if set(shares) - set(groups) or any(not math.isfinite(s) or s <= 0 for s in shares.values()):
                raise ValueError("Commute shares must be positive and reference existing group names.")
            total = sum(groups[name]["vehicles_per_hour"] for name in shares)
            for name, share in shares.items():
                groups[name]["vehicles_per_hour"] = total * share / sum(shares.values())
        weights = distribution.get("downtown_destination_weights")
        if weights:
            for group in settings["groups"]:
                if set(group["destinations"]) == set(weights):
                    group["destinations"] = dict(weights)
        base = distributed_scenarios(source, settings)[0]
        for profile in config["value_of_time_profiles"]:
            data = copy.deepcopy(base)
            classes = profile.get("classes")
            if classes:
                if len({c["name"] for c in classes}) != len(classes):
                    raise ValueError("Class names must be unique.")
                if any(not math.isfinite(c["share"]) or c["share"] <= 0 or not math.isfinite(c["value"]) or c["value"] <= 0 for c in classes):
                    raise ValueError("Class shares and time values must be positive and finite.")
                total_share = sum(c["share"] for c in classes)
                data["demand"] = [{**row, "vehicles_per_hour": row["vehicles_per_hour"] * c["share"] / total_share,
                                   "traveler_class": c["name"], "value_of_time_dollars_per_hour": c["value"]}
                                  for row in base["demand"] for c in classes]
                mean_value = sum(c["share"] * c["value"] for c in classes) / total_share
            else:
                mean_value = profile["shared_value"]
                if not math.isfinite(mean_value) or mean_value <= 0:
                    raise ValueError("Shared time values must be positive and finite.")
            data["value_of_time_dollars_per_hour"] = mean_value
            case_id = distribution["name"] + "__" + profile["name"]
            data["scenario"].update(name=case_id, distribution=distribution, value_of_time_profile=profile,
                                    mean_value_of_time_dollars_per_hour=mean_value)
            cases.append({"case_id": case_id, "distribution": distribution["name"], "profile": profile["name"], "data": data})
    return cases
