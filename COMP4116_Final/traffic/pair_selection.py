"""Constraint-aware ordering of two-site grid trials; predictions never replace solves."""

from itertools import combinations, product
import math

import numpy as np

from traffic.road_protection import ROAD_DELAYS


TOTAL_TIME = "total_travel_vehicle_minutes_per_hour"
ARTERIAL_DELAY = "arterial_delay_vehicle_minutes_per_hour"


class ConstraintAwarePairs:
    """Predict several metrics, learn pair interactions, and rotate constraint targets.

    The residual model is a small ridge fit per location pair, through the origin
    in normalized toll-product space. It is an ordering heuristic, not a traffic
    model or a statistical confidence bound. Defaults are engineering choices.
    """

    def __init__(self, candidates, prices, caps, road_cap=None, ridge=.05,
                 exploration_weight=.005, exploration_interval=4):
        self.candidates = tuple(sorted(candidates))
        self.prices = tuple(sorted(prices))
        if len(set(self.candidates)) != len(self.candidates) or len(self.candidates) < 2:
            raise ValueError("Pair selection requires at least two distinct candidate sites.")
        if not self.prices or any(not math.isfinite(p) or p <= 0 for p in self.prices):
            raise ValueError("Pair prices must be finite and positive.")
        if not math.isfinite(ridge) or ridge <= 0 or not math.isfinite(exploration_weight) or exploration_weight < 0 or exploration_interval < 1:
            raise ValueError("Use positive ridge/interval and nonnegative exploration weight.")
        if any(not math.isfinite(cap) or cap<0 for cap in caps) or (road_cap is not None and (not math.isfinite(road_cap) or road_cap<0)):
            raise ValueError("Delay caps must be finite and nonnegative.")
        self.targets = [(None, road_cap)] + [(cap, road_cap) for cap in caps]
        # An unrestricted exploration target can cross an infeasible intermediate.
        if road_cap is not None:
            self.targets.append((None, None))
        self.road_cap, self.ridge = road_cap, ridge
        self.exploration_weight, self.exploration_interval = exploration_weight, exploration_interval
        self.keys = [((a,p),(b,q)) for a,b in combinations(self.candidates,2) for p,q in product(self.prices,repeat=2)]

    def choose(self, rows):
        baseline = next(row for row in rows if not row["tolls"])
        road_names = tuple(sorted(baseline.get(ROAD_DELAYS, {})))
        if self.road_cap is not None and not road_names:
            raise ValueError("Road-aware pair selection requires road-delay vectors.")
        def vector(row):
            return np.array([row[TOTAL_TIME],row[ARTERIAL_DELAY]] + [row[ROAD_DELAYS][name] for name in road_names])
        base = vector(baseline)
        singles, observations, seen = {}, {}, set()
        for row in rows:
            key = tuple(sorted(row["tolls"].items()))
            seen.add(key)
            if row["converged"] and len(key)==1:
                singles[key[0]] = vector(row)-base
        required = {(site,p) for site in self.candidates for p in self.prices}
        if not required <= set(singles):
            raise ValueError("Converged trials at every single-site grid point are required.")
        for row in rows:
            key = tuple(sorted(row["tolls"].items()))
            if len(key)==2 and row["converged"]:
                (a,p),(b,q) = key
                if (a,p) in singles and (b,q) in singles:
                    residual = vector(row)-base-singles[(a,p)]-singles[(b,q)]
                    observations.setdefault((a,b),[]).append((p,q,residual))
        remaining = [key for key in self.keys if key not in seen]
        if not remaining:
            return None, {"reason":"all_grid_pairs_evaluated"}
        scale = max(self.prices)
        pair_counts = {pair:len(observations.get(pair,[])) for pair in combinations(self.candidates,2)}
        coefficients = {}
        for pair, records in observations.items():
            basis = np.array([p*q/scale**2 for p,q,_ in records])
            residuals = np.stack([r for _,_,r in records])
            coefficients[pair] = basis @ residuals / (basis @ basis+self.ridge)
        trial = sum(len(key)==2 for key in seen)
        cap, road_cap = self.targets[trial % len(self.targets)]
        exploration = trial > 0 and trial % self.exploration_interval == 0
        uncovered = {pair for pair,count in pair_counts.items() if count==0}
        # First inspect every location pair; a favorable single toll need not be
        # part of the best constrained pair.
        if uncovered:
            available_uncovered = [key for key in remaining if (key[0][0],key[1][0]) in uncovered]
            if available_uncovered:
                remaining = available_uncovered
            else:
                # A whole pair's price grid can fail to converge. Do not let
                # its missing observations block valid remaining trials.
                uncovered = set()
        scored = []
        for key in remaining:
            (a,p),(b,q) = key
            pair = (a,b)
            predicted = np.maximum(0,base+singles[(a,p)]+singles[(b,q)]+
                                   (p*q/scale**2)*coefficients.get(pair,0))
            violation = 0.0
            if cap is not None:
                violation = max(violation,(predicted[1]-(1+cap)*base[1])/max(base[1],1))
            if road_cap is not None:
                excess = predicted[2:]-(1+road_cap)*base[2:]-1e-8*np.maximum(1,base[2:])
                # This normalization orders *predictions*. It does not exempt
                # quiet roads from the actual strict relative constraint.
                violation = max(violation,float(np.max(excess/np.maximum(base[2:],1))))
            records = observations.get(pair,[])
            distance = min((math.hypot((p-u)/scale,(q-v)/scale) for u,v,_ in records),default=1.0)
            adjusted = predicted[0]-self.exploration_weight*base[0]*distance/math.sqrt(1+len(records))
            score = (violation>0, max(0,violation), -distance if exploration else adjusted,
                     adjusted if exploration else -distance, key)
            scored.append((score,key,predicted,distance))
        _,key,predicted,distance = min(scored,key=lambda item:item[0])
        return key, {"target_aggregate_cap":cap,"target_road_cap":road_cap,
                     "coverage_trial":bool(uncovered),"exploration_trial":exploration,
                     "predicted_total_time":float(predicted[0]),"predicted_arterial_delay":float(predicted[1]),
                     "normalized_price_distance":distance,"pair_observations":pair_counts[(key[0][0],key[1][0])]}
