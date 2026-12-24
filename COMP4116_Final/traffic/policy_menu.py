"""Separate best checked policies for alternative experimental restrictions."""

from traffic.advanced_search import verified_comparisons


def policy_menu(final_rows, caps=(.10,.25), road_cap=.50):
    aggregate=verified_comparisons(final_rows,list(caps))
    strict=verified_comparisons(final_rows,list(caps),road_cap=road_cap)
    items=[]
    def entry(name,comparison,cap,individual,fallback=None):
        policy=comparison["policy"]
        improves=policy is not None and bool(policy["tolls"])
        return {"objective":name,"aggregate_cap":cap,"individual_road_cap":individual,
                "status":"baseline_unresolved" if policy is None else "improvement_found" if improves else "no_verified_improvement_found",
                "best_checked_policy":policy,"improving_policy":policy if improves else None,
                "fallback":fallback if policy is not None and not improves else None,
                "scope":"Best among checked finalists; absence of an improving policy is not a proof of infeasibility over all roads/prices."}
    items.append(entry("minimum_total_travel_time",aggregate[0],None,None))
    for index,cap in enumerate(caps,1):
        items.append(entry(f"aggregate_{100*cap:g}",aggregate[index],cap,None))
        fallback={"objective":f"aggregate_{100*cap:g}","policy":aggregate[index]["policy"],
                  "individual_road_cap_enforced":False,"note":"Explicitly relax only the individual-road cap; preserve the aggregate cap."}
        items.append(entry(f"aggregate_{100*cap:g}_and_road_{100*road_cap:g}",strict[index],cap,road_cap,fallback))
    return items
