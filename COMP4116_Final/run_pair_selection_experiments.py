"""Compare pair selectors, polish prices, and report optional road protection."""

import argparse
import csv
import json
from collections import deque
from pathlib import Path

from traffic.geo import write_json
from policy_grid import enumerate_policies
from traffic.advanced_search import (PolicyEvaluator,TOTAL_TIME,ARTERIAL_DELAY,policy_key,ranked,feasible,
    screen_best,search_multiple_tolls,stability,verified_comparisons)
from traffic.assignment import warm_flows
from traffic.model import load_network
from traffic.pair_selection import ConstraintAwarePairs
from traffic.policy_menu import policy_menu
from traffic.reproducibility import ROOT,RunRecorder
from traffic.road_protection import ROAD_DELAYS,RoadDelayGroups,road_cap_check


class RecordedOracle:
    def __init__(self,evaluator,rows,assignments,tolerance,iterations):
        self.evaluator,self.rows,self.assignments=evaluator,rows,assignments
        self.tolerance,self.iterations=tolerance,iterations
        self.solver_calls=self.cache_hits=0
        self.fingerprint=evaluator.fingerprint

    def evaluate(self,tolls,tolerance,max_iterations,initial_flows=None):
        if (tolerance,max_iterations)!=(self.tolerance,self.iterations):
            raise ValueError("All selectors must query the identical recorded screening oracle.")
        key=policy_key(tolls)
        if key not in self.rows: raise ValueError("Selector left the declared price/location grid.")
        if key not in self.assignments:
            self.assignments[key],_=self.evaluator.evaluate(tolls,tolerance,max_iterations,initial_flows)
        self.cache_hits+=1
        return self.assignments[key],dict(self.rows[key],cached=True,evaluation_seconds=0)


def selected_pool(rows,caps,road_cap=None):
    baseline=next(r for r in rows if not r["tolls"])
    pool={()}
    for cap in [None]+list(caps):
        pool.update(policy_key(r["tolls"]) for r in ranked([r for r in rows if feasible(r,baseline,cap,guard=.02,road_cap=road_cap)])[:2])
    for item in screen_best(rows,list(caps),road_cap=road_cap): pool.add(policy_key(item["policy"]["tolls"]))
    return pool


def price_proposals(rows,caps,road_cap,step,candidates,maximum):
    """Round-robin coordinate moves around distinct objective winners."""
    seeds=[]
    for constraint in [None,road_cap]:
        for item in screen_best(rows,list(caps),road_cap=constraint):
            key=policy_key(item["policy"]["tolls"])
            if key and key not in seeds: seeds.append(key)
    queues=[]
    for key in seeds:
        proposals=[]
        for site,price in key:
            for direction in [-1,1]:
                amount=round(price+direction*step,8)
                if 0<=amount<=maximum:
                    trial=dict(key);trial[site]=amount;proposals.append(policy_key(trial))
        if len(key)==1:
            for site in candidates:
                if site not in dict(key): proposals.append(policy_key(dict(key,**{site:.05})))
        queues.append(deque(proposals))
    result=[]
    while any(queues):
        for queue in queues:
            if queue:
                key=queue.popleft()
                if key not in result:result.append(key)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings",type=Path,default=ROOT/"data/pair_selection_settings.json")
    parser.add_argument("--output",type=Path,default=ROOT/"results/pair_selection_v2")
    parser.add_argument("--case",action="append",help="Select cases; repeat as needed")
    parser.add_argument("--benchmark-only",action="store_true",help="Recorded development grids only; no price polishing or new traffic solves")
    args=parser.parse_args(argv)
    config=json.loads(args.settings.read_text(encoding="utf-8"))
    cases=[c for c in config["cases"] if not args.case or c["name"] in args.case]
    if not cases or (args.case and set(args.case)-{c["name"] for c in cases}):parser.error("Unknown case.")
    if args.benchmark_only and any(not c.get("recorded_grid") for c in cases):parser.error("Benchmark-only requires recorded grids.")
    source=ROOT/config["candidate_source"]; lookup=ROOT/config["road_lookup"]
    candidates=[r["road_id"] for r in json.loads(source.read_text(encoding="utf-8"))["candidates"]]
    with lookup.open(encoding="utf-8") as file:names={r["edge_id"]:r["road_name"] for r in csv.DictReader(file)}
    args.output.mkdir(parents=True,exist_ok=True)
    inputs=[args.settings,source,lookup]+[ROOT/c["network"] for c in cases]
    inputs += [ROOT/c[key] for c in cases for key in ["recorded_grid","recorded_summary"] if key in c]
    recorder=RunRecorder("constraint_aware_pair_selection",args.output,inputs,vars(args),[
        "Reference and Kanata-heavy grids are development cases; Barrhaven-heavy is a new held-out grid for the selector.",
        "Legacy and new strategies use identical screening policy results, initialization, grid and per-model budgets; this package constructs that grid afresh.",
        "Small-price/coordinate polishing is separate from the matched-grid selector benchmark.",
        "No improving strict-road policy found triggers an explicitly labeled aggregate-only fallback, not an infeasibility theorem.",
        "Refined winners are best among checked finalists, not certified global continuous-price optima."])
    cache=args.output/"cache";cache.mkdir(exist_ok=True)
    results=[]
    caps=config["benchmark_caps"];target=config["screen_tolerance"];iterations=config["screen_iterations"]
    models={"aggregate_only":None,"aggregate_and_road50":config["road_cap"]}
    try:
        for case in cases:
            label=case["name"];folder=args.output/label;folder.mkdir(exist_ok=True)
            network=load_network(ROOT/case["network"])
            groups=RoadDelayGroups(network,names)
            evaluator=PolicyEvaluator(network,ROOT/"results/road_cap_models/cache" if args.benchmark_only else cache,road_groups=groups)
            rows,assignments={},{}
            print(f"CASE {label} ({case['role']})",flush=True)
            if case.get("recorded_grid"):
                prior=json.loads((ROOT/case["recorded_summary"]).read_text(encoding="utf-8"))
                if prior["network_fingerprint"]!=evaluator.fingerprint:raise ValueError("Recorded grid/network mismatch.")
                recorded=json.loads((ROOT/case["recorded_grid"]).read_text(encoding="utf-8"))
                rows={policy_key(r["tolls"]):r for r in recorded["rows"]}
                base,_=evaluator.evaluate({},target,iterations)
                assignments[()]=base
            else:
                base,row=evaluator.evaluate({},target,iterations)
                if not row["converged"]:raise ValueError("Held-out baseline did not converge.")
                rows[()]=row;assignments[()]=base
                policies=list(enumerate_policies(candidates,config["prices"]))
                for index,tolls in enumerate(policies,1):
                    assigned,row=evaluator.evaluate(tolls,target,iterations,warm_flows(base))
                    key=policy_key(tolls);rows[key]=row;assignments[key]=assigned
                    print(f"  Grid {index}/{len(policies)}: {tolls or 'no toll'}, converged={row['converged']}",flush=True)
                    write_json(folder/"screening.json",{"status":"running","rows":list(rows.values())})
            declared={policy_key(p) for p in enumerate_policies(candidates,config["prices"])}
            if set(rows)!=declared or not all(r["converged"] for r in rows.values()):raise ValueError("Incomplete or unconverged grid.")
            write_json(folder/"screening.json",{"status":"complete","rows":list(rows.values())})
            strategies,comparisons={},[]
            pool={()}
            for model,road_cap in models.items():
                exact=screen_best(list(rows.values()),caps,road_cap=road_cap)
                strategies[model]={}
                for method,budget in [("neighborhood",min(config["budgets"]))]+[("constraint_aware",b) for b in config["budgets"]]:
                    oracle=RecordedOracle(evaluator,rows,assignments,target,iterations)
                    run=search_multiple_tolls(network,prices=config["prices"],caps=caps,candidate_ids=candidates,
                        road_names=names,evaluation_budget=budget,price_step=0,evaluator=oracle,road_cap=road_cap,
                        screen_tolerance=target,screen_iterations=iterations,screen_only=True,pair_selection=method)
                    name=f"{method}_{budget}";strategies[model][name]=run
                    pool.update(policy_key(p) for p in run["finalist_policies"])
                    for full,chosen in zip(exact,run["multi_site_screening_best"]):
                        comparisons.append({"model":model,"strategy":name,"cap":full["spillover_cap"],
                            "screen_regret_percent":100*(chosen["policy"][TOTAL_TIME]/full["policy"][TOTAL_TIME]-1),
                            "query_count":run["screening_policy_count"],"screen_policy":chosen["policy"]["tolls"],
                            "full_grid_screen_policy":full["policy"]["tolls"]})
                    print(f"  {model}: {name}, {run['screening_policy_count']} queries",flush=True)
                pool.update(selected_pool(list(rows.values()),caps,road_cap))
            write_json(folder/"strategies.json",{"strategies":strategies,"comparisons":comparisons})
            if args.benchmark_only:
                result={"case":case,"screen_comparisons":comparisons,"strategies":strategies,"status":"complete"}
                results.append(result);write_json(folder/"summary.json",result)
                continue
            coarse_rows=list(rows.values());polish=[]

            def extra(key,kind):
                if key in rows:return rows[key]
                nearest=min(assignments,key=lambda other:sum((dict(key).get(s,0)-dict(other).get(s,0))**2 for s in candidates))
                assigned,row=evaluator.evaluate(dict(key),target,iterations,warm_flows(assignments[nearest]))
                rows[key]=row;assignments[key]=assigned
                polish.append(dict(row,proposal_kind=kind))
                print(f"  Polish {len(polish)}/{config['price_polish_budget']}: {dict(key)}, converged={row['converged']}",flush=True)
                write_json(folder/"price_polish.json",{"status":"running","rows":polish})
                return row

            for site in candidates:
                for price in config["small_prices"]:extra(policy_key({site:price}),"small_price_single")
            fine=ConstraintAwarePairs(candidates,config["small_prices"],config["report_caps"],config["road_cap"])
            fine_rows=[rows[()]]+[rows[policy_key({s:p})] for s in candidates for p in config["small_prices"]]
            for _ in range(config["small_pair_trials"]):
                key,detail=fine.choose(fine_rows)
                if key is None or len(polish)>=config["price_polish_budget"]:break
                fine_rows.append(extra(key,"small_price_pair"))
            proposals=price_proposals(coarse_rows,config["report_caps"],config["road_cap"],
                config["price_polish_step"],candidates,config["maximum_polished_price"])
            for key in proposals:
                if len(polish)>=config["price_polish_budget"]:break
                extra(key,"objective_winner_coordinate")
            for road_cap in models.values():pool.update(selected_pool(list(rows.values()),caps,road_cap))
            write_json(folder/"price_polish.json",{"status":"complete","rows":polish,"budget":config["price_polish_budget"]})
            finalists,history=[],[]
            for index,key in enumerate(sorted(pool,key=lambda k:(bool(k),k)),1):
                previous=None;assigned=assignments.get(key)
                if assigned is None:assigned,_=evaluator.evaluate(dict(key),target,iterations,warm_flows(base))
                levels=[]
                for tolerance in config["refinement_tolerances"]:
                    for attempt in range(config["refinement_attempts"]):
                        assigned,row=evaluator.evaluate(dict(key),tolerance,config["refinement_iterations"],warm_flows(assigned))
                        history.append(dict(row,attempt=attempt+1))
                        if row["converged"]:break
                    levels.append(row)
                final=dict(levels[-1]);final["stable"],final["metric_changes"],final["movement"]=stability(levels[0],final,config["metric_stability_fraction"])
                finalists.append(final)
                print(f"  Refined {index}/{len(pool)}: {dict(key) or 'no toll'}, stable={final['stable']}, converged={final['converged']}",flush=True)
                write_json(folder/"refinement.json",{"status":"running","finalists":finalists,"history":history})
            baseline=next(r for r in finalists if not r["tolls"])
            for row in comparisons:
                run=strategies[row["model"]][row["strategy"]]
                keys={policy_key(p) for p in run["finalist_policies"]}
                subset=[r for r in finalists if policy_key(r["tolls"]) in keys]
                road_cap=models[row["model"]]
                selected=next(r["policy"] for r in verified_comparisons(subset,caps,road_cap) if r["spillover_cap"]==row["cap"])
                full_keys={policy_key(r["tolls"]) for r in coarse_rows}
                full_selected=next(r["policy"] for r in verified_comparisons([r for r in finalists if policy_key(r["tolls"]) in full_keys],caps,road_cap) if r["spillover_cap"]==row["cap"])
                row["refined_policy"]=None if selected is None else selected["tolls"]
                row["refined_time_reduction_percent"]=None if selected is None else 100*(1-selected[TOTAL_TIME]/baseline[TOTAL_TIME])
                row["refined_gap_to_checked_grid_finalists_percent"]=None if selected is None or full_selected is None else 100*(selected[TOTAL_TIME]/full_selected[TOTAL_TIME]-1)
            menu=policy_menu(finalists,config["report_caps"],config["road_cap"])
            result={"status":"complete","case":case,"network_fingerprint":evaluator.fingerprint,
                "grid_policy_count":len(coarse_rows),"polish_policy_count":len(polish),"screen_all_converged":all(r["converged"] for r in rows.values()),
                "all_finalists_stable":all(r["converged"] and r["stable"] for r in finalists),
                "finalists":finalists,"refinement_history":history,"strategies":strategies,"screen_comparisons":comparisons,
                "menu":menu,"protected_roads":len(groups.labels),"scope":"Matched coarse-grid comparisons and separately polished prices; menu winners best among checked finalists."}
            results.append(result);write_json(folder/"summary.json",result)
            write_json(folder/"refinement.json",{"status":"complete","finalists":finalists,"history":history})
            write_json(args.output/"summary.json",{"status":"running","config":config,"cases":results})
        summary={"status":"complete","benchmark_only":args.benchmark_only,"config":config,"cases":results}
        write_json(args.output/"summary.json",summary)
        with (args.output/"strategy_comparison.csv").open("w",newline="",encoding="utf-8") as file:
            records=[dict(case=c["case"]["name"],role=c["case"]["role"],**r) for c in results for r in c["screen_comparisons"]]
            writer=csv.DictWriter(file,fieldnames=list(records[0]));writer.writeheader()
            writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in r.items()} for r in records)
        recorder.finish("complete",{"cases":[{"case":r["case"]["name"],"all_finalists_stable":r.get("all_finalists_stable")} for r in results],"benchmark_only":args.benchmark_only})
        print("Pair-selection experiment complete.",flush=True)
    except Exception as error:
        recorder.finish("failed",{"error":str(error)});raise
    return 0


if __name__=="__main__":raise SystemExit(main())
