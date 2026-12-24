# Ottawa congestion pricing: minimal reproduction package

This package rebuilds the study's modeled network from a retained subset of real City of Ottawa road geometry, generates synthetic trip demand from small settings files, computes the no-toll baseline, and reruns the main toll comparisons. No historical result folders, cached traffic assignments, virtual environment, raw city-wide downloads, or pregenerated synthetic OD datasets are supplied.

## Setup

Use Python 3.9-3.11 for the pinned dependency versions. This package was tested on Python 3.9 with NetworkX 3.2.1, NumPy 1.25.2, SciPy 1.13.1, and Matplotlib 3.7.2. These pins match the environment checked during submission cleanup; individual original run manifests retain their own actual dependency versions. On a machine with several interpreters, `py -3.11 -m venv .venv` can select a compatible interpreter explicitly.

Run PowerShell in the extracted COMP4116_minimal folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Reproduce the baseline

```powershell
.\.venv\Scripts\python.exe run_experiment.py baseline
```

The command first regenerates the modeled networks and road-name lookup under generated/. It then solves the reference 12,000-trip/hour no-toll scenario at relative-gap tolerance 5e-5. Outputs under results/baseline/ include summary.json, road_flows.csv, and network.png. The recorded baseline mean was approximately **20.4764 minutes**. Solver progress is printed during the run.

## Recalculate the five reported reference policies

```powershell
.\.venv\Scripts\python.exe run_experiment.py policies
```

This actually solves the traffic model for the declared policies in data/reported_policies.json. It does not substitute the expected result table for calculation, and it does not rediscover the tolls. Outputs under results/policies/ include comparison.csv, full summary.json, and high-resolution PNG/vector-PDF comparison figures.

| Policy | Toll prices | Recorded mean minutes | Recorded total-time saving |
| --- | --- | ---: | ---: |
| Baseline | None | 20.4764 | 0% |
| Intermediate | C $0.50 | 20.0875 | 1.900% |
| Final 10% aggregate cap | A $0.25; C $0.50 | 19.9308 | 2.664% |
| Final 25% aggregate cap / unrestricted | B $0.75; C $0.60 | 19.6208 | 4.178% |
| Additional 50% per-road cap | A $0.05; C $0.25 | 20.2358 | 1.175% |

The full recorded reference table is data/reported_reference_results.csv. New calculations may differ slightly because the original study used cached warm starts and particular iteration histories. Compare at the documented numerical precision, not byte-for-byte. The raw caps_met column applies the declared caps to the rerun values; it is distinct from a formal numerical error bound. The original detailed experiment used observed-movement safeguards and its original archived records remain in the complete project.

## Search for toll policies afresh

```powershell
.\.venv\Scripts\python.exe run_experiment.py search
```

The default reference search freshly screens **113 policies**: four fixed sites, prices $0.25/$0.50/$0.75/$1.00, and up to two sites, including no toll. It compares the original neighborhood selector (40 queries) and constraint-aware selectors (40/64 queries) using the identical screening oracle. It separately tests small prices and coordinate price adjustments and refines selected finalists. This takes longer than the five-policy comparison and prints progress.

The four sites are the frozen shortlist from the original baseline-based, geographically spaced/corridor-diverse selection. Keeping that shortlist fixed preserves the comparison grid; it does not claim every eligible highway segment was searched. All price lists, budgets, caps, and numerical targets are in data/pair_selection_settings.json. Predictions order trials; actual route assignment determines evaluated outcomes. Final menus are best among checked finalists, without a global optimality guarantee.

Other retained demand mixes are optional:

```powershell
.\.venv\Scripts\python.exe run_experiment.py baseline --case kanata_heavy_20
.\.venv\Scripts\python.exe run_experiment.py search --case reference_20 --case kanata_heavy_20 --case barrhaven_heavy_20
```

Use --output PATH for a separate result directory. Each command creates a new RunRecorder source/input/result record under history/runs/. Local caches created by a search can speed up later reruns; the archive ships without them.

This minimal package reproduces the main homogeneous 12,000-trip experiment. The complete historical sensitivity, spatial-transfer, 24,000-trip continuation, and special precision-follow-up runners are retained in the full working project and are outside this trimmed archive. Do not describe the minimal archive as replaying every historical experiment.

## Locations, model, and data

- A / e001512: Highway 417 eastbound, Pinecrest/Greenbank toward Woodroffe.
- B / e004543: Highway 417 eastbound, Woodroffe toward Maitland.
- C / e008944: Highway 417 eastbound, Carling/Kirkwood toward Parkdale.
- D / e007798: Highway 416 northbound near interchange 72, also shortlisted.

Road geometry and classifications are real; speeds, capacities, time valuations, trip totals, and endpoint weights are assumptions. The reference demand has 4,500 Kanata trips, 3,000 Barrhaven trips, and 4,500 specified background trips per hour, using 12 representative junctions and 26 OD pairs. It is a static nonatomic model, with no individual vehicle movement or departure clock.

Travel times use t=t0*(1+0.15*(flow/capacity)^4). Drivers minimize physical minutes plus 60*toll/value_of_time. The authority minimizes total physical time, including background traffic, excluding toll payments. Arterial limits constrain congestion delay above free flow, not traffic volumes. The optional road cap groups all segments/directions of each named arterial.

The East Ottawa point lies on an eastbound highway segment. Its downtown-bound demand routes through Innes Road to reverse direction, producing an illustrative ramp bottleneck. This origin-placement effect is retained so the model matches the original experiment.

data/selected_roads.geojson is a retained subset of public city road data, not a generated synthetic road dataset. It is included so baseline reproduction does not depend on a live web service. data/road_selection_provenance.json records download sources, matching parameters, and selection counts. The original selection used a 5,000-vehicle/day activity threshold for additional smaller roads and retained core road classes; daily counts were not used as hourly demand or capacity.

- Roads: https://maps.ottawa.ca/arcgis/rest/services/Road_Information/MapServer/3
- Midblock activity: https://services.arcgis.com/G6F8XLCl5KtAlZ2G/arcgis/rest/services/Transportation_Midblock_Volume_2025/FeatureServer/0

## Essential source map

| File | Purpose |
| --- | --- |
| run_experiment.py | Build inputs and run baseline, reported-policy evaluation, or search |
| convert_ottawa_network.py | Convert selected city geometry into the directed graph |
| run_baseline.py | Export an assignment's metrics, per-road flows, and network image |
| run_pair_selection_experiments.py | Fresh grid comparison, pair selection, and price polishing |
| policy_grid.py | Enumerate the declared finite policy grid |
| traffic/model.py | Graph/road/demand structures and validation |
| traffic/assignment.py | Standard BPR/Frank-Wolfe route-equilibrium implementation |
| traffic/advanced_search.py | Cached policy evaluation, neighborhood search, and numerical checks |
| traffic/toll_search.py | Shared baseline congestion ranking and search metric constants |
| traffic/pair_selection.py | Constraint-aware ordering of pair trials |
| traffic/road_protection.py | Named-road delay aggregation and caps |
| traffic/policy_menu.py | Objective-specific policy selection |
| traffic/scenarios.py; sensitivity.py | Generate demand cases from settings |
| traffic/evaluation.py | Physical-time, delay, revenue, and class metrics |
| traffic/multiclass.py | Assignment backend imported for supported traveler-class inputs |
| traffic/geo.py | Only the required original geometry/JSON helpers |
| traffic/reproducibility.py | Freeze each new run's source, inputs, arguments, versions, and results |

The mathematical core is copied from the working project. Packaging changes remove historical-result dependencies, move shared geometry helpers, and add the small command wrapper; they do not revise the traffic model or objectives.
