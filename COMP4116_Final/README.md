# Ottawa congestion pricing:

# Reproduce the report results

Use Python 3.9-3.11. Extract the ZIP and open PowerShell in the folder. All input files are included; the commands generate the network and demand automatically.

## 1. Install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Run the no-toll baseline

```powershell
.\.venv\Scripts\python.exe run_experiment.py baseline
```

Results: `results/baseline/summary.json`, `road_flows.csv`, and `network.png`.
Expected mean trip time: **20.4764 minutes**.

## 3. Recalculate the reported toll policies

```powershell
.\.venv\Scripts\python.exe run_experiment.py policies
```

Open `results/policies/comparison.csv` and use these rows for the report's reference scenario (12,000 trips/hour; $20 CAD/hour value of time):

| CSV row | Mean trip (minutes) | Time saving | Arterial delay change |
| --- | ---: | ---: | ---: |
| baseline | 20.4764 | 0% | 0% |
| final_10cap | 19.9308 | 2.66% | +9.39% |
| final_25cap | 19.6208 | 4.18% | +21.70% |
| final_road50 | 20.2358 | 1.17% | +4.03% |

Comparison figures: `results/policies/policy_comparison.png` and `policy_comparison.pdf`. Small numerical differences between reruns are normal.

## 4. Repeat the toll search

To search for the locations and prices again, rather than evaluate the fixed reported policies:

```powershell
.\.venv\Scripts\python.exe run_experiment.py search
```

This takes longer and prints progress. Final selected policies are in the `menu` field of `results/search/reference_20/summary.json`.
