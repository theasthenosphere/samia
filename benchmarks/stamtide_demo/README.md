# STAM/TIDE demo evaluations

These scripts run isolated-store evaluation cases against a temporary directory
and write JSON results next to each script.

| Script | Purpose | Result file |
|---|---|---|
| `stamtide_multi_demo.py` | Six synthetic scenarios comparing retrieval arms at `top_k = 2` | `stamtide_multi_demo_results.json` |
| `stamtide_supersession_demo.py` | Recent-only, flat-vector, and STAM/TIDE paths on a temporary store | `stamtide_supersession_demo_results.json` |
| `stamtide_uncleaned_handoff_demo.py` | Newer plan arrives without `valid_to` on the older plan | `stamtide_uncleaned_handoff_demo_results.json` |

All scenario data is defined in the scripts. The scripts use temporary
directories and do not read a live memory store.

## Run

From the repository root, with the `samia` package dependencies available:

```sh
python3 benchmarks/stamtide_demo/stamtide_multi_demo.py
python3 benchmarks/stamtide_demo/stamtide_supersession_demo.py
python3 benchmarks/stamtide_demo/stamtide_uncleaned_handoff_demo.py
```

Model download behavior is controlled by `ASTHENOS_MODEL_AUTOFETCH` as
described in the repository README.
