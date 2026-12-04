"""One-factor sensitivity runs (3 seeds each) on the assumptions that are not measured."""
import subprocess, sys, json, pandas as pd, os, itertools
runs = {"base": [], "steps2": ["--steps", "2"], "steps8": ["--steps", "8"], "defer0.2": ["--defer_frac", "0.2"],
        "defer0.8": ["--defer_frac", "0.8"], "slack4h": ["--slack_h", "4"], "slack24h": ["--slack_h", "24"],
        "uniform_families": ["--family_weighting", "uniform"], "prefill0.3": ["--prefill_ratio", "0.3"],
        "total_params": ["--use_total_params"]}
rows = []
for k, extra in runs.items():
    out = f"results/sens/{k}"
    subprocess.run([sys.executable, "scripts/simulate.py", "--seeds", "3", "--workflows", "10000", "--out", out] + extra, check=True)
    s = pd.read_csv(f"{out}/summary.csv"); s.insert(0, "setting", k); rows.append(s)
pd.concat(rows).to_csv("results/sensitivity_summary.csv", index=False)
