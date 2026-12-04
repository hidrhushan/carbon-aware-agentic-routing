"""Placeholder inputs with the same schema as the real files, ONLY for smoke-testing the code.
Never used for any reported result (the CI workflow runs on the fetched real data)."""
import numpy as np, pandas as pd, sys, os
out = sys.argv[1]; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(0)
n = 3000; fams = ["mmlu", "gsm8k", "hellaswag", "winogrande", "mbpp", "arc"]
cols = {"mistral-7b": .55, "WizardLM-13B": .58, "mixtral-8x7b": .70, "code-llama-instruct-34b": .52, "Yi-34B": .72, "llama-2-70b": .66}
fam = rng.choice(fams, n); diff = rng.random(n)
df = pd.DataFrame({"sample_id": range(n), "eval_name": fam, "prompt": [f"{f} question {i} " + "word " * rng.integers(5, 50) for i, f in enumerate(fam)]})
df["prompt_chars"] = df.prompt.str.len()
for c, a in cols.items():
    df[f"mistralai/{c}" if "mi" in c else c] = (rng.random(n) < a * (1.3 - diff)).astype(float)
    df[f"{c}|resp_chars"] = rng.integers(50, 1500, n)
df.to_csv(f"{out}/routerbench_0shot_compact.csv.gz", index=False)
t = pd.date_range("2024-01-01", "2024-12-31 23:30", freq="30min", tz="UTC")
v = 180 + 60 * np.sin(np.arange(len(t)) / 48 * 2 * np.pi) + rng.normal(0, 20, len(t))
pd.DataFrame({"from": t.strftime("%Y-%m-%dT%H:%MZ"), "to": t, "forecast": v.round(), "actual": (v + rng.normal(0, 10, len(t))).round()}).to_csv(f"{out}/uk_carbon_intensity_2024.csv", index=False)
