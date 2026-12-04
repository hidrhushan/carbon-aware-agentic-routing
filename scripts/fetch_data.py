"""Fetch the two public inputs used by the simulation and store compact copies.

1. RouterBench 0-shot (withmartian/routerbench, Hugging Face): per-prompt
   correctness and API cost for 11 LLMs.
2. UK national grid carbon intensity, half-hourly, calendar year 2024
   (National Grid ESO Carbon Intensity API, CC BY 4.0).
"""
import datetime as dt, json, os, sys, time
import pandas as pd, requests
from huggingface_hub import hf_hub_download

os.makedirs("data", exist_ok=True)
meta = {"fetched_utc": dt.datetime.utcnow().isoformat(timespec="seconds")}

# ---------- RouterBench ----------
p = hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset")
df = pd.read_pickle(p)
meta["routerbench_shape"] = list(df.shape)
meta["routerbench_columns"] = [str(c) for c in df.columns]
try:
    card = hf_hub_download("withmartian/routerbench", "README.md", repo_type="dataset")
    meta["routerbench_card_head"] = open(card, encoding="utf-8").read()[:1500]
except Exception as e:
    meta["routerbench_card_head"] = f"unavailable: {e}"
cols = [c for c in df.columns if "|" not in str(c) and c not in ("prompt",)]
cost_cols = [c for c in df.columns if str(c).endswith("|total_cost")]
out = df[cols + cost_cols].copy()
out["prompt_chars"] = df["prompt"].astype(str).str.len()
for c in df.columns:
    if str(c).endswith("|model_response"):
        out[str(c).replace("|model_response", "|resp_chars")] = df[c].astype(str).str.len()
out["prompt"] = df["prompt"].astype(str).str.slice(0, 1500)
out.to_csv("data/routerbench_0shot_compact.csv.gz", index=False, compression="gzip")
print("routerbench", df.shape, cols[:30])

# ---------- Carbon intensity ----------
rows, start, end = [], dt.datetime(2024, 1, 1), dt.datetime(2025, 1, 1)
cur = start
while cur < end:
    nxt = min(cur + dt.timedelta(days=13), end)
    url = f"https://api.carbonintensity.org.uk/intensity/{cur:%Y-%m-%dT%H:%MZ}/{nxt:%Y-%m-%dT%H:%MZ}"
    for attempt in range(5):
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=60)
        if r.ok: break
        time.sleep(5)
    r.raise_for_status()
    for d in r.json()["data"]:
        rows.append({"from": d["from"], "to": d["to"],
                     "forecast": d["intensity"]["forecast"], "actual": d["intensity"]["actual"]})
    cur = nxt
ci = pd.DataFrame(rows).drop_duplicates("from").sort_values("from")
ci.to_csv("data/uk_carbon_intensity_2024.csv", index=False)
meta["carbon_rows"] = len(ci); meta["carbon_missing_actual"] = int(ci["actual"].isna().sum())
json.dump(meta, open("data/fetch_metadata.json", "w"), indent=1)
print(json.dumps({k: v for k, v in meta.items() if k != "routerbench_card_head"}, indent=1)[:3000])
