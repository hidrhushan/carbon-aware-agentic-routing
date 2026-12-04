# Carbon-aware routing and deferral of agentic LLM workloads

Code and results for the book chapter *"Carbon-Aware Orchestration of Agentic LLM Workflows: Model Routing and Temporal Shifting for Sustainable Digital Transformation"* (B. S. Chaudhari, Pimpri Chinchwad University).

Everything runs on GitHub Actions (`.github/workflows/reproduce.yml`). The workflow downloads the two public inputs, runs the simulation, draws the figures and commits `data/` and `results/` back to the repository, so every number in the chapter can be traced to a logged run.

## Inputs
| Data | Source | Licence |
|---|---|---|
| RouterBench 0-shot: per-prompt correctness of 11 LLMs on MMLU, GSM8K, MBPP, HellaSwag, Winogrande, ARC-Challenge, MT-Bench | Hu et al. (2024), `withmartian/routerbench` on Hugging Face, doi:10.57967/hf/1996 | see dataset card |
| GB national grid carbon intensity, half-hourly, 2024 (forecast and actual) | National Grid ESO Carbon Intensity API, api.carbonintensity.org.uk | CC BY 4.0 |

Only the six open-weight models in RouterBench are used (Mistral-7B, WizardLM-13B, Mixtral-8x7B, CodeLlama-34B, Yi-34B, Llama-2-70B), because their parameter counts are public.

## What is simulated
* An agentic workflow is a chain of L steps (default 4) drawn from one task family; it succeeds only if every step is correct. Step correctness is taken from RouterBench's recorded outcome for the chosen model.
* Energy per step = 0.06 J × active parameters (B) × (output tokens + 0.1 × input tokens) × PUE 1.2. Token counts come from the recorded prompt and response lengths (4 characters per token). This is a **modelled** quantity, not a measurement; relative comparisons do not depend on the 0.06 J and PUE constants.
* Carbon = energy × actual GB grid intensity in the half-hour the workflow executes. Workflows arrive across 2024 with a diurnal profile; 40 % are deferrable by up to 8 h. The deferral scheduler sees only the forecast.
* Workflow task families are drawn in proportion to their size in RouterBench (uniform weighting is a sensitivity case).
* Policies: small-only, largest model, best single model, verifier cascade over the training-set accuracy/energy Pareto front, energy-aware learned router, carbon-aware router (energy price scaled by forecast intensity), carbon-aware router + deferral (CARA), and an oracle bound.
* The router is TF-IDF + task family → one logistic regression per model, trained on 60 % of prompts; the operating point is chosen on a 20 % validation split; all results are on the remaining 20 %. Ten random splits; 95 % t-intervals across splits; paired t-tests.

## Run locally
```
pip install -r requirements.txt
python scripts/fetch_data.py
python scripts/simulate.py --seeds 10 --out results
python scripts/make_figures.py results
python scripts/sensitivity.py
```
`tests/make_placeholder_data.py` writes synthetic files with the same schema for smoke tests only; no reported result uses them.

## Licence
Code: MIT. Data keep their original licences.
