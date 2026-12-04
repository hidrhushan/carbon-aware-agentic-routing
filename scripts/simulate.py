"""Carbon-aware routing and temporal deferral of agentic LLM workloads.

Trace-driven simulation. Inputs (fetched by scripts/fetch_data.py):
  data/routerbench_0shot_compact.csv.gz  - per-prompt correctness of each LLM (RouterBench)
  data/uk_carbon_intensity_2024.csv      - half-hourly GB grid carbon intensity, 2024

Only the open-weight models in RouterBench are used, because their parameter
counts are public and an energy model can be stated for them.

Usage: python scripts/simulate.py [--seeds 10] [--out results]
"""
import argparse, json, os, platform, sys, time
import numpy as np, pandas as pd
from scipy import stats, sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------- energy model
# Active parameters (billions), from the model cards / papers.
MODELS = {  # key substring in RouterBench column -> (short name, active params B, total params B)
    "mistral-7b": ("Mistral-7B", 7.24, 7.24),
    "WizardLM-13B": ("WizardLM-13B", 13.0, 13.0),
    "mixtral-8x7b": ("Mixtral-8x7B", 12.9, 46.7),
    "code-llama-instruct-34b": ("CodeLlama-34B", 33.7, 33.7),
    "Yi-34B": ("Yi-34B", 34.4, 34.4),
    "llama-2-70b": ("Llama-2-70B", 69.0, 69.0),
}
J_PER_TOKEN_PER_B = 0.06   # decode energy, J per output token per billion active params (70B -> ~4.1 J/token)
PREFILL_RATIO = 0.10       # prefill energy per input token relative to a decode token
PUE = 1.2                  # data-centre power usage effectiveness (constant, does not change relative results)
CHARS_PER_TOKEN = 4.0


def load_routerbench(path):
    df = pd.read_csv(path)
    cols = {}
    for key, (name, act, tot) in MODELS.items():
        hit = [c for c in df.columns if key.lower() in c.lower() and "|" not in c]
        if len(hit) != 1:
            raise SystemExit(f"column for {key} not found uniquely: {hit}")
        rc = [c for c in df.columns if key.lower() in c.lower() and c.endswith("|resp_chars")]
        cols[name] = (hit[0], rc[0] if rc else None)
    Y = np.column_stack([pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0, 1).values for c, _ in cols.values()])
    R = np.column_stack([(df[r].values if r else np.full(len(df), 600.0)) for _, r in cols.values()]).astype(float)
    meta = df[["sample_id", "eval_name", "prompt", "prompt_chars"]].copy() if "sample_id" in df else \
        df[["eval_name", "prompt", "prompt_chars"]].assign(sample_id=np.arange(len(df)))
    return meta.reset_index(drop=True), Y, R, list(cols.keys())


def energy_matrix(meta, R, names, use_total_params=False, prefill_ratio=PREFILL_RATIO):
    act = np.array([MODELS[k][2 if use_total_params else 1] for k in MODELS])
    in_tok = meta["prompt_chars"].values[:, None] / CHARS_PER_TOKEN
    out_tok = R / CHARS_PER_TOKEN
    return J_PER_TOKEN_PER_B * act[None, :] * (out_tok + prefill_ratio * in_tok) * PUE  # joules per step


def load_carbon(path):
    ci = pd.read_csv(path)
    ci["t"] = pd.to_datetime(ci["from"], utc=True)
    ci = ci.set_index("t").sort_index()
    full = pd.date_range("2024-01-01", "2024-12-31 23:30", freq="30min", tz="UTC")
    ci = ci.reindex(full)
    ci["actual"] = ci["actual"].astype(float).interpolate(limit_direction="both")
    ci["forecast"] = ci["forecast"].astype(float).interpolate(limit_direction="both")
    return ci[["forecast", "actual"]]


# ---------------------------------------------------------------- router
class Router:
    """One logistic model per LLM: P(correct | prompt text, task family)."""

    def __init__(self, seed):
        self.vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        self.ohe = OneHotEncoder(handle_unknown="ignore")
        self.seed = seed

    def _X(self, meta, fit=False):
        txt, fam = meta["prompt"].fillna("").values, meta[["eval_name"]].values
        if fit:
            return sparse.hstack([self.vec.fit_transform(txt), self.ohe.fit_transform(fam) * 3.0]).tocsr()
        return sparse.hstack([self.vec.transform(txt), self.ohe.transform(fam) * 3.0]).tocsr()

    def fit(self, meta, Y):
        X = self._X(meta, fit=True)
        self.clf = []
        for j in range(Y.shape[1]):
            y = (Y[:, j] >= 0.5).astype(int)
            if y.min() == y.max():
                self.clf.append(float(y[0])); continue
            m = LogisticRegression(C=2.0, max_iter=2000, random_state=self.seed)
            m.fit(X, y); self.clf.append(m)
        return self

    def predict(self, meta):
        X = self._X(meta)
        return np.column_stack([np.full(X.shape[0], c) if isinstance(c, float) else c.predict_proba(X)[:, 1]
                                for c in self.clf])


def expected_energy(meta_tr, E_tr, meta_te, names):
    """Energy each model is expected to use, known before execution: per-family mean output length."""
    fam_mean = pd.DataFrame(E_tr, columns=names).groupby(meta_tr["eval_name"].values).mean()
    est = fam_mean.reindex(meta_te["eval_name"].values)
    return est.fillna(pd.DataFrame(E_tr, columns=names).mean()).values


# ---------------------------------------------------------------- policies (step level)
def route_utility(P, Ehat, lam):
    """argmax_m  P_m - lam * Ehat_m / Eref ; lam may be a vector (one value per step)."""
    lam = np.broadcast_to(np.asarray(lam, float).reshape(-1, 1), P.shape)
    return np.argmax(P - lam * Ehat / EREF, axis=1)


def cascade(Y, E, chain, rng, recall=0.8, false_alarm=0.1, verify_frac=0.15):
    """Try models in order; a noisy verifier decides whether to escalate. Returns (correct, energy)."""
    n = Y.shape[0]
    corr, energy, done = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for k, m in enumerate(chain):
        idx = ~done
        y = rng.random(n) < Y[:, m]
        energy[idx] += E[idx, m]
        if k == len(chain) - 1:
            corr[idx] = y[idx]; break
        energy[idx] += verify_frac * E[idx, chain[0]]        # self-check pass by the smallest model
        flag = np.where(y, rng.random(n) < false_alarm, rng.random(n) < recall)
        accept = idx & ~flag
        corr[accept] = y[accept]; done |= accept
    return corr, energy


EREF = 1.0


def main():
    global EREF
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workflows", type=int, default=20000)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--defer_frac", type=float, default=0.4)
    ap.add_argument("--slack_h", type=float, default=8.0)
    ap.add_argument("--family_weighting", choices=["size", "uniform"], default="size")
    ap.add_argument("--prefill_ratio", type=float, default=PREFILL_RATIO)
    ap.add_argument("--use_total_params", action="store_true", help="energy scales with total (not active) parameters")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    meta, Y, R, names = load_routerbench(os.path.join(a.data, "routerbench_0shot_compact.csv.gz"))
    E = energy_matrix(meta, R, names, use_total_params=a.use_total_params, prefill_ratio=a.prefill_ratio)
    EREF = float(np.median(E))
    ci = load_carbon(os.path.join(a.data, "uk_carbon_intensity_2024.csv"))
    ci_f, ci_a = ci["forecast"].values, ci["actual"].values
    ci_mean = float(np.mean(ci_f))
    n_slots, slack = len(ci), int(a.slack_h * 2)
    print(f"prompts={len(meta)} families={meta.eval_name.nunique()} models={names} slots={n_slots}")

    i_small, i_large = names.index("Mistral-7B"), names.index("Llama-2-70B")
    LAMS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0]
    rows, frontier, hourly = [], [], []

    for seed in range(a.seeds):
        rng = np.random.default_rng(1000 + seed)
        perm = rng.permutation(len(meta))
        n_tr, n_va = int(0.6 * len(meta)), int(0.2 * len(meta))
        tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
        router = Router(seed).fit(meta.iloc[tr], Y[tr])
        P_va, P_te = router.predict(meta.iloc[va]), router.predict(meta.iloc[te])
        Eh_va = expected_energy(meta.iloc[tr], E[tr], meta.iloc[va], names)
        Eh_te = expected_energy(meta.iloc[tr], E[tr], meta.iloc[te], names)
        acc_tr = Y[tr].mean(0)
        i_best = int(np.argmax(acc_tr))
        # cascade chain: models on the train-set accuracy/energy Pareto front, cheapest first, ending at best-single
        e_tr = E[tr].mean(0)
        chain = [j for j in np.argsort(e_tr) if not any((acc_tr[k] >= acc_tr[j]) and (e_tr[k] < e_tr[j]) for k in range(len(names)))]

        # operating point chosen on validation: largest lambda whose step accuracy stays within 1 pp of best-single
        acc_best_va = Y[va, i_best].mean()
        lam_star = 0.0
        for lam in LAMS:
            ch = route_utility(P_va, Eh_va, lam)
            if Y[va, ch].mean() >= acc_best_va - 0.01:
                lam_star = lam

        # ---- workflows: L steps drawn from one task family; arrival times over 2024 with a diurnal profile
        fam_te = meta["eval_name"].values[te]
        fam_ids = {f: np.where(fam_te == f)[0] for f in np.unique(fam_te)}
        fams = list(fam_ids)
        fam_w = np.array([len(fam_ids[f]) for f in fams], float) if a.family_weighting == "size" else np.ones(len(fams))
        fam_pick = rng.choice(len(fams), a.workflows, p=fam_w / fam_w.sum())
        steps = np.stack([rng.choice(fam_ids[fams[f]], a.steps) for f in fam_pick])        # (W, L) indices into te
        hour_w = 1 + 0.6 * np.sin((np.arange(48) / 2 - 8) / 24 * 2 * np.pi)                # peak mid-afternoon
        slot_p = np.tile(hour_w, n_slots // 48 + 1)[:n_slots]; slot_p /= slot_p.sum()
        arr = rng.choice(n_slots, a.workflows, p=slot_p)
        deferrable = rng.random(a.workflows) < a.defer_frac
        # deferral: lowest *forecast* slot inside [t, t+slack]; carbon is booked at the *actual* value
        exe = arr.copy()
        for w in np.where(deferrable)[0]:
            lo, hi = arr[w], min(arr[w] + slack, n_slots - 1)
            exe[w] = lo + int(np.argmin(ci_f[lo:hi + 1]))

        flat = steps.ravel()
        Yt, Et, Pt, Eht = Y[te][flat], E[te][flat], P_te[flat], Eh_te[flat]

        def run(choice=None, cascade_mode=False, when=arr):
            r = np.random.default_rng(7 + seed)        # common random numbers across policies
            if cascade_mode:
                c, en = cascade(Yt, Et, chain, r)
            else:
                c = (r.random(len(flat)) < Yt[np.arange(len(flat)), choice]).astype(float)
                en = Et[np.arange(len(flat)), choice]
            c, en = c.reshape(steps.shape), en.reshape(steps.shape)
            ci_w = ci_a[when]
            wf_ok = c.min(1)
            wf_e = en.sum(1)                                             # J per workflow
            wf_c = wf_e / 3.6e6 * ci_w                                   # g CO2e per workflow
            return dict(step_acc=c.mean(), wf_success=wf_ok.mean(), energy_Wh=wf_e.mean() / 3600,
                        carbon_g=wf_c.mean(), ci_exec=float(np.average(ci_w, weights=wf_e))), wf_c, when

        lam_t = lam_star * ci_f[np.repeat(arr, a.steps)] / ci_mean
        lam_t_def = lam_star * ci_f[np.repeat(exe, a.steps)] / ci_mean
        pol = {
            "Small-only (Mistral-7B)": run(np.full(len(flat), i_small)),
            "Large-only (Llama-2-70B)": run(np.full(len(flat), i_large)),
            "Best-single": run(np.full(len(flat), i_best)),
            "Verifier cascade": run(cascade_mode=True),
            "Energy-aware router": run(route_utility(Pt, Eht, lam_star)),
            "Carbon-aware router": run(route_utility(Pt, Eht, lam_t)),
            "Carbon-aware router + deferral (CARA)": run(route_utility(Pt, Eht, lam_t_def), when=exe),
            "Oracle (cheapest correct; bound)": run(np.where(Yt.max(1) >= 0.5,
                                                             np.argmin(np.where(Yt >= 0.5, Et, np.inf), 1),
                                                             np.argmax(Yt, 1))),
        }
        for k, (m, wf_c, when) in pol.items():
            rows.append(dict(seed=seed, policy=k, lam_star=lam_star, best_single=names[i_best],
                             cascade_chain=">".join(names[j] for j in chain), **m))
            if seed == 0:
                h = pd.Series(wf_c).groupby(pd.DatetimeIndex(ci.index[when]).hour).mean()
                hourly += [dict(policy=k, hour=int(i), carbon_g=float(v)) for i, v in h.items()]
        # frontier sweep
        for lam in LAMS:
            for mode in ("energy", "carbon", "carbon+defer"):
                lv = lam if mode == "energy" else lam * ci_f[np.repeat(arr if mode == "carbon" else exe, a.steps)] / ci_mean
                m, _, _ = run(route_utility(Pt, Eht, lv), when=exe if mode == "carbon+defer" else arr)
                frontier.append(dict(seed=seed, mode=mode, lam=lam, **m))
        print(f"seed {seed}: best={names[i_best]} lam*={lam_star} ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows); res.to_csv(f"{a.out}/per_seed.csv", index=False)
    pd.DataFrame(frontier).to_csv(f"{a.out}/frontier_per_seed.csv", index=False)
    pd.DataFrame(hourly).to_csv(f"{a.out}/hourly_carbon_seed0.csv", index=False)

    def ci95(x):
        x = np.asarray(x); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
        return x.mean(), h
    summ = []
    for k, g in res.groupby("policy", sort=False):
        d = {"policy": k}
        for c in ["step_acc", "wf_success", "energy_Wh", "carbon_g", "ci_exec"]:
            m, h = ci95(g[c]); d[c] = m; d[c + "_ci95"] = h
        summ.append(d)
    summ = pd.DataFrame(summ); summ.to_csv(f"{a.out}/summary.csv", index=False)

    # paired tests vs best-single and vs energy-aware router (per seed)
    base = res[res.policy == "Best-single"].set_index("seed")
    ear = res[res.policy == "Energy-aware router"].set_index("seed")
    tests = []
    for k, g in res.groupby("policy", sort=False):
        g = g.set_index("seed")
        for ref_name, ref in (("Best-single", base), ("Energy-aware router", ear)):
            for c in ["wf_success", "carbon_g"]:
                diff = g[c] - ref[c]
                p = stats.ttest_rel(g[c], ref[c]).pvalue if diff.abs().sum() > 0 else 1.0
                rel = (g[c] / ref[c] - 1).mean() * 100
                tests.append(dict(policy=k, reference=ref_name, metric=c, mean_diff=diff.mean(),
                                  mean_rel_change_pct=rel, paired_t_p=p))
    pd.DataFrame(tests).to_csv(f"{a.out}/paired_tests.csv", index=False)

    env = dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
               pandas=pd.__version__, runtime_s=round(time.time() - t0, 1), args=vars(a),
               energy_model=dict(J_PER_TOKEN_PER_B=J_PER_TOKEN_PER_B, PREFILL_RATIO=PREFILL_RATIO, PUE=PUE,
                                 CHARS_PER_TOKEN=CHARS_PER_TOKEN, models=MODELS),
               carbon=dict(mean_actual=float(np.mean(ci_a)), min=float(np.min(ci_a)), max=float(np.max(ci_a))),
               n_prompts=int(len(meta)), families=sorted(meta.eval_name.unique().tolist()),
               model_accuracy_all=dict(zip(names, Y.mean(0).round(4).tolist())),
               model_mean_energy_J=dict(zip(names, E.mean(0).round(2).tolist())))
    json.dump(env, open(f"{a.out}/run_info.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 200)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
