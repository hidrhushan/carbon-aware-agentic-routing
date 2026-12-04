"""Figures and LaTeX/CSV tables from results/ (run after simulate.py)."""
import sys, os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = sys.argv[1] if len(sys.argv) > 1 else "results"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(f"{r}/summary.csv")
F = pd.read_csv(f"{r}/frontier_per_seed.csv").groupby(["mode", "lam"]).mean(numeric_only=True).reset_index()
H = pd.read_csv(f"{r}/hourly_carbon_seed0.csv")

# Fig: accuracy-carbon frontier
fig, ax = plt.subplots(figsize=(4.8, 3.3))
sty = {"energy": ("#4C72B0", "o", "Energy-aware router"), "carbon": ("#DD8452", "s", "Carbon-aware router"),
       "carbon+defer": ("#55A868", "^", "CARA (carbon-aware + deferral)")}
for m, (c, mk, lab) in sty.items():
    d = F[F["mode"] == m].sort_values("carbon_g")
    ax.plot(d.carbon_g * 1000, d.wf_success * 100, marker=mk, ms=3.5, lw=1.2, color=c, label=lab)
for name, mk in [("Small-only (Mistral-7B)", "x"), ("Large-only (Llama-2-70B)", "+"), ("Best-single", "D"), ("Verifier cascade", "v")]:
    row = S[S.policy == name].iloc[0]
    ax.scatter(row.carbon_g * 1000, row.wf_success * 100, marker=mk, color="k", s=28, zorder=5)
    ax.annotate(name.split(" (")[0], (row.carbon_g * 1000, row.wf_success * 100), fontsize=7, xytext=(4, -9), textcoords="offset points")
ax.set_xlabel("Operational carbon per workflow (mg CO$_2$e)"); ax.set_ylabel("Workflow success (%)")
ax.legend(fontsize=7, frameon=False, loc="lower right"); fig.tight_layout()
fig.savefig(f"{r}/fig_frontier.png", dpi=600); fig.savefig(f"{r}/fig_frontier.pdf")

# Fig: hourly carbon per workflow (seed 0)
fig, ax = plt.subplots(figsize=(4.8, 2.8))
for name, c in [("Best-single", "#555555"), ("Carbon-aware router", "#DD8452"), ("Carbon-aware router + deferral (CARA)", "#55A868")]:
    d = H[H.policy == name].sort_values("hour")
    ax.plot(d.hour, d.carbon_g * 1000, color=c, lw=1.4, label=name.replace(" + deferral (CARA)", " + deferral"))
ax.set_xlabel("Hour of arrival / execution (UTC)"); ax.set_ylabel("mg CO$_2$e per workflow")
ax.set_xticks(range(0, 24, 3)); ax.legend(fontsize=7, frameon=False); fig.tight_layout()
fig.savefig(f"{r}/fig_hourly.png", dpi=600); fig.savefig(f"{r}/fig_hourly.pdf")

# Table
T = S.copy()
fmt = lambda m, h, k=1: f"{m*k:.2f} ± {h*k:.2f}"
T["Step accuracy (%)"] = [fmt(a, b, 100) for a, b in zip(T.step_acc, T.step_acc_ci95)]
T["Workflow success (%)"] = [fmt(a, b, 100) for a, b in zip(T.wf_success, T.wf_success_ci95)]
T["Energy (Wh/workflow)"] = [fmt(a, b) for a, b in zip(T.energy_Wh, T.energy_Wh_ci95)]
T["Carbon (mg CO2e/workflow)"] = [fmt(a, b, 1000) for a, b in zip(T.carbon_g, T.carbon_g_ci95)]
T["Grid intensity at execution (g/kWh)"] = [f"{a:.1f}" for a in T.ci_exec]
T[["policy", "Step accuracy (%)", "Workflow success (%)", "Energy (Wh/workflow)", "Carbon (mg CO2e/workflow)",
   "Grid intensity at execution (g/kWh)"]].to_csv(f"{r}/table_main.csv", index=False)
print(open(f"{r}/table_main.csv").read())
