"""Figures and tables from results/ (run after simulate.py). Fig 1: CARA architecture. Fig 2: success-carbon frontier."""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
r = sys.argv[1] if len(sys.argv) > 1 else "results"
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Fig 1: architecture
fig, ax = plt.subplots(figsize=(4.6, 2.5)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
def box(x, y, w, h, t, fc, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))
box(1, 38, 19, 13, "Agentic workflow\n(L steps, arrival $a_w$,\nslack $\\Delta$)", "#EEF2F7")
box(1, 5, 19, 13, "Grid forecast\n$\\hat{c}(t)$", "#EEF5EC")
box(29, 21, 21, 15, "Temporal shifter\nEq. (5): cleanest\nforecast slot $s_w$", "#EEF5EC")
box(58, 21, 20, 15, "Carbon-priced\nrouter, Eq. (4)\n$\\lambda_t=\\lambda_0\\hat{c}(t)/\\bar{c}$", "#FDF1E6")
box(58, 40, 20, 12, "Correctness model\n$\\hat{p}_m(x)$, energy $\\hat{e}_m(x)$", "#FDF1E6")
box(83, 9, 16, 39, "Model pool\n\nMistral-7B\nWizardLM-13B\nMixtral-8x7B\nCodeLlama-34B\nYi-34B\nLlama-2-70B", "#F4F4F4", fs=6.2)
arrow(20.5, 44, 29, 31); arrow(20.5, 11, 29, 26); arrow(50.5, 28.5, 57.5, 28.5); arrow(68, 39.5, 68, 36.5)
arrow(78.5, 28.5, 82.5, 28.5); arrow(20.5, 9, 57, 23)
ax.text(52, 6, "carbon booked at the realised\nintensity $c(s_w)$ of the run slot", fontsize=6.3, color="#555555")
fig.tight_layout(pad=0.2); fig.savefig(f"{r}/fig1_architecture.png", dpi=600); fig.savefig(f"{r}/fig1_architecture.pdf")

# ---------------- Fig 2: frontier
S = pd.read_csv(f"{r}/summary.csv")
F = pd.read_csv(f"{r}/frontier_per_seed.csv").groupby(["mode", "lam"]).mean(numeric_only=True).reset_index()
fig, ax = plt.subplots(figsize=(4.6, 3.0))
sty = {"energy": ("#4C72B0", "o", "Energy-aware router"), "carbon": ("#DD8452", "s", "Carbon-aware router"),
       "carbon+defer": ("#55A868", "^", "CARA (carbon-aware + deferral)")}
for m, (c, mk, lab) in sty.items():
    d = F[F["mode"] == m].sort_values("carbon_g")
    ax.plot(d.carbon_g * 1000, d.wf_success * 100, marker=mk, ms=3, lw=1.1, color=c, label=lab)
pts = [("Small-only (Mistral-7B)", "x", "Small-only", (6, 3)), ("Large-only (Llama-2-70B)", "P", "Largest model", (-30, 6)),
       ("Best-single", "D", "Best single\n(Yi-34B)", (-8, 8)), ("Verifier cascade", "v", "Verifier\ncascade", (-14, 8)),
       ("Oracle (cheapest correct; bound)", "*", "Oracle bound", (5, -3))]
for name, mk, lab, off in pts:
    row = S[S.policy == name].iloc[0]
    ax.scatter(row.carbon_g * 1000, row.wf_success * 100, marker=mk, color="k", s=26, zorder=5)
    ax.annotate(lab, (row.carbon_g * 1000, row.wf_success * 100), fontsize=6.8, xytext=off, textcoords="offset points")
row = S[S.policy == "Carbon-aware router + deferral (CARA)"].iloc[0]
ax.scatter(row.carbon_g * 1000, row.wf_success * 100, marker="o", s=70, facecolor="none", edgecolor="#55A868", lw=1.4, zorder=6)
ax.annotate("CARA operating point", (row.carbon_g * 1000, row.wf_success * 100), fontsize=6.8, xytext=(6, -14), textcoords="offset points", color="#2f6f3e")
ax.set_xscale("log"); ax.set_xticks([4, 6, 10, 20, 40]); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Operational carbon per workflow (mg CO$_2$e, log scale)"); ax.set_ylabel("Workflow success (%)")
ax.set_ylim(0, 56); ax.legend(fontsize=6.8, frameon=False, loc="upper right")
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.tight_layout(); fig.savefig(f"{r}/fig2_frontier.png", dpi=600); fig.savefig(f"{r}/fig2_frontier.pdf")

# ---------------- Table
T = S.copy()
fmt = lambda m, h, k=1, d=2: f"{m*k:.{d}f} ± {h*k:.{d}f}"
T["Step accuracy (%)"] = [fmt(a, b, 100, 1) for a, b in zip(T.step_acc, T.step_acc_ci95)]
T["Workflow success (%)"] = [fmt(a, b, 100) for a, b in zip(T.wf_success, T.wf_success_ci95)]
T["Energy (Wh/workflow)"] = [fmt(a, b, 1, 3) for a, b in zip(T.energy_Wh, T.energy_Wh_ci95)]
T["Carbon (mg CO2e/workflow)"] = [fmt(a, b, 1000) for a, b in zip(T.carbon_g, T.carbon_g_ci95)]
T["Grid intensity at execution (g/kWh)"] = [f"{a:.1f}" for a in T.ci_exec]
T[["policy", "Step accuracy (%)", "Workflow success (%)", "Energy (Wh/workflow)", "Carbon (mg CO2e/workflow)",
   "Grid intensity at execution (g/kWh)"]].to_csv(f"{r}/table_main.csv", index=False)
print(open(f"{r}/table_main.csv").read())
