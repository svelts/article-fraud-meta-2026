#!/usr/bin/env python3
"""Generate all paper figures from the analysis data.

Reads:  classified_all.json, keyword_profiles.json, code_release_core.json,
        own_repo_liveness.json, repo_substance.json  (same directory)
Writes: ../paper/figures/*.pdf
"""
import json
import os

# Deterministic PDF output: matplotlib stamps this instead of the wall clock,
# so regenerating the figures from the released data reproduces them byte for byte.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1787097600")  # 2026-08-19, the freeze date
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
OUT = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# ---- palette (validated: dataviz reference palette, light mode, white surface) ----
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
ORD_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]  # ordinal, light->dark
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE = "#e1e0d9", "#c3c2b7"
GRAY_DEEMPH = "#b5b3ac"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK2,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": INK2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
})

def style_ax(ax, xgrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)

# ---- data ----
allc = json.load(open(os.path.join(HERE, "classified_all.json")))
prof = json.load(open(os.path.join(HERE, "keyword_profiles.json")))
core = [c for c in allc if c["relevance"] == "core"]
coreft = [c for c in core if c["id"] in prof]
N, NFT = len(core), len(coreft)

# ================= Figure 1: the crossover (trend) =================
months = ["2025-%02d" % m for m in range(8, 13)] + ["2026-%02d" % m for m in range(1, 8)]  # Aug 2026 excluded (partial)
def mcount(fam, m):
    return sum(1 for c in core if c["month"] == m and fam in c["method_family"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"wspace": 0.35})
gnn = [mcount("gnn_graph", m) for m in months]
llm = [mcount("llm_agents", m) for m in months]
x = range(len(months))
ax1.plot(x, gnn, color=BLUE, linewidth=1.6, marker="o", markersize=3.5)
ax1.plot(x, llm, color=ORANGE, linewidth=1.6, marker="o", markersize=3.5)
ax1.annotate("graph / GNN", (x[-1], gnn[-1]), xytext=(6, -1), textcoords="offset points",
             color=BLUE, fontsize=8, va="center")
ax1.annotate("LLM / agents", (x[-1], llm[-1]), xytext=(6, 1), textcoords="offset points",
             color=ORANGE, fontsize=8, va="center")
ax1.set_xticks(list(x))
ax1.set_xticklabels(["A", "S", "O", "N", "D", "J", "F", "M", "A", "M", "J", "J"])
ax1.text(0.02, -0.18, "2025", transform=ax1.transAxes, fontsize=7, color="#898781")
ax1.text(0.55, -0.18, "2026", transform=ax1.transAxes, fontsize=7, color="#898781")
ax1.set_ylabel("core papers / month", fontsize=8)
ax1.set_xlim(-0.3, 13.6)
ax1.set_ylim(0, 12.5)
style_ax(ax1, xgrid=False)
ax1.grid(axis="y", color=GRID, linewidth=0.5)
ax1.set_axisbelow(True)
ax1.set_title("(a) Monthly output, two leading families", fontsize=8.5, color=INK, loc="left")

slopes = [  # family, H1 %, H2 %, color, emphasized, dy_left_pt, dy_right_pt  (H1=Aug25-Jan26, H2=Feb-Aug26)
    ("graph / GNN", 32, 37, BLUE, True, 0, 0),
    ("LLM / agents", 29, 28, ORANGE, True, 0, 4),
    ("classical tabular", 15, 27, GRAY_DEEMPH, False, 2, -4),
    ("unsup. anomaly", 13, 12, GRAY_DEEMPH, False, -2, 5),
    ("theory / statistics", 3, 10, GRAY_DEEMPH, False, 0, -5),
    ("synthetic data gen.", 9, 10, GRAY_DEEMPH, False, 0, 1),
]
for name, a, b, col, emph, dyl, dyr in slopes:
    lw = 1.8 if emph else 1.1
    ax2.plot([0, 1], [a, b], color=col, linewidth=lw, marker="o", markersize=3.2,
             zorder=3 if emph else 2)
    ax2.annotate(f"{name}  {a}%", (0, a), xytext=(-6, dyl), textcoords="offset points",
                 ha="right", va="center", fontsize=7.6, color=col if emph else INK2)
    ax2.annotate(f"{b}%", (1, b), xytext=(6, dyr), textcoords="offset points",
                 ha="left", va="center", fontsize=7.6, color=col if emph else INK2)
ax2.set_xlim(-1.05, 1.35)
ax2.set_ylim(0, 43)
ax2.set_xticks([0, 1])
ax2.set_xticklabels(["Aug 25–Jan 26", "Feb–Aug 26"])
ax2.set_yticks([])
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.tick_params(length=0)
ax2.set_title("(b) Share of core papers, H1 → H2", fontsize=8.5, color=INK, loc="left")
fig.savefig(os.path.join(OUT, "fig_trend.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Figure 2: methods actually used =================
def rate(key):
    return round(100 * sum(1 for c in coreft if key in prof[c["id"]]["models"]) / NFT)

gbdt_union = round(100 * sum(1 for c in coreft if any(
    k in prof[c["id"]]["models"] for k in ("xgboost", "lightgbm", "catboost", "gbdt_generic"))) / NFT)
methods = [
    ("Graph neural networks (any)", rate("gnn_generic")),
    ("Transformers (any)", rate("transformer")),
    ("GBDT (XGBoost/LightGBM/CatBoost)", gbdt_union),
    ("MLP / shallow NN", rate("mlp_shallow_nn")),
    ("Random Forest", rate("random_forest")),
    ("Temporal / dynamic GNNs", rate("temporal_gnn")),
    ("Named LLMs (GPT/Llama/Qwen/...)", rate("llm_named")),
    ("RNNs (LSTM/GRU)", rate("lstm_gru")),
    ("Contrastive / self-supervised", rate("contrastive_ssl")),
    ("Logistic regression", rate("logistic_regression")),
    ("Reinforcement learning", rate("rl")),
    ("Heterogeneous GNNs", rate("hetero_gnn")),
    ("Federated learning", rate("federated")),
    ("Autoencoders / VAE", rate("autoencoder_vae")),
    ("Quantum(-inspired)", rate("quantum")),
    ("Isolation Forest", rate("isolation_forest")),
    ("TabNet / tabular DL", rate("tabnet")),
    ("Bandits", rate("bandit")),
    ("Point processes", rate("point_process")),
    ("TabPFN / tabular foundation models", 0),
]
fig, ax = plt.subplots(figsize=(6.3, 3.6))
names = [m[0] for m in methods][::-1]
vals = [m[1] for m in methods][::-1]
ax.barh(range(len(vals)), vals, height=0.62, color=BLUE)
for i, v in enumerate(vals):
    lbl = f"{v}%" if v > 0 else "0%  — zero papers"
    ax.annotate(lbl, (v, i), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=7.4, color=INK2)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=7.8)
ax.set_xlim(0, 68)
ax.set_xlabel("% of core papers whose full text uses/mentions the method", fontsize=8)
style_ax(ax)
fig.savefig(os.path.join(OUT, "fig_methods.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Figure 3: evaluation practice =================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw={"wspace": 0.55, "width_ratios": [1.15, 1]})
def mrate(key, grp):
    return round(100 * sum(1 for c in coreft if key in prof[c["id"]][grp]) / NFT)
mets = [
    ("F1", mrate("f1", "metrics")),
    ("ROC-AUC", mrate("roc_auc", "metrics")),
    ("PR-AUC / AP", mrate("pr_auc", "metrics")),
    ("Alert/review budget", mrate("alert_budget_workload", "metrics")),
    ("Precision@k / top-k", mrate("precision_at_k", "metrics")),
    ("KS statistic", mrate("ks_stat", "metrics")),
    ("Recall @ fixed FPR", mrate("recall_at_fpr", "metrics")),
][::-1]
ax1.barh(range(len(mets)), [m[1] for m in mets], height=0.62, color=BLUE)
for i, (_, v) in enumerate(mets):
    ax1.annotate(f"{v}%", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                 fontsize=7.4, color=INK2)
ax1.set_yticks(range(len(mets)))
ax1.set_yticklabels([m[0] for m in mets], fontsize=7.8)
ax1.set_xlim(0, 78)
ax1.set_title("(a) Metric mentions", fontsize=8.5, color=INK, loc="left")
style_ax(ax1)

t = sum(1 for c in coreft if "temporal_split" in prof[c["id"]]["protocol"])
r = sum(1 for c in coreft if "random_split_cv" in prof[c["id"]]["protocol"])
both = sum(1 for c in coreft if "temporal_split" in prof[c["id"]]["protocol"]
           and "random_split_cv" in prof[c["id"]]["protocol"])
splits = [
    ("No split language\ndetected", NFT - t - r + both),
    ("Both mentioned", both),
    ("Random / CV only", r - both),
    ("Temporal only", t - both),
]
ax2.barh(range(len(splits)), [s[1] for s in splits], height=0.62, color=BLUE)
for i, (_, v) in enumerate(splits):
    ax2.annotate(f"{v}", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                 fontsize=7.4, color=INK2)
ax2.set_yticks(range(len(splits)))
ax2.set_yticklabels([s[0] for s in splits], fontsize=7.8)
ax2.set_xlim(0, 66)
ax2.set_xlabel(f"papers (n={NFT})", fontsize=8)
ax2.set_title("(b) Split protocol", fontsize=8.5, color=INK, loc="left")
style_ax(ax2)
fig.savefig(os.path.join(OUT, "fig_evaluation.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Figure 4: reproducibility =================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 1.05]})
data_avail = [
    ("Any public data component", 62),
    ("Proprietary only", 16),
    ("Synthetic only", 8),
][::-1]
ax1.barh(range(len(data_avail)), [d[1] for d in data_avail], height=0.55, color=BLUE)
for i, (_, v) in enumerate(data_avail):
    ax1.annotate(f"{v}%", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                 fontsize=7.4, color=INK2)
ax1.set_yticks(range(len(data_avail)))
ax1.set_yticklabels([d[0] for d in data_avail], fontsize=7.8)
ax1.set_xlim(0, 82)
ax1.set_title("(a) Data availability", fontsize=8.5, color=INK, loc="left")
style_ax(ax1)

# code funnel (ordinal stages; manual adjustments documented in paper Sec. 3)
funnel = [
    ("All core papers (full text)", 202),
    ("Advertise own artifact", 44),
    ("Link resolves and is accessible", 32),
    ("Repo is non-empty", 29),
]
for i, (name, v) in enumerate(funnel):
    y = len(funnel) - 1 - i
    ax2.barh(y, v, height=0.55, color=ORD_RAMP[i])
    pct = f"  {round(v/202*100)}%" if i else ""
    ax2.annotate(f"{v}{pct}", (v, y), xytext=(4, 0), textcoords="offset points",
                 va="center", fontsize=7.4, color=INK2)
ax2.set_yticks(range(len(funnel)))
ax2.set_yticklabels([f[0] for f in funnel][::-1], fontsize=7.8)
ax2.set_xlim(0, 232)
ax2.set_title("(b) Code-artifact funnel", fontsize=8.5, color=INK, loc="left")
style_ax(ax2)
fig.savefig(os.path.join(OUT, "fig_repro.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Figure 5: dataset reuse & age =================
ds = [
    ("Elliptic (2019)", 35),
    ("PaySim (2016, synth.)", 19),
    ("Etherscan / XBlock chains", 18),
    ("ULB Credit Card (2013)", 17),
    ("AMLSim / IBM AML (synth.)", 14),
    ("IEEE-CIS (2019)", 13),
    ("YelpChi (2015)", 10),
    ("Amazon reviews (2015)", 9),
    ("DGraph (2022)", 7),
    ("BankSim (2014, synth.)", 5),
][::-1]
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.barh(range(len(ds)), [d[1] for d in ds], height=0.62, color=BLUE)
for i, (_, v) in enumerate(ds):
    ax.annotate(f"{v}", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=7.4, color=INK2)
ax.set_yticks(range(len(ds)))
ax.set_yticklabels([d[0] for d in ds], fontsize=7.8)
ax.set_xlim(0, 40)
ax.set_xlabel(f"core papers using the dataset (full-text mentions, n={NFT})", fontsize=8)
style_ax(ax)
fig.savefig(os.path.join(OUT, "fig_datasets.pdf"), bbox_inches="tight")
plt.close(fig)

print("figures written to", os.path.normpath(OUT))
