#!/usr/bin/env python3
"""Second-pass figures: use-level coding, evaluation realism, the mini-meta,
the artifact ladder, and the academia-industry contrasts.

Reads wave_a_merged.json, deltas_verified.json, stats_results.json,
keyword_profiles.json; writes ../paper/figures/*.pdf (fig_methods and
fig_repro replace the first-pass versions).

Run with the viz-env interpreter.
"""
import json
import os
from collections import Counter

import numpy as np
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

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
ORD_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
ORD5 = ["#b9d3f5", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, GRAY_DEEMPH = "#e1e0d9", "#c3c2b7", "#b5b3ac"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": BASE, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42,
})


def style_ax(ax, xgrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


merged = json.load(open(f"{HERE}/wave_a_merged.json"))
deltas = json.load(open(f"{HERE}/deltas_verified.json"))
S = json.load(open(f"{HERE}/stats_results.json"))
kw = json.load(open(f"{HERE}/keyword_profiles.json"))
core = [r for r in merged.values() if r.get("coded")]
ev = [r for r in core if r.get("evaluating")]
N = len(core)

# ============ Figure 2 (replaces): proposed vs baseline vs mentioned ============
FAMS = [
    ("Graph neural networks", {"gcn", "gat", "graphsage", "gnn_generic", "hetero_gnn",
                               "temporal_gnn", "hypergraph"}),
    ("GBDT (XGBoost/LGBM/CatBoost)", {"xgboost", "lightgbm", "catboost", "gbdt_generic"}),
    ("Named LLMs", {"llm_named"}),
    ("Transformers (non-LM)", {"transformer"}),
    ("Random Forest", {"random_forest"}),
    ("Logistic regression", {"logistic_regression"}),
    ("MLP / shallow NN", {"mlp_shallow_nn"}),
    ("Pretrained encoders (BERT-family)", {"bert_family"}),
    ("RNNs (LSTM/GRU)", {"lstm_gru"}),
    ("Autoencoders / VAE", {"autoencoder_vae"}),
    ("SVM", {"svm"}),
    ("Contrastive / self-supervised", {"contrastive_ssl"}),
    ("Isolation Forest", {"isolation_forest"}),
    ("GAN / diffusion", {"gan", "diffusion"}),
    ("Federated / DP", {"federated", "diff_privacy"}),
    ("Reinforcement learning", {"rl"}),
    ("TabNet / deep tabular", {"tabnet", "ft_transformer_tabular_dl"}),
    ("Bandits", {"bandit"}),
    ("TabPFN / tabular foundation", {"tabpfn"}),
]
rows = []
for name, keys in FAMS:
    prop = base = mention = ment_rate = 0
    for r in core:
        if keys & set((kw.get(r["id"]) or {}).get("models", {})):
            ment_rate += 1  # keyword mention rate: the definition the prose reports
        is_primary = r["primary_method"] in keys
        used_other = bool(keys & (set(r["component_methods"]) |
                                  set(r["baseline_methods"])))
        mentioned = bool(keys & set((kw.get(r["id"]) or {}).get("models", {})))
        if is_primary:
            prop += 1
        elif used_other:
            base += 1
        elif mentioned:
            mention += 1
    rows.append((name, 100 * prop / N, 100 * base / N, 100 * mention / N,
                 100 * ment_rate / N))
rows.sort(key=lambda t: t[1] + t[2], reverse=True)

fig, ax = plt.subplots(figsize=(6.3, 4.0))
y = np.arange(len(rows))[::-1]
prop = np.array([r[1] for r in rows])
base = np.array([r[2] for r in rows])
ment = np.array([r[3] for r in rows])
GAP = 0.35  # surface gap between stacked segments
ax.barh(y, prop, height=0.62, color=BLUE, label="the paper's proposed method")
ax.barh(y, base, left=prop + GAP, height=0.62, color=ORANGE,
        label="used as a component or baseline")
ax.barh(y, ment, left=prop + base + 2 * GAP, height=0.62, color=GRAY_DEEMPH,
        label="mentioned only (not run)")
for i, (name, p, b, m, mr) in enumerate(rows):
    tot = p + b + m
    lbl = (f"{p+b:.0f}% used, {mr:.0f}% mentioned" if tot > 0
           else "0% — zero papers")
    ax.annotate(lbl, (tot + 1.2, y[i]), va="center", fontsize=7.2, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
ax.set_xlim(0, 104)
ax.set_xlabel(f"% of {N} coded core papers", fontsize=8)
ax.legend(loc="lower right", frameon=False, fontsize=7.4, handlelength=1.2)
style_ax(ax)
fig.savefig(os.path.join(OUT, "fig_methods.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Figure: evaluation realism ============
# Marginals only; the joint distribution is the TikZ Venn in the paper, which
# reads its counts from the same stats_results.json via numbers.tex.
fig, ax1 = plt.subplots(1, 1, figsize=(3.7, 1.95))
props = [("Future shift\n(out-of-time split)", S["descriptive"]["temporal_split"]),
         ("Extreme imbalance\n(realistic test prevalence)",
          S["descriptive"]["realistic_prevalence"]),
         ("Asymmetric cost\n(budget / cost metric)", S["descriptive"]["cost_aware_metric"])]
vals = [100 * p[1]["p"] for p in props]
los = [100 * p[1]["lo"] for p in props]
his = [100 * p[1]["hi"] for p in props]
yy = np.arange(len(props))[::-1]
ax1.barh(yy, vals, height=0.55, color=BLUE)
ax1.errorbar(vals, yy, xerr=[np.array(vals) - los, np.array(his) - vals], fmt="none",
             ecolor=INK2, elinewidth=0.9, capsize=2.2)
for v, h, i in zip(vals, his, yy):
    ax1.annotate(f"{v:.0f}%", (h + 1.5, i), va="center", fontsize=7.4, color=INK2)
ax1.set_yticks(yy)
ax1.set_yticklabels([p[0] for p in props], fontsize=7.6)
ax1.set_xlim(0, 52)
ax1.set_title("Properties of real fraud addressed", fontsize=8.5, color=INK, loc="left")
ax1.set_xlabel(f"% of {len(ev)} papers with own evaluation", fontsize=7.8)
style_ax(ax1)
fig.savefig(os.path.join(OUT, "fig_realism.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Figure: the corpus-wide effect synthesis ============
# One row per metric, never pooled: a point of F1 and a point of ROC-AUC are
# not the same quantity, which is why the cross-metric median is only a
# descriptive summary. Split arms are shown as win rates, not as magnitudes.
V2 = S["deltas_v2"]["corpus"]
pts = V2["paper_points"]
MET_ROWS = [("pr_auc", "PR-AUC", BLUE), ("f1", "F1", ORANGE),
            ("roc_auc", "ROC-AUC", AQUA)]
rowsm = [(k, lab, col) for k, lab, col in MET_ROWS
         if sum(p["metric"] == k for p in pts) >= 3]
fig, (ax, ax2) = plt.subplots(
    1, 2, figsize=(6.5, 2.5), gridspec_kw={"width_ratios": [2.55, 1]})
jit = np.random.default_rng(7)
for j, (kmet, label, col) in enumerate(rowsm):
    v = np.array([p["median_delta_pp"] for p in pts if p["metric"] == kmet])
    yj = len(rowsm) - 1 - j + jit.uniform(-0.14, 0.14, size=len(v))
    ax.scatter(np.clip(v, -22, 52), yj, s=26, color=col, alpha=0.85, linewidths=0.8,
               edgecolors="white", zorder=3)
    b = V2["by_metric"][kmet]
    y0 = len(rowsm) - 1 - j
    if b["lo"] is not None:
        ax.plot([b["lo"], b["hi"]], [y0 - 0.30, y0 - 0.30], color=col, linewidth=1.6,
                solid_capstyle="butt", zorder=4, alpha=0.55)
    ax.plot([b["median"], b["median"]], [y0 - 0.30, y0 + 0.30], color=col,
            linewidth=2.0, zorder=5)
    ax.annotate(f"median {b['median']:+.1f} pp   (n={b['n']})",
                (b["median"], y0 + 0.34), ha="center", fontsize=7.2, color=col)
ax.axvline(0, color=INK2, linewidth=0.8, zorder=2)
ax.annotate("proposed loses", (-1.0, -0.66), ha="right", fontsize=7, color=MUTED)
ax.annotate("proposed wins", (1.0, -0.66), ha="left", fontsize=7, color=MUTED)
ax.set_yticks(range(len(rowsm)))
ax.set_yticklabels([r[1] for r in rowsm][::-1], fontsize=8)
ax.set_ylim(-0.9, len(rowsm) - 0.3)
ax.set_xlim(-24, 54)
ax.set_xlabel("gain over the strongest author-run conventional\nbaseline "
              "(percentage points of that metric)", fontsize=7.6)
ax.grid(axis="x", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)

sp = V2["by_split"]
bars = [("out-of-time", sp.get("win_rate_temporal"), BLUE),
        ("random / transductive", sp.get("win_rate_random"), ORANGE)]
bars = [b for b in bars if b[1]]
yy = np.arange(len(bars))[::-1]
ax2.barh(yy, [100 * b[1]["p"] for b in bars], height=0.5, color=[b[2] for b in bars])
for b, yi in zip(bars, yy):
    ax2.errorbar([100 * b[1]["p"]], [yi],
                 xerr=[[100 * (b[1]["p"] - b[1]["lo"])], [100 * (b[1]["hi"] - b[1]["p"])]],
                 fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2.2)
    ax2.annotate(f"{b[0]}: {100*b[1]['p']:.0f}\u2009% win (n={b[1]['n']})",
                 (0, yi + 0.36), fontsize=7.2, color=INK2)
ax2.axvline(50, color=GRAY_DEEMPH, linewidth=0.8, linestyle=(0, (3, 3)))
ax2.set_yticks(yy)
ax2.set_yticklabels([""] * len(bars))
ax2.set_xlim(0, 100)
ax2.set_ylim(-0.9, len(bars) - 0.3)
ax2.set_xlabel("papers where the proposed\nmodel wins", fontsize=7.6)
style_ax(ax2)
fig.subplots_adjust(wspace=0.45)
fig.savefig(os.path.join(OUT, "fig_delta.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Figure 4 (replaces): data availability + artifact ladder ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5),
                               gridspec_kw={"wspace": 1.05, "width_ratios": [1, 1.1]})
da = [("Any public data component", 100 * S["descriptive"]["public_data"]["p"]),
      ("Own artifact advertised", 100 * S["descriptive"]["public_code"]["p"]),
      ("Deployment / pilot evidence", 100 * S["descriptive"]["deployment"]["p"])][::-1]
ax1.barh(range(len(da)), [d[1] for d in da], height=0.55, color=BLUE)
for i, (_, v) in enumerate(da):
    ax1.annotate(f"{v:.0f}%", (v, i), xytext=(4, 0), textcoords="offset points",
                 va="center", fontsize=7.4, color=INK2)
ax1.set_yticks(range(len(da)))
ax1.set_yticklabels([d[0] for d in da], fontsize=7.8)
ax1.set_xlim(0, 88)
ax1.set_xlabel(f"% of {N} core papers", fontsize=7.8)
ax1.set_title("(a) What papers make available", fontsize=8.5, color=INK, loc="left")
style_ax(ax1)

L = S["artifact_ladder"]
rungs = [("claimed, no link", L.get("claim_without_link", 0), "#d8d7d0"),
         ("dead link / expired mirror", L.get("dead", 0), ORD5[0]),
         ("resolves, contents\nnot inspectable", L.get("resolves_uninspectable", 0),
          "#c9c8c1"),
         ("placeholder or data only", L.get("placeholder", 0) + L.get("data_only", 0),
          ORD5[1]),
         ("code only (no setup)", L.get("code_only", 0), ORD5[2]),
         ("runnable-looking", L.get("runnable_looking", 0), ORD5[3]),
         ("fully specified", L.get("fully_specified", 0), ORD5[4])]
yy = np.arange(len(rungs))[::-1]
tot_claim = sum(r[1] for r in rungs)
ax2.barh(yy, [r[1] for r in rungs], height=0.58, color=[r[2] for r in rungs])
for i, (_, v, _c) in enumerate(rungs):
    ax2.annotate(f"{v}   {100*v/tot_claim:.0f}%", (v, yy[i]), xytext=(4, 0),
                 textcoords="offset points", va="center", fontsize=7.4, color=INK2)
ax2.set_yticks(yy)
ax2.set_yticklabels([r[0] for r in rungs], fontsize=7.4)
ax2.set_xlim(0, max(r[1] for r in rungs) * 1.45)
ax2.set_xlabel(f"{tot_claim} papers advertising an artifact", fontsize=7.8)
ax2.set_title("(b) Reproducibility-readiness ladder", fontsize=8.5, color=INK, loc="left")
style_ax(ax2)
fig.savefig(os.path.join(OUT, "fig_repro.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Figure: academia-industry contrasts (H2) ============
H2 = S["H2"]
items = [("Deployment / pilot evidence", H2["deployment"]),
         ("Out-of-time evaluation", H2["temporal"]),
         ("Live, non-empty artifact", H2["artifact_live"]),
         ("Public data used", H2["public_data"])]
fig, ax = plt.subplots(figsize=(6.3, 2.2))
yy = np.arange(len(items))[::-1]
for i, (label, h) in enumerate(items):
    a = 100 * h["prop_exposed"]["p"]
    b = 100 * h["prop_unexposed"]["p"]
    ax.plot([b, a], [yy[i], yy[i]], color=GRID, linewidth=2.2, zorder=1,
            solid_capstyle="round")
    ax.scatter([b], [yy[i]], s=34, color=GRAY_DEEMPH, zorder=3, edgecolors="white",
               linewidths=0.8)
    ax.scatter([a], [yy[i]], s=34, color=ORANGE, zorder=3, edgecolors="white",
               linewidths=0.8)
    ax.annotate(f"{a:.0f}%", (a, yy[i]), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7.2, color=ORANGE)
    ax.annotate(f"{b:.0f}%", (b, yy[i]), xytext=(0, -12), textcoords="offset points",
                ha="center", fontsize=7.2, color=INK2)
ax.set_yticks(yy)
ax.set_yticklabels([i[0] for i in items], fontsize=7.8)
ax.set_xlim(-3, 100)
ax.set_ylim(-0.6, len(items) - 0.4)
ax.set_xlabel("% of papers", fontsize=7.8)
n_ind = H2["n_industry_involved"]
ax.scatter([], [], s=34, color=ORANGE, label=f"industry-involved authors (n={n_ind})")
ax.scatter([], [], s=34, color=GRAY_DEEMPH,
           label=f"not industry-involved (n={N - n_ind})")
ax.legend(loc="upper right", frameon=False, fontsize=7.4, handlelength=1.0,
          borderaxespad=0.2)
style_ax(ax)
fig.savefig(os.path.join(OUT, "fig_industry.pdf"), bbox_inches="tight")
plt.close(fig)


# ============ Figure: where each method is proposed, by fraud domain ============
# Sequential single hue = share of the domain's papers proposing that family;
# the deployment overlay rides on a ring, not a second colour scale.
DM = S["domain_method"]
rows = DM["rows"]
cols = DM["columns"]
M = np.array([[r["cells"][c["key"]]["share_of_domain"] or 0 for c in cols]
              for r in rows])
Ncell = np.array([[r["cells"][c["key"]]["n"] for c in cols] for r in rows])
Dcell = np.array([[r["cells"][c["key"]]["n_deployed"] for c in cols] for r in rows])

fig, ax = plt.subplots(figsize=(6.6, 3.1))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq", ["#f4f8fe", "#b9d3f5", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"])
ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.35, M.max()), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if Ncell[i, j] == 0:
            continue
        dark = M[i, j] > 0.20
        ax.text(j, i - 0.10, f"{Ncell[i, j]}", ha="center", va="center",
                fontsize=8.4, color="white" if dark else INK,
                fontweight="bold" if dark else "normal")
        if Dcell[i, j]:
            ax.text(j, i + 0.26, f"{Dcell[i, j]} deployed", ha="center", va="center",
                    fontsize=5.6, color="white" if dark else INK2)
for i in range(M.shape[0] + 1):
    ax.axhline(i - 0.5, color="white", linewidth=1.4)
for j in range(M.shape[1] + 1):
    ax.axvline(j - 0.5, color="white", linewidth=1.4)
SHORT_COL = {"classical": "GBDT /\nclassical", "gnn": "Graph\nneural nets",
             "sequence": "Sequence /\nbehavioral", "llm": "LLM-\ncentred",
             "rules": "Rules", "rl_bandit": "RL /\nbandits"}
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([SHORT_COL.get(c["key"], c["label"]) for c in cols],
                   fontsize=7.2, color=INK2)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{r['label']}  ({r['n_papers']})" for r in rows], fontsize=7.4)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Papers proposing each family, by fraud domain "
             "(cell shade = share of that domain)",
             fontsize=8.2, color=INK, loc="left", pad=8)
fig.savefig(os.path.join(OUT, "fig_domain_method.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Figure: research attention against operational evidence ============
AV = [a for a in S["attention_vs_deployment"] if a["n_proposed"] >= 5]
LBL = {"llm": "LLM-centred", "gnn": "Graph neural nets", "other": "Other",
       "tabular_classical": "Classical tabular", "quantum": "Quantum",
       "gbdt": "GBDT", "rules": "Rules", "rl_bandit": "RL / bandits",
       "federated_privacy": "Federated", "sequence": "Sequence /\nbehavioral",
       "generative": "Generative", "anomaly": "Anomaly detection",
       "ssl": "Self-supervised", "deep_other": "Other deep", "tabular_dl": "Deep tabular"}
fig, ax = plt.subplots(figsize=(5.9, 3.3))
# families that coincide exactly share one marker and one label
pts = {}
for a in AV:
    k = (round(100 * a["share_of_corpus"]["p"], 2),
         round(100 * a["deployment_rate"]["p"], 2))
    pts.setdefault(k, []).append(a)
xmax = max(k[0] for k in pts)
zero = [a for k, v in pts.items() if k[1] == 0 for a in v]
live = {k: v for k, v in pts.items() if k[1] > 0}
for (xi, yi), fams in live.items():
    n = sum(f["n_proposed"] for f in fams)
    ax.scatter([xi], [yi], s=26 + 7 * n, color=BLUE, alpha=0.82,
               edgecolors="white", linewidths=1.1, zorder=3)
    right = xi < 0.62 * xmax
    ax.annotate(" · ".join(LBL.get(f["family"], f["family"]) for f in fams),
                (xi, yi), xytext=(11 if right else -11, 0),
                textcoords="offset points", ha="left" if right else "right",
                va="center", fontsize=7.2, color=INK2)
if zero:
    zx = [100 * a["share_of_corpus"]["p"] for a in zero]
    ax.scatter(zx, [0] * len(zx), s=[26 + 7 * a["n_proposed"] for a in zero],
               color=GRAY_DEEMPH, alpha=0.9, edgecolors="white", linewidths=1.1,
               zorder=3)
    ax.annotate("no deployment evidence at all: "
                + ", ".join(LBL.get(a["family"], a["family"]) for a in zero),
                (max(zx), 0), xytext=(12, -1), textcoords="offset points",
                ha="left", va="center", fontsize=6.9, color=MUTED)
dep = 100 * S["descriptive"]["deployment"]["p"]
ax.axhline(dep, color=GRAY_DEEMPH, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
ax.annotate(f"corpus deployment rate {dep:.0f}%", (0.3, dep), xytext=(0, -11),
            textcoords="offset points", ha="left", fontsize=6.8, color=MUTED)
ax.set_xlabel("research attention: % of core papers proposing the family", fontsize=7.8)
ax.set_ylabel("% of those papers with\nproduction or pilot evidence", fontsize=7.8)
ax.set_xlim(0, xmax * 1.32)
ax.set_ylim(-4, max(k[1] for k in pts) * 1.18)
style_ax(ax)
ax.grid(axis="y", color=GRID, linewidth=0.5)
fig.savefig(os.path.join(OUT, "fig_attention_deploy.pdf"), bbox_inches="tight")
plt.close(fig)

print("second-pass figures written to", os.path.normpath(OUT))
