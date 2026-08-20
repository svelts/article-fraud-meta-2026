#!/usr/bin/env python3
"""Slide-sized variants of the key figures (bigger fonts, square-friendly aspect).

The carousel uses slide_mentions, slide_baseline, slide_domain, slide_attention,
slide_ladder. slide_cloud, slide_realism, slide_delta and slide_industry are still
generated and available, but the executive deck does not carry them.

Reads the frozen analysis outputs so slides cannot drift from the paper.
Run with the viz-env interpreter.
"""
import json
import os
from collections import Counter, deque

import numpy as np
# Deterministic PDF output: matplotlib stamps this instead of the wall clock,
# so regenerating the figures from the released data reproduces them byte for byte.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1787097600")  # 2026-08-19, the freeze date
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
# analysis/ in the working tree, data/ in the released bundle
ANA = os.path.join(HERE, "..", "analysis")
if not os.path.exists(os.path.join(ANA, "stats_results.json")):
    ANA = os.path.normpath(os.path.join(HERE, "..", "data"))
os.makedirs(OUT, exist_ok=True)

S = json.load(open(f"{ANA}/stats_results.json"))
merged = json.load(open(f"{ANA}/wave_a_merged.json"))
kw = json.load(open(f"{ANA}/keyword_profiles.json"))
core = [r for r in merged.values() if r.get("coded")]
N = len(core)

BLUE, ORANGE = "#2a78d6", "#eb6834"
ORD_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
ORD5 = ["#b9d3f5", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, GRAY_DEEMPH = "#e1e0d9", "#c3c2b7", "#b5b3ac"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK2,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "pdf.fonttype": 42,
})


def style_ax(ax, keep_bottom=True):
    for s in ("top", "right") + (() if keep_bottom else ("bottom",)):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# ---- slide: mentioned vs used vs proposed ----
FAMS = [("Graph neural nets", {"gcn", "gat", "graphsage", "gnn_generic", "hetero_gnn",
                               "temporal_gnn", "hypergraph"}),
        ("Transformers", {"transformer"}),
        ("GBDT (XGB/LGBM)", {"xgboost", "lightgbm", "catboost", "gbdt_generic"}),
        ("Named LLMs", {"llm_named"}),
        ("Random Forest", {"random_forest"})]
rows = []
for name, keys in FAMS:
    prop = base = ment = tot = 0
    for r in core:
        if keys & set((kw.get(r["id"]) or {}).get("models", {})):
            tot += 1  # keyword mention rate, the same definition the paper reports
        if r["primary_method"] in keys:
            prop += 1
        elif keys & (set(r["component_methods"]) | set(r["baseline_methods"])):
            base += 1
        elif keys & set((kw.get(r["id"]) or {}).get("models", {})):
            ment += 1
    rows.append((name, 100 * prop / N, 100 * base / N, 100 * ment / N,
                 100 * tot / N))

fig, ax = plt.subplots(figsize=(5.6, 3.4))
y = np.arange(len(rows))[::-1]
p = np.array([r[1] for r in rows])
b = np.array([r[2] for r in rows])
m = np.array([r[3] for r in rows])
ax.barh(y, p, height=0.6, color=BLUE, label="proposed")
ax.barh(y, b, left=p + 0.5, height=0.6, color=ORANGE, label="used elsewhere")
ax.barh(y, m, left=p + b + 1.0, height=0.6, color=GRAY_DEEMPH, label="only mentioned")
for i, (_n, pp, bb, mm, tt) in enumerate(rows):
    if pp >= 9:
        ax.annotate(f"{pp:.0f}%", (pp / 2, y[i]), ha="center", va="center",
                    fontsize=11.5, color="white", fontweight="bold")
    ax.annotate(f"{tt:.0f}% mentioned", (pp + bb + mm + 1.5, y[i]), va="center",
                fontsize=11.5, color=INK2)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=13)
ax.set_xlim(0, 88)
ax.set_xticks([])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
          frameon=False, fontsize=11, handlelength=1.0, columnspacing=1.2)
style_ax(ax, keep_bottom=False)
fig.savefig(os.path.join(OUT, "slide_mentions.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- slide: evaluation realism (same Venn as Figure 5 of the paper) ----
AQUA = "#1baf7a"
V = S["realism_venn"]
nev = S["n_evaluating"]
reg = {k: v["k"] for k, v in V["regions"].items()}
exp = {k: v["expected"] for k, v in V["regions"].items()}
fig, ax = plt.subplots(figsize=(5.6, 3.9))
ax.add_patch(plt.Rectangle((-3.45, -3.35), 6.9, 6.75, facecolor="#f1f0ea",
                           edgecolor="none", zorder=0))
for (cx, cy), col in (((0.0, 0.86), BLUE), ((-0.94, -0.78), ORANGE),
                      ((0.94, -0.78), AQUA)):
    ax.add_patch(plt.Circle((cx, cy), 1.62, fill=False, edgecolor=col,
                            linewidth=2.2, zorder=2))
ax.text(0.0, 2.86, "future shift", ha="center", va="center", fontsize=12.5,
        color=BLUE, fontweight="bold")
ax.text(-1.65, -2.86, "extreme\nimbalance", ha="center", va="center", fontsize=12.5,
        color=ORANGE, fontweight="bold", linespacing=1.15)
ax.text(1.65, -2.86, "asymmetric\ncost", ha="center", va="center", fontsize=12.5,
        color=AQUA, fontweight="bold", linespacing=1.15)
for key, (x, y) in (("T", (0.0, 1.72)), ("P", (-1.70, -1.42)), ("C", (1.70, -1.42)),
                    ("TP", (-0.90, 0.30)), ("TC", (0.90, 0.30)), ("PC", (0.0, -1.55))):
    ax.text(x, y, str(reg[key]), ha="center", va="center", fontsize=13, color=INK,
            zorder=3)
for key, (x, y) in (("TPC", (0.0, 0.16)), ("none", (-2.50, 2.46))):
    ax.text(x, y, str(reg[key]), ha="center", va="center", fontsize=17, color=INK,
            fontweight="bold", zorder=3)
    ax.text(x, y - 0.48, f"{exp[key]:.1f}", ha="center", va="center",
            fontsize=10, color=MUTED, zorder=3)
ax.text(0.0, -3.80, "grey: the count expected if the three were independent",
        ha="center", va="center", fontsize=10.5, color=MUTED)
ax.set_xlim(-3.55, 3.55)
ax.set_ylim(-4.05, 3.5)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(os.path.join(OUT, "slide_realism.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- slide: measured gains, one metric at a time ----
# Same rule as the paper: never pool percentage points across metrics.
V2 = S["deltas_v2"]["corpus"]
pts = V2["paper_points"]
MET = [("pr_auc", "PR-AUC", BLUE), ("f1", "F1", ORANGE), ("roc_auc", "ROC-AUC", "#1baf7a")]
mrows = [m for m in MET if sum(q["metric"] == m[0] for q in pts) >= 3]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
rng = np.random.default_rng(7)
for j, (kmet, label, col) in enumerate(mrows):
    v = np.array([q["median_delta_pp"] for q in pts if q["metric"] == kmet])
    y0 = len(mrows) - 1 - j
    yj = y0 + rng.uniform(-0.13, 0.13, size=len(v))
    ax.scatter(np.clip(v, -20, 40), yj, s=60, color=col, alpha=0.85,
               edgecolors=SURFACE, linewidths=1.2, zorder=3)
    med = V2["by_metric"][kmet]["median"]
    ax.plot([med, med], [y0 - 0.27, y0 + 0.27], color=col, linewidth=3, zorder=4)
    ax.annotate(f"median {med:+.1f} pp", (med, y0 + 0.34), ha="center", fontsize=12,
                color=col, fontweight="bold")
ax.axvline(0, color=INK2, linewidth=1.0, zorder=2)
ax.set_yticks(range(len(mrows)))
ax.set_yticklabels([m[1] for m in mrows][::-1], fontsize=13)
ax.set_ylim(-0.62, len(mrows) - 0.32)
ax.set_xlim(-22, 42)
ax.set_xlabel("gain of the proposed model over the authors' own strongest\n"
              "conventional baseline (percentage points of that metric)", fontsize=11.5)
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
fig.savefig(os.path.join(OUT, "slide_delta.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- slide: artifact readiness ladder ----
L = S["artifact_ladder"]
fig, ax = plt.subplots(figsize=(5.6, 3.2))
rungs = [("claimed, no link", L.get("claim_without_link", 0), "#d8d7d0"),
         ("dead link / expired", L.get("dead", 0), ORD5[0]),
         ("resolves, can't inspect", L.get("resolves_uninspectable", 0), "#c9c8c1"),
         ("no code in it", L.get("placeholder", 0) + L.get("data_only", 0), ORD5[1]),
         ("code, no setup", L.get("code_only", 0), ORD5[2]),
         ("runnable-looking", L.get("runnable_looking", 0), ORD5[3]),
         ("fully specified", L.get("fully_specified", 0), ORD5[4])]
tot = sum(r[1] for r in rungs)
yy = np.arange(len(rungs))[::-1]
ax.barh(yy, [r[1] for r in rungs], height=0.6, color=[r[2] for r in rungs])
for i, (_n, v, _c) in enumerate(rungs):
    ax.annotate(f"{v}", (v, yy[i]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=13, color=INK, fontweight="bold")
ax.set_yticks(yy)
ax.set_yticklabels([r[0] for r in rungs], fontsize=13)
ax.set_xlim(0, max(r[1] for r in rungs) * 1.35)
ax.set_xticks([])
ax.set_xlabel(f"{tot} papers claiming an artifact", fontsize=11.5)
style_ax(ax, keep_bottom=False)
fig.savefig(os.path.join(OUT, "slide_ladder.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- slide: academia vs industry ----
H2 = S["H2"]
items = [("deployment evidence", H2["deployment"]),
         ("out-of-time evaluation", H2["temporal"]),
         ("usable artifact", H2["artifact_live"]),
         ("public data", H2["public_data"])]
fig, ax = plt.subplots(figsize=(5.6, 3.0))
yy = np.arange(len(items))[::-1]
for i, (label, h) in enumerate(items):
    a, b = 100 * h["prop_exposed"]["p"], 100 * h["prop_unexposed"]["p"]
    ax.plot([b, a], [yy[i], yy[i]], color=GRID, linewidth=3, zorder=1,
            solid_capstyle="round")
    ax.scatter([b], [yy[i]], s=90, color=GRAY_DEEMPH, zorder=3, edgecolors="white",
               linewidths=1.2)
    ax.scatter([a], [yy[i]], s=90, color=ORANGE, zorder=3, edgecolors="white",
               linewidths=1.2)
    ax.annotate(f"{a:.0f}%", (a, yy[i]), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=12, color=ORANGE, fontweight="bold")
    ax.annotate(f"{b:.0f}%", (b, yy[i]), xytext=(0, -16), textcoords="offset points",
                ha="center", fontsize=12, color=INK2)
ax.set_yticks(yy)
ax.set_yticklabels([i[0] for i in items], fontsize=13)
ax.set_xlim(-4, 100)
ax.set_ylim(-0.6, len(items) - 0.3)
ax.set_xticks([])
n_ind = H2["n_industry_involved"]
ax.scatter([], [], s=90, color=ORANGE, label=f"industry authors (n={n_ind})")
ax.scatter([], [], s=90, color=GRAY_DEEMPH, label=f"no industry author (n={N - n_ind})")
ax.legend(loc="upper right", frameon=False, fontsize=11.5, handlelength=1.0,
          borderaxespad=0.1)
style_ax(ax, keep_bottom=False)
fig.savefig(os.path.join(OUT, "slide_industry.pdf"), bbox_inches="tight")
plt.close(fig)

# ---- slide: the year's method vocabulary (tag cloud) ----
# Size is the number of core papers whose full text mentions the family; colour
# marks the families that are somebody's headline contribution often enough to
# count. Both quantities are measured directly and never divided by each other,
# because the mention lexicon and the coded proposed-method label are separate
# instruments. A cloud cannot rank, so the precise version is the next slide.
LABELS = {
    "gnn_generic": "graph neural nets", "ensemble_stacking": "ensembles / stacking",
    "transformer": "Transformers", "random_forest": "Random Forest",
    "xgboost": "XGBoost", "gcn": "GCN", "mlp_shallow_nn": "MLP",
    "gbdt_generic": "gradient boosting", "temporal_gnn": "temporal GNN",
    "contrastive_ssl": "contrastive / SSL", "lstm_gru": "LSTM / GRU",
    "logistic_regression": "logistic regression", "llm_named": "LLMs", "gat": "GAT",
    "svm": "SVM", "autoencoder_vae": "autoencoders / VAE",
    "rl": "reinforcement learning", "graphsage": "GraphSAGE",
    "hetero_gnn": "heterogeneous GNN", "federated": "federated learning",
    "lightgbm": "LightGBM", "bert_family": "BERT family", "gan": "GANs",
    "quantum": "quantum ML", "isolation_forest": "Isolation Forest",
    "catboost": "CatBoost", "one_class": "one-class SVM",
    "diffusion": "diffusion models", "diff_privacy": "differential privacy",
    "ft_transformer_tabular_dl": "FT-Transformer", "tabnet": "TabNet",
    "hypergraph": "hypergraph NN", "bandit": "bandits",
    "point_process": "point processes",
}
PROPOSED_CUT = 5  # families that are the headline contribution of >= this many papers

ment, prop = Counter(), Counter()
for r in core:
    for k in set((kw.get(r["id"]) or {}).get("models", {})):
        ment[k] += 1
    prop[r["primary_method"]] += 1
words = [(LABELS[k], n, prop.get(k, 0) >= PROPOSED_CUT)
         for k, n in ment.items() if k in LABELS]
words.sort(key=lambda w: -w[1])
# seed the biggest term in the middle and grow outwards, so the greedy line
# packer below lands the large type on the middle lines
pyramid = deque()
for i, w in enumerate(words):
    (pyramid.appendleft if i % 2 else pyramid.append)(w)

FS_MIN, FS_MAX, GAP, LEAD, ASPECT = 8.5, 27.0, 14.0, 1.5, 2.15
cmin, cmax = min(w[1] for w in words), max(w[1] for w in words)
fig = plt.figure(figsize=(9.0, 4.2))
renderer = fig.canvas.get_renderer()
FIGW, FIGH = (fig.get_size_inches() * fig.dpi)
placed = []
for label, n, is_proposed in pyramid:
    fs = FS_MIN + (FS_MAX - FS_MIN) * ((n - cmin) / (cmax - cmin)) ** 0.5
    t = fig.text(0, 0, label, fontsize=fs, color=BLUE if is_proposed else GRAY_DEEMPH,
                 fontweight="bold" if is_proposed else "normal",
                 ha="left", va="center")
    bb = t.get_window_extent(renderer)
    placed.append([t, bb.width, bb.height])


def pack(maxw):
    lines, cur, curw = [], [], 0.0
    for item in placed:
        if cur and curw + GAP + item[1] > maxw:
            lines.append((cur, curw))
            cur, curw = [], 0.0
        curw += (GAP if cur else 0) + item[1]
        cur.append(item)
    lines.append((cur, curw))
    heights = [max(i[2] for i in ln) * LEAD for ln, _ in lines]
    return lines, heights


# the packer's line width is a free parameter; pick the one whose packed block
# comes closest to the target aspect, so the cloud fits a landscape slide
widest = max(i[1] for i in placed)
cand = [widest + w for w in range(0, 900, 10)]
best = min(cand, key=lambda mw: abs((lambda l, h: max(x[1] for x in l) / sum(h))
                                    (*pack(mw)) - ASPECT))
lines, lineh = pack(best)
blockw, blockh = max(w for _, w in lines), sum(lineh)
y = (FIGH + blockh) / 2
for (ln, w), h in zip(lines, lineh):
    y -= h / 2
    x = (FIGW - w) / 2
    for t, tw, _th in ln:
        t.set_position((x / FIGW, y / FIGH))
        x += tw + GAP
    y -= h / 2
fig.savefig(os.path.join(OUT, "slide_cloud.pdf"), bbox_inches="tight")
plt.close(fig)


# ============ slide: where each method fits ============
DM = S["domain_method"]
drows, dcols = DM["rows"], DM["columns"]
Msh = np.array([[r["cells"][c["key"]]["share_of_domain"] or 0 for c in dcols]
                for r in drows])
Ncl = np.array([[r["cells"][c["key"]]["n"] for c in dcols] for r in drows])
Dcl = np.array([[r["cells"][c["key"]]["n_deployed"] for c in dcols] for r in drows])
SHORT_ROW = {"payments_cards": "Payments, cards", "aml_mules": "AML, mules",
             "identity_ato": "Identity, ATO", "scams": "Scams",
             "platform_abuse": "Platform abuse", "crypto": "Crypto",
             "other": "Other domains"}
SHORT_COL = {"classical": "GBDT /\nclassical", "gnn": "Graph\nneural nets",
             "sequence": "Sequence /\nbehavioral", "llm": "LLM-\ncentred",
             "rules": "Rules", "rl_bandit": "RL /\nbandits"}
fig, ax = plt.subplots(figsize=(8.4, 4.3))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq", ["#f4f8fe", "#b9d3f5", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab"])
ax.imshow(Msh, cmap=cmap, vmin=0, vmax=max(0.35, Msh.max()), aspect="auto")
for i in range(Msh.shape[0]):
    for j in range(Msh.shape[1]):
        if Ncl[i, j] == 0:
            continue
        dark = Msh[i, j] > 0.20
        ax.text(j, i - (0.13 if Dcl[i, j] else 0.0), f"{Ncl[i, j]}", ha="center",
                va="center", fontsize=15, color="white" if dark else INK,
                fontweight="bold" if dark else "normal")
        if Dcl[i, j]:
            ax.text(j, i + 0.27, f"{Dcl[i, j]} deployed", ha="center", va="center",
                    fontsize=8.5, color="white" if dark else INK2)
for i in range(Msh.shape[0] + 1):
    ax.axhline(i - 0.5, color=SURFACE, linewidth=2.0)
for j in range(Msh.shape[1] + 1):
    ax.axvline(j - 0.5, color=SURFACE, linewidth=2.0)
ax.set_xticks(range(len(dcols)))
ax.set_xticklabels([SHORT_COL[c["key"]] for c in dcols], fontsize=11, color=INK2)
ax.set_yticks(range(len(drows)))
ax.set_yticklabels([f"{SHORT_ROW[r['key']]} ({r['n_papers']})" for r in drows],
                   fontsize=11.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.savefig(os.path.join(OUT, "slide_domain.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ slide: attention vs deployment ============
# a slide holds fewer labels than a figure: only families with >= 7 papers
AV = [a for a in S["attention_vs_deployment"] if a["n_proposed"] >= 7]
LBL = {"llm": "LLM-centred", "gnn": "Graph neural nets", "other": "Other",
       "tabular_classical": "Classical tabular", "quantum": "Quantum",
       "gbdt": "GBDT", "rules": "Rules", "rl_bandit": "RL / bandits",
       "federated_privacy": "Federated", "sequence": "Sequence models",
       "generative": "Generative", "anomaly": "Anomaly detection"}
fig, ax = plt.subplots(figsize=(8.4, 4.4))
pts_ = {}
for a in AV:
    kk = (round(100 * a["share_of_corpus"]["p"], 2),
          round(100 * a["deployment_rate"]["p"], 2))
    pts_.setdefault(kk, []).append(a)
xmax = max(k[0] for k in pts_)
zero = [a for k, v in pts_.items() if k[1] == 0 for a in v]
for (xi, yi), fams in pts_.items():
    if yi == 0:
        continue
    n = sum(f["n_proposed"] for f in fams)
    ax.scatter([xi], [yi], s=60 + 16 * n, color=BLUE, alpha=0.85,
               edgecolors=SURFACE, linewidths=1.6, zorder=3)
    right = xi < 0.62 * xmax
    ax.annotate(" & ".join(LBL.get(f["family"], f["family"]) for f in fams),
                (xi, yi), xytext=(16 if right else -16, 0),
                textcoords="offset points", ha="left" if right else "right",
                va="center", fontsize=11, color=INK2)
if zero:
    zx = [100 * a["share_of_corpus"]["p"] for a in zero]
    ax.scatter(zx, [0] * len(zx), s=[60 + 16 * a["n_proposed"] for a in zero],
               color=GRAY_DEEMPH, alpha=0.9, edgecolors=SURFACE, linewidths=1.6,
               zorder=3)
    ax.annotate("no deployment evidence at all", (max(zx), 0), xytext=(16, 0),
                textcoords="offset points", ha="left", va="center", fontsize=10,
                color=MUTED)
dep = 100 * S["descriptive"]["deployment"]["p"]
ax.axhline(dep, color=GRAY_DEEMPH, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
ax.annotate(f"corpus deployment rate {dep:.0f}%", (0.4, dep), xytext=(0, -15),
            textcoords="offset points", ha="left", fontsize=10, color=MUTED)
ax.set_xlabel("research attention: % of papers proposing the family", fontsize=11.5)
ax.set_ylabel("% with production\nor pilot evidence", fontsize=11.5)
ax.set_xlim(0, xmax * 1.34)
ax.set_ylim(-5, max(k[1] for k in pts_) * 1.16)
style_ax(ax)
ax.grid(axis="y", color=GRID, linewidth=0.6)
fig.savefig(os.path.join(OUT, "slide_attention.pdf"), bbox_inches="tight")
plt.close(fig)


# ============ slide: the baseline split ============
# One bar, two numbers: how much of the literature offers a comparison at all.
V2 = S["deltas_v2"]
n_prop = V2["n_proposing_evaluating"]
n_none = V2["n_without_conventional_comparison"]
n_cmp = V2["corpus"]["n_papers"]
n_win = V2["corpus"]["n_wins"]
fig, ax = plt.subplots(figsize=(8.6, 2.5))
ax.barh([0], [n_none], height=0.62, color=GRAY_DEEMPH)
ax.barh([0], [n_cmp], left=n_none + 1.2, height=0.62, color=BLUE)
ax.text(n_none / 2, 0, f"{n_none}", ha="center", va="center", fontsize=30,
        color="white", fontweight="bold")
ax.text(n_none / 2, -0.52, "no extractable comparison", ha="center",
        va="center", fontsize=12.5, color=INK2)
ax.text(n_none + 1.2 + n_cmp / 2, 0, f"{n_cmp}", ha="center", va="center",
        fontsize=30, color="white", fontweight="bold")
ax.text(n_none + 1.2 + n_cmp / 2, -0.52, "compared", ha="center", va="center",
        fontsize=12.5, color=INK2)
ax.text(n_prop / 2, 0.72, "170 papers propose a model and evaluate it", ha="center",
        va="center", fontsize=11, color=MUTED)
ax.annotate(f"of these, {n_win} win", (n_none + 1.2 + n_cmp / 2, 0.40),
            ha="center", va="bottom", fontsize=12.5, color=BLUE, fontweight="bold")
ax.set_xlim(0, n_prop + 1.2)
ax.set_ylim(-0.95, 1.0)
ax.axis("off")
fig.savefig(os.path.join(OUT, "slide_baseline.pdf"), bbox_inches="tight")
plt.close(fig)

print("slide figures written to", os.path.normpath(OUT))
