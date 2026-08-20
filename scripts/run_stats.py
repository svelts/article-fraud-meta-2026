#!/usr/bin/env python3
"""All inferential statistics for the meta-analysis -> stats_results.json.

Five pre-designated primary tests (H1-H5) carry a Holm correction; everything
else is exploratory and reported with exact uncorrected p. Every headline
proportion gets a Wilson 95% interval. Deterministic: fixed RNG seed, no
wall-clock inputs.

Run with the viz-env interpreter (system scipy is ABI-broken):
  <scratchpad>/viz-env/bin/python run_stats.py
"""
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
import statsmodels.api as sm

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
SEED = 20260819
OUT = os.path.join(HERE, "stats_results.json")


def sweep_path():
    """The raw sweep sits beside the working tree's other inputs, one level up."""
    for p in (os.path.join(HERE, "arxiv-2025-2026-sweep.json"),
              os.path.join(HERE, "..", "arxiv-2025-2026-sweep.json")):
        if os.path.exists(p):
            return p
    raise SystemExit("arxiv-2025-2026-sweep.json not found")

MONTHS = ["2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01",
          "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07",
          "2026-08"]


# ---------------------------------------------------------------- helpers
def wilson(k, n, z=1.959963985):
    if n == 0:
        return {"k": k, "n": n, "p": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "p": round(p, 4),
            "lo": round(max(0.0, c - h), 4), "hi": round(min(1.0, c + h), 4)}


def fisher2x2(a, b, c, d, label):
    """a,b = exposed yes/no ; c,d = unexposed yes/no."""
    table = [[a, b], [c, d]]
    odds, p = stats.fisher_exact(table)
    # Haldane-corrected log-OR CI
    a2, b2, c2, d2 = a + .5, b + .5, c + .5, d + .5
    lor = np.log((a2 * d2) / (b2 * c2))
    se = np.sqrt(1 / a2 + 1 / b2 + 1 / c2 + 1 / d2)
    p1 = a / (a + b) if a + b else None
    p2 = c / (c + d) if c + d else None
    diff = (p1 - p2) if None not in (p1, p2) else None
    se_d = (np.sqrt(p1 * (1 - p1) / (a + b) + p2 * (1 - p2) / (c + d))
            if None not in (p1, p2) else None)
    return {
        "label": label, "table": table, "p": float(p),
        "odds_ratio": None if not np.isfinite(odds) else round(float(odds), 3),
        "or_ci": [round(float(np.exp(lor - 1.96 * se)), 3),
                  round(float(np.exp(lor + 1.96 * se)), 3)],
        "prop_exposed": wilson(a, a + b), "prop_unexposed": wilson(c, c + d),
        "diff_pp": None if diff is None else round(100 * diff, 1),
        "diff_ci_pp": None if diff is None else
            [round(100 * (diff - 1.96 * se_d), 1), round(100 * (diff + 1.96 * se_d), 1)],
    }


def holm(pairs):
    """pairs = [(name, p)] -> {name: {p, p_holm, reject_05}}"""
    order = sorted(pairs, key=lambda t: t[1])
    m, out, running = len(order), {}, 0.0
    for i, (name, p) in enumerate(order):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[name] = {"p": float(p), "p_holm": float(f"{adj:.4g}"),
                     "reject_at_05": bool(adj < 0.05)}
    return out


def logistic_trend(flags, months, label):
    """P(family present) ~ month index; returns OR per month and per year."""
    x = np.array([MONTHS.index(m) for m in months], float)
    y = np.array(flags, float)
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return {"label": label, "n": int(len(y)), "events": int(y.sum()),
                "note": "too few events for a stable fit"}
    X = sm.add_constant(x)
    try:
        res = sm.Logit(y, X).fit(disp=0)
    except Exception as e:  # separation etc.
        return {"label": label, "n": int(len(y)), "error": repr(e)[:120]}
    b, se = res.params[1], res.bse[1]
    return {"label": label, "n": int(len(y)), "events": int(y.sum()),
            "or_per_month": round(float(np.exp(b)), 4),
            "or_per_month_ci": [round(float(np.exp(b - 1.96 * se)), 4),
                                round(float(np.exp(b + 1.96 * se)), 4)],
            "or_per_year": round(float(np.exp(12 * b)), 3),
            "or_per_year_ci": [round(float(np.exp(12 * (b - 1.96 * se))), 3),
                               round(float(np.exp(12 * (b + 1.96 * se))), 3)],
            "p": float(res.pvalues[1])}


def window_simulation(months, flags, rng, n_sim=20000):
    """How often does a flat-rate corpus manufacture a 2026-only half-over-half
    swing at least as large as the observed one?"""
    months = np.array(months)
    flags = np.array(flags, float)
    p = flags.mean()
    m26 = np.array([m.startswith("2026") for m in months])
    h1 = m26 & np.array([m <= "2026-04" for m in months])
    h2 = m26 & np.array([m > "2026-04" for m in months])
    if h1.sum() == 0 or h2.sum() == 0:
        return None
    obs = flags[h2].mean() - flags[h1].mean()
    sim = rng.binomial(1, p, size=(n_sim, len(flags)))
    swings = sim[:, h2].mean(axis=1) - sim[:, h1].mean(axis=1)
    return {"observed_swing_pp": round(100 * float(obs), 1),
            "full_year_rate": round(float(p), 4),
            "n_h1": int(h1.sum()), "n_h2": int(h2.sum()),
            "p_swing_at_least_as_large": round(
                float((np.abs(swings) >= abs(obs)).mean()), 4)}


def venn_structure(rows, fields, labels="TPC", n_sim=20000):
    """Joint distribution of three binary quality flags, against the null that
    they are independent. Each region gets its observed count and the count
    expected from the marginals alone; the two regions the paper reads---all
    three properties, and none of them---get a permutation p obtained by
    shuffling each column independently, which preserves every marginal and
    destroys only the association between them.

    Reported for the whole population and separately within and outside
    industry-involved papers, so that clustering cannot be read as an artifact
    of who wrote the paper. Exploratory: exact uncorrected p, not in the Holm
    family.
    """
    def block(pop, seed):
        mat = np.array([[1 if r.get(f) == "yes" else 0 for f in fields]
                        for r in pop], dtype=int)
        n = len(mat)
        if n == 0:
            return None
        marg = mat.mean(axis=0)
        regions = {}
        for mask in range(8):
            want = np.array([(mask >> i) & 1 for i in range(len(fields))])
            key = "".join(c for c, b in zip(labels, want) if b) or "none"
            regions[key] = {
                "k": int(np.sum(np.all(mat == want, axis=1))),
                "expected": round(float(n * np.prod(
                    np.where(want == 1, marg, 1 - marg))), 1)}
        rng_local = np.random.default_rng(seed)
        cols = [mat[:, i].copy() for i in range(len(fields))]
        obs = {k: regions[k]["k"] for k in ("TPC", "none")}
        ge = {k: 0 for k in obs}
        for _ in range(n_sim):
            s = np.column_stack([rng_local.permutation(c) for c in cols]).sum(axis=1)
            if int(np.sum(s == len(fields))) >= obs["TPC"]:
                ge["TPC"] += 1
            if int(np.sum(s == 0)) >= obs["none"]:
                ge["none"] += 1
        return {"n": n, "regions": regions, "n_sim": n_sim,
                "marginals": {f: int(c) for f, c in zip(fields, mat.sum(axis=0))},
                "p_all_three": ge["TPC"] / n_sim, "p_none": ge["none"] / n_sim}

    out = block(rows, SEED + 1)
    out["pairwise"] = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        fi, fj = fields[i], fields[j]
        cell = Counter((r.get(fi) == "yes", r.get(fj) == "yes") for r in rows)
        out["pairwise"][labels[i] + labels[j]] = fisher2x2(
            cell[(True, True)], cell[(True, False)],
            cell[(False, True)], cell[(False, False)],
            f"{fi} x {fj}")
    out["by_industry"] = {
        "industry": block([r for r in rows if r["industry_involved"]], SEED + 2),
        "not_industry": block([r for r in rows if not r["industry_involved"]],
                              SEED + 3)}
    return out


# ---------------------------------------------------------------- main
# ---------------------------------------------------------------- practitioner blocks
# Everything below was added in the mentor round. Each block that needs randomness
# opens its own stream from a SEED offset, so H1-H5 and realism_venn are untouched.

# The six method columns a practitioner chooses between, and the domains they
# choose between them for. Both are collapses of the coded vocabularies; a paper
# with two domain labels is counted in both rows, which is stated in the caption.
DOMAIN_ROWS = [
    ("payments_cards", "Payments and cards", ["payments_card", "banking_transactions"]),
    ("aml_mules", "AML and mule networks", ["aml_mules"]),
    ("identity_ato", "Identity, KYC and ATO", ["identity_kyc"]),
    ("scams", "Scams and social engineering", ["scams_social_engineering"]),
    ("platform_abuse", "Merchant and platform abuse", ["ecommerce_platform_abuse"]),
    ("crypto", "Crypto and web3", ["crypto_web3"]),
    ("other", "Insurance, telecom, markets, cross-domain",
     ["insurance", "telecom", "market_accounting_fraud", "cross_domain_general"]),
]
METHOD_COLS = [
    ("classical", "GBDT / classical tabular", ["gbdt", "tabular_classical", "tabular_dl"]),
    ("gnn", "Graph neural nets", ["gnn"]),
    ("sequence", "Sequence / behavioral", ["sequence"]),
    ("llm", "LLM-centred", ["llm"]),
    ("rules", "Rules and heuristics", ["rules"]),
    ("rl_bandit", "RL and bandits", ["rl_bandit"]),
]
# The two of the eighteen sweep queries that name a method. Everything else is
# stated in terms of the fraud problem, so the union of those sixteen is the
# method-agnostic sampling frame used for the ascertainment check.
METHOD_QUERIES = {'all:fraud AND all:"large language model"',
                  'all:fraud AND all:"graph neural network"'}
# Fixed before the extraction wave ran: which metric speaks for a paper when it
# reports several. Imbalance-aware first, then the two most common.
METRIC_HIERARCHY = ["pr_auc", "f1", "roc_auc", "recall", "precision_at_k",
                    "precision", "mcc", "accuracy", "other"]


def bernoulli_mixture(mat, k=2, iters=500):
    """Deterministic EM for a k-class Bernoulli mixture on binary indicators.

    Reported only to show what a latent-class reading would look like. With three
    indicators a two-class model has 7 free parameters against 7 degrees of
    freedom: it is saturated, so its fit is not evidence for two classes.
    """
    n, d = mat.shape
    pi = np.array([0.3, 0.7])[:k]
    p = np.vstack([np.full(d, 0.8), np.full(d, 0.15)])[:k]
    for _ in range(iters):
        lg = np.log(np.clip(p, 1e-9, 1 - 1e-9))
        lg1 = np.log(np.clip(1 - p, 1e-9, 1 - 1e-9))
        ll = mat @ lg.T + (1 - mat) @ lg1.T + np.log(np.clip(pi, 1e-9, None))
        ll -= ll.max(axis=1, keepdims=True)
        w = np.exp(ll)
        w /= w.sum(axis=1, keepdims=True)
        pi = w.mean(axis=0)
        p = (w.T @ mat) / np.clip(w.sum(axis=0)[:, None], 1e-9, None)
    lg = np.log(np.clip(p, 1e-9, 1 - 1e-9))
    lg1 = np.log(np.clip(1 - p, 1e-9, 1 - 1e-9))
    ll = mat @ lg.T + (1 - mat) @ lg1.T + np.log(np.clip(pi, 1e-9, None))
    m = ll.max(axis=1, keepdims=True)
    loglik = float((m.ravel() + np.log(np.exp(ll - m).sum(axis=1))).sum())
    n_par = k - 1 + k * d
    return {"n": int(n), "class_sizes": [round(float(x), 4) for x in pi],
            "class_probs": [[round(float(x), 4) for x in row] for row in p],
            "loglik": round(loglik, 3), "n_parameters": n_par,
            "df_available": 2 ** d - 1,
            "saturated": n_par >= 2 ** d - 1}


def boot_median_ci(v, rng, n_boot=10000):
    """Percentile bootstrap interval for a median."""
    if len(v) < 3:
        return {"median": round(float(np.median(v)), 2) if len(v) else None,
                "lo": None, "hi": None, "n": len(v)}
    a = np.asarray(v, dtype=float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    meds = np.median(a[idx], axis=1)
    return {"median": round(float(np.median(a)), 2),
            "lo": round(float(np.percentile(meds, 2.5)), 2),
            "hi": round(float(np.percentile(meds, 97.5)), 2), "n": len(a)}


def record_delta_pp(r):
    """Gain in percentage points, deciding the scale from the pair, not each score.

    Papers print scores either as fractions or as percentages, and the two
    scores of one comparison always share a scale. Deciding per score breaks
    when a metric is genuinely small: an average precision of 2.34% against
    1.42% would otherwise be read as 0.0234 against 1.42.
    """
    p, c = r["proposed_score"], r["best_classical_score"]
    if p is None or c is None:
        return None
    scale = 100.0 if max(abs(p), abs(c)) > 1.5 else 1.0
    return 100.0 * (p - c) / scale


def paper_level_points(recs, hierarchy=True):
    """One point per paper: its delta on the highest-ranked metric it reports."""
    by_paper = defaultdict(list)
    for r in recs:
        by_paper[r["id"]].append(r)
    pts = []
    for pid, rows in by_paper.items():
        if hierarchy:
            rank = {m: i for i, m in enumerate(METRIC_HIERARCHY)}
            best = min(rank.get(r["metric"], 99) for r in rows)
            chosen = [r for r in rows if rank.get(r["metric"], 99) == best]
            metric = chosen[0]["metric"]
        else:
            chosen, metric = rows, "any"
        d = [record_delta_pp(r) for r in chosen]
        splits = Counter(r["split_type"] for r in chosen)
        pts.append({"id": pid, "metric": metric, "n_records": len(chosen),
                    "median_delta_pp": round(float(np.median(d)), 3),
                    "split": splits.most_common(1)[0][0]})
    return sorted(pts, key=lambda x: x["median_delta_pp"])


def delta_summary(recs, rng, label):
    """The corpus-wide synthesis: win/loss first, magnitude only per metric."""
    pts = paper_level_points(recs)
    if not pts:
        return {"label": label, "n_papers": 0}
    wins = sum(p["median_delta_pp"] > 0 for p in pts)
    out = {"label": label, "n_records": len(recs), "n_papers": len(pts),
           "win_rate": wilson(wins, len(pts)),
           "n_wins": wins,
           "sign_test_p": float(stats.binomtest(wins, len(pts), 0.5).pvalue),
           "cross_metric_median_pp": round(
               float(np.median([p["median_delta_pp"] for p in pts])), 2)}
    per_metric = defaultdict(list)
    for p in pts:
        per_metric[p["metric"]].append(p["median_delta_pp"])
    out["by_metric"] = {m: dict(boot_median_ci(v, rng),
                                n_wins=sum(x > 0 for x in v))
                        for m, v in sorted(per_metric.items(),
                                           key=lambda kv: -len(kv[1]))}
    temp = [p["median_delta_pp"] for p in pts if p["split"] == "temporal"]
    rand = [p["median_delta_pp"] for p in pts
            if p["split"] in ("random_cv", "transductive")]
    split = {"n_temporal": len(temp), "n_random": len(rand),
             "median_temporal_pp": round(float(np.median(temp)), 2) if temp else None,
             "median_random_pp": round(float(np.median(rand)), 2) if rand else None}
    if len(temp) >= 3 and len(rand) >= 3:
        u, p = stats.mannwhitneyu(temp, rand, alternative="two-sided")
        split.update({"mannwhitney_u": float(u), "p": float(p)})
        split["win_rate_temporal"] = wilson(sum(x > 0 for x in temp), len(temp))
        split["win_rate_random"] = wilson(sum(x > 0 for x in rand), len(rand))
    out["by_split"] = split
    out["paper_points"] = pts
    return out


def main():
    rng = np.random.default_rng(SEED)
    merged = json.load(open(f"{HERE}/wave_a_merged.json"))
    deltas = json.load(open(f"{HERE}/deltas_verified.json"))
    classified = {r["id"]: r for r in json.load(open(f"{HERE}/classified_all.json"))}
    kw = json.load(open(f"{HERE}/keyword_profiles.json"))

    core = [r for r in merged.values() if r.get("coded")]
    ev = [r for r in core if r.get("evaluating")]
    R = {"n_core_coded": len(core), "n_evaluating": len(ev), "seed": SEED}

    yes = lambda rs, f: sum(r.get(f) == "yes" for r in rs)

    # ---------------- descriptive, with Wilson CIs
    R["descriptive"] = {
        "temporal_split": wilson(yes(ev, "q_temporal_split"), len(ev)),
        "realistic_prevalence": wilson(yes(ev, "q_realistic_prevalence"), len(ev)),
        "strong_classical_baseline": wilson(
            yes(ev, "q_strong_classical_baseline"), len(ev)),
        "multi_seed_or_ci": wilson(yes(ev, "q_multi_seed_or_ci"), len(ev)),
        "cost_aware_metric": wilson(yes(ev, "q_cost_aware_metric"), len(ev)),
        "public_code": wilson(yes(core, "q_public_code"), len(core)),
        "public_data": wilson(yes(core, "q_public_data"), len(core)),
        "deployment": wilson(yes(core, "q_deployment"), len(core)),
        "industry_involved": wilson(sum(r["industry_involved"] for r in core), len(core)),
        "benchmark_user": wilson(sum(r["benchmark_user"] for r in core), len(core)),
        "artifact_live": wilson(sum(r["artifact_live"] for r in core), len(core)),
    }
    R["realism_distribution"] = {
        str(k): wilson(v, len(ev)) for k, v in
        sorted(Counter(r["realism_count"] for r in ev).items())}
    R["realism_mean"] = round(float(np.mean([r["realism_count"] for r in ev])), 3)

    # ---------------- joint structure of the realism triple (exploratory)
    # The marginals above say how often each property is met; this says whether
    # meeting one predicts meeting another. Uses its own RNG streams so the
    # pre-existing simulation results downstream are unaffected.
    REALISM_FIELDS = ["q_temporal_split", "q_realistic_prevalence",
                      "q_cost_aware_metric"]
    R["realism_venn"] = venn_structure(ev, REALISM_FIELDS)
    R["primary_family"] = dict(Counter(r["primary_family"] for r in core).most_common())
    R["primary_method"] = dict(Counter(r["primary_method"] for r in core).most_common())
    R["strongest_baseline_family"] = dict(
        Counter(r["strongest_baseline_family"] for r in ev).most_common())
    R["affiliation_type"] = dict(Counter(r["affiliation_type"] for r in core).most_common())
    R["artifact_ladder"] = dict(Counter(r["artifact_rung"] for r in core).most_common())

    # classical-baseline share among papers that ran any comparison
    comp = [r for r in ev if r["strongest_baseline_family"] != "none_run"]
    classical_best = sum(r["strongest_baseline_family"] in
                         ("gbdt", "random_forest", "lr_svm", "other_classical")
                         for r in comp)
    gbdt_best = sum(r["strongest_baseline_family"] in ("gbdt", "random_forest")
                    for r in comp)
    R["comparison_papers"] = {
        "n_with_any_baseline": len(comp),
        "tree_ensemble_is_strongest_baseline": wilson(gbdt_best, len(comp)),
        "n_no_baseline_run": sum(r["strongest_baseline_family"] == "none_run"
                                 for r in ev),
        "classical_is_strongest_baseline": wilson(classical_best, len(comp)),
    }

    # mention-rate vs use-rate gap (the reviewer's headline methodological point)
    fam_of = {"gnn": {"gcn", "gat", "graphsage", "gnn_generic", "hetero_gnn",
                      "temporal_gnn", "hypergraph"},
              "llm": {"llm_named", "bert_family"},
              "gbdt": {"xgboost", "lightgbm", "catboost", "gbdt_generic"},
              "random_forest": {"random_forest"},
              "transformer": {"transformer"},
              "tabpfn": {"tabpfn"}}
    gap = {}
    for fam, keys in fam_of.items():
        ment = sum(bool(keys & set((kw.get(r["id"]) or {}).get("models", {})))
                   for r in core)
        prop = sum(r["primary_method"] in keys for r in core)
        used = sum(bool(keys & (set([r["primary_method"]]) |
                                set(r["component_methods"]) |
                                set(r["baseline_methods"]))) for r in core)
        base = sum(bool(keys & set(r["baseline_methods"])) for r in core)
        gap[fam] = {"mentioned": wilson(ment, len(core)),
                    "used_anywhere": wilson(used, len(core)),
                    "proposed_as_primary": wilson(prop, len(core)),
                    "run_as_baseline": wilson(base, len(core))}
    R["mention_vs_use"] = gap

    primaries = []  # (name, p) for Holm

    # ---------------- H1: novel primary family vs realistic evaluation
    novel = lambda r: r["primary_family"] in ("gnn", "llm")
    a = sum(novel(r) and r["q_temporal_split"] == "yes" for r in ev)
    b = sum(novel(r) and r["q_temporal_split"] != "yes" for r in ev)
    c = sum(not novel(r) and r["q_temporal_split"] == "yes" for r in ev)
    d = sum(not novel(r) and r["q_temporal_split"] != "yes" for r in ev)
    h1 = fisher2x2(a, b, c, d, "GNN/LLM-primary x temporal split")
    nov_rc = [r["realism_count"] for r in ev if novel(r)]
    oth_rc = [r["realism_count"] for r in ev if not novel(r)]
    u, pu = stats.mannwhitneyu(nov_rc, oth_rc, alternative="two-sided")
    h1["realism_mw"] = {"u": float(u), "p": float(pu),
                        "median_novel": float(np.median(nov_rc)),
                        "median_other": float(np.median(oth_rc)),
                        "n_novel": len(nov_rc), "n_other": len(oth_rc)}
    R["H1"] = h1
    primaries.append(("H1", h1["p"]))

    # ---------------- H2: industry involvement
    def split_by(rs, expo, outc):
        a = sum(expo(r) and outc(r) for r in rs)
        b = sum(expo(r) and not outc(r) for r in rs)
        c = sum(not expo(r) and outc(r) for r in rs)
        d = sum(not expo(r) and not outc(r) for r in rs)
        return a, b, c, d
    ind = lambda r: r["industry_involved"]
    h2 = {}
    h2["deployment"] = fisher2x2(*split_by(core, ind, lambda r: r["q_deployment"] == "yes"),
                                 "industry x deployment")
    h2["temporal"] = fisher2x2(*split_by(ev, ind, lambda r: r["q_temporal_split"] == "yes"),
                               "industry x temporal split")
    h2["artifact_live"] = fisher2x2(*split_by(core, ind, lambda r: r["artifact_live"]),
                                    "industry x live artifact")
    h2["public_data"] = fisher2x2(*split_by(core, ind, lambda r: r["q_public_data"] == "yes"),
                                  "industry x public data")
    h2["n_industry_involved"] = sum(ind(r) for r in core)
    h2["degraded_to_descriptive"] = h2["n_industry_involved"] < 25
    R["H2"] = h2
    primaries.append(("H2", h2["deployment"]["p"]))

    # ---------------- H3: benchmark users
    bm = lambda r: r["benchmark_user"]
    h3 = {"artifact_live": fisher2x2(*split_by(core, bm, lambda r: r["artifact_live"]),
                                     "benchmark use x live artifact"),
          "deployment": fisher2x2(*split_by(core, bm, lambda r: r["q_deployment"] == "yes"),
                                  "benchmark use x deployment"),
          "temporal": fisher2x2(*split_by(ev, bm, lambda r: r["q_temporal_split"] == "yes"),
                                "benchmark use x temporal split")}
    # exploratory: adjust for industry involvement
    X = np.column_stack([[float(bm(r)) for r in core],
                         [float(ind(r)) for r in core]])
    y = np.array([float(r["artifact_live"]) for r in core])
    try:
        res = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
        h3["logit_artifact_live"] = {
            "or_benchmark": round(float(np.exp(res.params[1])), 3),
            "or_industry": round(float(np.exp(res.params[2])), 3),
            "p_benchmark": float(res.pvalues[1]), "p_industry": float(res.pvalues[2]),
            "n": int(len(y)), "events": int(y.sum()), "note": "exploratory"}
    except Exception as e:
        h3["logit_artifact_live"] = {"error": repr(e)[:120]}
    R["H3"] = h3
    primaries.append(("H3", h3["artifact_live"]["p"]))

    # ---------------- H4: within-paper gains by split protocol
    recs = [r for r in deltas["records"] if r["usable"]]
    R["deltas"] = {
        "n_records_extracted": len(deltas["records"]),
        "n_usable": len(recs),
        "n_quarantined": sum(r["quarantined"] for r in deltas["records"]),
        "n_papers_with_records": len({r["id"] for r in deltas["records"]}),
        "n_papers_usable": len({r["id"] for r in recs}),
        "no_records_reasons": dict(Counter(deltas["no_records"].values())),
        "by_dataset": dict(Counter(r["dataset"] for r in recs)),
        "by_metric": dict(Counter(r["metric"] for r in recs)),
        "by_split": dict(Counter(r["split_type"] for r in recs)),
    }
    # how often the comparison is missing rather than close
    with_any = {r["id"] for r in deltas["records"]}
    with_classical = {r["id"] for r in deltas["records"]
                      if r["best_classical_score"] is not None}
    proposing = {r["id"] for r in deltas["records"]
                 if r.get("excluded_reason") is None}
    R["deltas"]["n_benchmark_papers_read"] = len(with_any | set(deltas["no_records"]))
    R["deltas"]["n_proposing_papers_read"] = len(proposing)
    # papers that propose a model and produced records, but never ran a classical
    # comparison; the denominator is the same set of papers
    R["deltas"]["n_no_classical_comparison"] = len(proposing - with_classical)
    R["deltas"]["n_no_table_at_all"] = sum(
        1 for v in deltas["no_records"].values() if v == "no_classical_baseline")
    # how often the test-set fraud rate is even stated where we could read a table
    prev = [r["test_prevalence_pct"] for r in recs
            if r.get("test_prevalence_pct") is not None]
    R["deltas"]["prevalence"] = {
        "n_records_stating": len(prev), "n_records": len(recs),
        "n_papers_stating": len({r["id"] for r in recs
                                 if r.get("test_prevalence_pct") is not None}),
        "median_pct": round(float(np.median(prev)), 3) if prev else None,
        "min_pct": min(prev) if prev else None, "max_pct": max(prev) if prev else None}
    # normalize: express every score on a 0-1 scale before differencing
    def norm(r, key):
        v = r[key]
        return v / 100.0 if v is not None and v > 1.5 else v
    per_paper = defaultdict(list)
    for r in recs:
        dn = norm(r, "proposed_score") - norm(r, "best_classical_score")
        r["delta_norm_pp"] = round(100 * dn, 3)
        per_paper[(r["id"], r["split_type"])].append(r["delta_norm_pp"])
    paper_pts = [{"id": pid, "split": sp, "median_delta_pp": float(np.median(v)),
                  "n_records": len(v)} for (pid, sp), v in per_paper.items()]
    R["deltas"]["paper_points"] = sorted(paper_pts, key=lambda d: d["median_delta_pp"])
    temp = [p["median_delta_pp"] for p in paper_pts if p["split"] == "temporal"]
    rand = [p["median_delta_pp"] for p in paper_pts if p["split"] in
            ("random_cv", "transductive")]
    h4 = {"n_temporal_papers": len(temp), "n_random_papers": len(rand),
          "median_temporal_pp": round(float(np.median(temp)), 2) if temp else None,
          "median_random_pp": round(float(np.median(rand)), 2) if rand else None}
    if len(temp) >= 3 and len(rand) >= 3:
        u, p = stats.mannwhitneyu(temp, rand, alternative="two-sided")
        h4.update({"mannwhitney_u": float(u), "p": float(p)})
        obs = np.median(rand) - np.median(temp)
        pool = np.array(temp + rand)
        lab = np.array([0] * len(temp) + [1] * len(rand))
        cnt = 0
        for _ in range(20000):
            pr = rng.permutation(lab)
            cnt += abs(np.median(pool[pr == 1]) - np.median(pool[pr == 0])) >= abs(obs)
        h4["permutation_p"] = round(float(cnt / 20000), 4)
    else:
        h4["p"] = 1.0
        h4["note"] = "too few papers per arm for a two-sample test"
    wins = [p for p in paper_pts if p["median_delta_pp"] > 0]
    h4["proposed_beats_classical"] = wilson(len(wins), len(paper_pts))
    if paper_pts:
        bt = stats.binomtest(len(wins), len(paper_pts), 0.5)
        h4["sign_test_p"] = float(bt.pvalue)
        h4["median_delta_all_pp"] = round(
            float(np.median([p["median_delta_pp"] for p in paper_pts])), 2)
    # cleanest stratum: Elliptic only
    ell = defaultdict(list)
    for r in recs:
        if r["dataset"] == "elliptic":
            ell[(r["id"], r["split_type"])].append(r["delta_norm_pp"])
    h4["elliptic_stratum"] = [
        {"id": pid, "split": sp, "median_delta_pp": round(float(np.median(v)), 2)}
        for (pid, sp), v in ell.items()]
    R["H4"] = h4
    primaries.append(("H4", h4.get("p", 1.0)))

    # ---------------- H5: are the method trends real?
    core_all = [r for r in classified.values() if r["relevance"] == "core"
                and r["month"] in MONTHS]
    fam_flag = defaultdict(list)
    months = [r["month"] for r in core_all]
    for fam in ("gnn_graph", "llm_agents", "tabular_classical", "sequence_models",
                "anomaly_unsupervised", "theory_stats", "synthetic_data_gen"):
        fam_flag[fam] = [float(fam in r["method_family"]) for r in core_all]
    h5 = {"definition": "abstract-level method_family flags, all coded core papers",
          "n": len(core_all)}
    for fam, flags in fam_flag.items():
        if sum(flags) >= 8:
            h5[fam] = logistic_trend(flags, months, fam)
            sim = window_simulation(months, flags, rng)
            if sim:
                h5[fam]["window_simulation"] = sim
    # the joint stability claim needs BOTH families: take the larger p
    p_gnn = h5.get("gnn_graph", {}).get("p", 1.0)
    p_llm = h5.get("llm_agents", {}).get("p", 1.0)
    h5["primary_p"] = float(max(p_gnn, p_llm))
    h5["primary_note"] = ("joint claim of stability: the larger of the GNN and LLM "
                          "slope p-values enters the Holm family. The primary test "
                          "uses abstract-level family flags because that is the "
                          "construct the trend claims in the literature are made on; "
                          "a use-level replication is reported alongside.")
    # robustness: same trends on second-pass primary_method coding
    coded_months = [r["month"] for r in core if r["month"] in MONTHS]
    for fam, keys in (("gnn_primary", {"gnn"}), ("llm_primary", {"llm"})):
        flags = [float(r["primary_family"] in keys) for r in core
                 if r["month"] in MONTHS]
        if sum(flags) >= 8:
            h5[fam] = logistic_trend(flags, coded_months, fam)
    R["H5"] = h5
    primaries.append(("H5", h5["primary_p"]))

    R["holm"] = holm(primaries)
    R["monthly_core_volume"] = {m: sum(1 for r in core_all if r["month"] == m)
                                for m in MONTHS}

    # ============================================================ mentor round
    # Ascertainment: two of the eighteen queries name a method, and we then
    # report method shares. Recompute them on the papers the sixteen
    # problem-based queries found on their own.
    sweep = json.load(open(sweep_path()))
    mq = {d["id"].split("v")[0]: set(d.get("matched_queries") or []) for d in sweep}
    agnostic = [r for r in core if (mq.get(r["id"], set()) - METHOD_QUERIES)]
    asc = {"n_core": len(core), "n_core_agnostic_frame": len(agnostic),
           "n_core_found_only_by_method_queries": len(core) - len(agnostic),
           "method_queries": sorted(METHOD_QUERIES), "families": {}}
    for fam, keys in fam_of.items():
        def rates(rows):
            ment = sum(bool(keys & set((kw.get(r["id"]) or {}).get("models", {})))
                       for r in rows)
            prop = sum(r["primary_method"] in keys for r in rows)
            used = sum(bool(keys & (set([r["primary_method"]]) |
                                    set(r["component_methods"]) |
                                    set(r["baseline_methods"]))) for r in rows)
            return (wilson(ment, len(rows)), wilson(used, len(rows)),
                    wilson(prop, len(rows)))
        f_ment, f_used, f_prop = rates(core)
        a_ment, a_used, a_prop = rates(agnostic)
        asc["families"][fam] = {
            "mentioned_full": f_ment, "mentioned_agnostic": a_ment,
            "used_full": f_used, "used_agnostic": a_used,
            "proposed_full": f_prop, "proposed_agnostic": a_prop,
            "shift_mentioned_pp": round(100 * (a_ment["p"] - f_ment["p"]), 1),
            "shift_used_pp": round(100 * (a_used["p"] - f_used["p"]), 1),
            "shift_proposed_pp": round(100 * (a_prop["p"] - f_prop["p"]), 1)}
    asc["max_abs_shift_proposed_pp"] = max(
        abs(v["shift_proposed_pp"]) for v in asc["families"].values())
    R["ascertainment"] = asc

    # Where each method is proposed: domain x method family, with the deployment
    # overlay. Multi-label domains put a paper in two rows.
    dm = {"note": "papers with two domain labels are counted in both rows",
          "rows": [], "n_multilabel": sum(len(r["fraud_domain"]) > 1 for r in core)}
    for rkey, rlabel, rvals in DOMAIN_ROWS:
        rows = [r for r in core if set(r["fraud_domain"]) & set(rvals)]
        cells = {}
        for ckey, clabel, cvals in METHOD_COLS:
            sel = [r for r in rows if r["primary_family"] in cvals]
            cells[ckey] = {"n": len(sel),
                           "share_of_domain": round(len(sel) / len(rows), 4) if rows else None,
                           "n_deployed": sum(r["q_deployment"] == "yes" for r in sel),
                           "n_temporal": sum(r["q_temporal_split"] == "yes" for r in sel)}
        dm["rows"].append({"key": rkey, "label": rlabel, "n_papers": len(rows),
                           "n_deployed": sum(r["q_deployment"] == "yes" for r in rows),
                           "cells": cells})
    dm["columns"] = [{"key": k, "label": lab,
                      "n": sum(r["primary_family"] in v for r in core)}
                     for k, lab, v in METHOD_COLS]
    R["domain_method"] = dm

    # Research attention against operational evidence, by proposed family.
    att = []
    for fam, n in Counter(r["primary_family"] for r in core).most_common():
        if fam in (None, "not_applicable") or n < 5:
            continue
        sel = [r for r in core if r["primary_family"] == fam]
        att.append({"family": fam, "n_proposed": n,
                    "share_of_corpus": wilson(n, len(core)),
                    "n_deployment": sum(r["q_deployment"] == "yes" for r in sel),
                    "deployment_rate": wilson(
                        sum(r["q_deployment"] == "yes" for r in sel), n),
                    "n_temporal": sum(r["q_temporal_split"] == "yes" for r in sel),
                    "temporal_rate": wilson(
                        sum(r["q_temporal_split"] == "yes" for r in sel), n)})
    R["attention_vs_deployment"] = sorted(att, key=lambda d: -d["n_proposed"])

    # What a latent-class reading of the realism triple would say, and why it
    # cannot carry the weight of a "two populations" claim.
    mat = np.array([[1 if r.get(f) == "yes" else 0 for f in REALISM_FIELDS]
                    for r in ev], dtype=float)
    R["realism_mixture"] = dict(bernoulli_mixture(mat),
                                fields=REALISM_FIELDS,
                                note=("two-class Bernoulli mixture on three binary "
                                      "indicators is exactly identified: fit cannot "
                                      "distinguish two classes from dependence"))

    # Corpus-wide effect synthesis (mentor round). H4 above is untouched: it stays
    # on its pre-registered benchmark-engagement frame. This block re-runs the same
    # extraction over every evaluating paper, reports win/loss as the primary
    # statistic, and never pools magnitudes across metrics.
    v2path = os.path.join(HERE, "deltas_v2.json")
    if os.path.exists(v2path):
        d2 = json.load(open(v2path))
        rng2 = np.random.default_rng(SEED + 10)
        usable = [r for r in d2["records"] if r["usable"]]
        with_class = [r for r in usable if r["best_classical_score"] is not None]
        old_roster = {r["id"] for r in deltas["records"]} | set(deltas["no_records"])
        five = {"elliptic", "paysim", "ulb_creditcard", "ieee_cis", "amlsim_ibm_aml"}
        block = {
            "n_papers_read": len({r["id"] for r in d2["records"]}) + len(d2["no_records"]),
            "n_records_extracted": len(d2["records"]),
            "n_quarantined": sum(r["quarantined"] for r in d2["records"]),
            "n_usable_records": len(usable),
            "no_records_reasons": dict(Counter(d2["no_records"].values())),
            "metric_hierarchy": METRIC_HIERARCHY,
            "metrics_extracted": dict(Counter(r["metric"] for r in usable).most_common()),
            "datasets": dict(Counter(r["dataset"] for r in usable).most_common()),
            "outliers": sorted(
                [{"id": r["id"], "metric": r["metric"], "dataset": r["dataset_name"],
                  "proposed": r["proposed_score"], "classical": r["best_classical_score"],
                  "delta_pp": round(record_delta_pp(r), 1),
                  "confidence": r["confidence"]}
                 for r in with_class
                 if abs(record_delta_pp(r)) > 20],
                key=lambda x: x["delta_pp"]),
            "corpus": delta_summary(with_class, rng2, "all evaluating papers"),
            "sensitivity_benchmark_frame": delta_summary(
                [r for r in with_class if r["id"] in old_roster], rng2,
                "papers on the original benchmark-engagement roster"),
            "sensitivity_five_benchmarks": delta_summary(
                [r for r in with_class if r["dataset"] in five], rng2,
                "records on the five recurring benchmarks only"),
            "sensitivity_high_confidence": delta_summary(
                [r for r in with_class if r["confidence"] == "high"], rng2,
                "high-confidence extractions only"),
        }
        # how often the comparison is simply absent, corpus-wide
        proposing = {r["id"] for r in core
                     if r["primary_method"] != "not_applicable" and r["evaluating"]}
        have_class = {r["id"] for r in with_class}
        have_any = {r["id"] for r in d2["records"]}
        block["n_proposing_evaluating"] = len(proposing)
        block["n_with_conventional_comparison"] = len(proposing & have_class)
        block["n_without_conventional_comparison"] = len(proposing - have_class)
        block["share_without_conventional_comparison"] = wilson(
            len(proposing - have_class), len(proposing))
        block["n_with_records_but_no_classical"] = len((proposing & have_any) - have_class)
        block["n_unextractable"] = len(proposing - have_any)
        # convergent validity: the extraction and the independent rubric flag are
        # two different readings of "did this paper compare against a conventional
        # model", coded by different agents from different prompts
        block["agreement_with_rubric_flag"] = wilson(
            sum((r["id"] in have_class) == (r["q_strong_classical_baseline"] == "yes")
                for r in ev), len(ev))
        block["dual_agreement"] = d2["dual_agreement"]
        prv = [r["test_prevalence_pct"] for r in usable
               if r.get("test_prevalence_pct") is not None]
        block["prevalence"] = {
            "n_papers": len({r["id"] for r in usable}),
            "n_papers_stating": len({r["id"] for r in usable
                                     if r.get("test_prevalence_pct") is not None}),
            "median_pct": round(float(np.median(prv)), 3) if prv else None,
            "max_pct": max(prv) if prv else None}
        R["deltas_v2"] = block

    for name, path in (("production", "production_dossier.json"),
                       ("llm_roles", "llm_roles.json"),
                       ("domain_reliability", "domain_recode_kappa.json")):
        p = os.path.join(HERE, path)
        if os.path.exists(p):
            R[name] = json.load(open(p))

    json.dump(R, open(OUT, "w"), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ("n_core_coded", "n_evaluating", "holm")},
                     indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
