#!/usr/bin/env python3
"""Merge the coding waves with the mechanical evidence, derive analysis fields,
and flag everything that needs adjudication.

Inputs
  workflow journals    per-paper Wave A / Wave B agent returns
  classified_all.json  first-pass abstract-level rubric
  keyword_profiles.json  mention counts (used only as cross-checks)
  code_release_core.json / own_repo_liveness.json / repo_audit_raw.json /
  repo_readme_judgments.json   artifact evidence -> availability ladder
  affiliations_mechanical.json independent affiliation parse

Outputs
  wave_a_merged.json   one record per core paper, coded + derived + flags
  deltas_verified.json Wave B records with score-verification verdicts
  repo_ladder.json     per-artifact ladder rung
  flags_report.json    cross-check disagreements for adjudication

Usage: python3 derive_codes.py <scratchpad_dir> <waveA_journal> <waveB_journal>
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
SCRATCH, JA, JB = sys.argv[1], sys.argv[2], sys.argv[3]

# artifact-ownership adjudications carried over from the first-pass audit
OWN_ADD = {"2607.17353"}
OWN_DROP = {"2604.23494"}  # links a prior paper's dataset repo, not its own code

# ---- adjudicated Wave B rulings (analysis/delta_adjudications.json) ----
# Papers that propose no model of their own cannot contribute a novel-over-baseline
# gain. The general rule is applied below via primary_method == "not_applicable";
# these two were adjudicated explicitly after the reliability pass disagreed.
ADJ_EXCLUDE = {
    "2604.19514": "critique paper: contributes an evaluation protocol, no proposed model",
    "2604.21093": "benchmark paper: contributes a generator and protocol, no proposed model",
}
# Record-level rulings: both passes had read supplementary or duplicate-metric
# tables. Key = paper; value = the adjudicated record set (replaces extraction).
ADJ_RECORDS = {
    "2603.14592": [dict(
        dataset="paysim", dataset_name="PaySim", split_type="temporal",
        split_evidence="evaluated primarily on PaySim under strict chronological splits",
        test_prevalence_pct=None, metric="roc_auc", metric_name="ROC-AUC",
        proposed_name="STC-MixHop (ours)", proposed_family="gnn_generic",
        proposed_score=0.717, proposed_std=None,
        best_classical_name="MLP", best_classical_family="mlp",
        best_classical_score=0.981, best_classical_std=None,
        best_overall_name="MLP", best_overall_score=0.981, own_run="yes",
        table_ref="Table 3 (headline PaySim results)",
        evidence_rows="MLP | 0.981 | 0.854 ... STC-MixHop (ours) | 0.717 | 0.061",
        confidence="high")],
    "2603.06473": [dict(
        dataset="ulb_creditcard", dataset_name="European credit-card (ULB/Kaggle)",
        split_type="random_cv",
        split_evidence="mean over 3x repeated stratified 5-fold cross-validation",
        test_prevalence_pct=0.172, metric="pr_auc", metric_name="average precision (AP)",
        proposed_name="MoE hybrid-quantum, 0.6 router threshold",
        proposed_family="quantum", proposed_score=0.793, proposed_std=None,
        best_classical_name="XGBoost", best_classical_family="xgboost_gbdt",
        best_classical_score=0.77, best_classical_std=None,
        best_overall_name="XGBoost", best_overall_score=0.77, own_run="yes",
        table_ref="Table 5 (average precision)",
        evidence_rows="XGBoost | 0.77 ... This model with 0.6 router threshold | 0.793",
        confidence="high")],
}

MODEL_TO_FAMILY = {
    "xgboost": "gbdt", "lightgbm": "gbdt", "catboost": "gbdt", "gbdt_generic": "gbdt",
    "random_forest": "tabular_classical", "logistic_regression": "tabular_classical",
    "svm": "tabular_classical", "isolation_forest": "anomaly",
    "one_class": "anomaly", "autoencoder_vae": "anomaly",
    "mlp_shallow_nn": "deep_other", "lstm_gru": "sequence", "transformer": "sequence",
    "point_process": "sequence",
    "bert_family": "llm", "llm_named": "llm",
    "gcn": "gnn", "gat": "gnn", "graphsage": "gnn", "gnn_generic": "gnn",
    "hetero_gnn": "gnn", "temporal_gnn": "gnn", "hypergraph": "gnn",
    "gan": "generative", "diffusion": "generative",
    "tabpfn": "tabular_dl", "tabnet": "tabular_dl",
    "ft_transformer_tabular_dl": "tabular_dl",
    "rl": "rl_bandit", "bandit": "rl_bandit",
    "contrastive_ssl": "ssl", "federated": "federated_privacy",
    "diff_privacy": "federated_privacy", "quantum": "quantum",
    "ensemble_stacking": "tabular_classical", "rules_heuristics": "rules",
    "other": "other", "not_applicable": "not_applicable",
}


def load_journal(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("type") == "result" and isinstance(r.get("result"), dict):
            out[r["result"]["id"]] = r["result"]
    return out


def read_text(pid):
    """The exact text the extraction agent read, for score verification."""
    for p in (os.path.join(SCRATCH, "fulltext_txt", pid + ".txt"),
              os.path.join(SCRATCH, "pdf_fallback", pid + ".txt")):
        if os.path.exists(p):
            return open(p, encoding="utf-8", errors="replace").read()
    return ""


def score_variants(x):
    """Plausible printed forms of an extracted number."""
    if x is None:
        return []
    v = {repr(x), str(x)}
    for prec in (0, 1, 2, 3, 4, 5):
        v.add(f"{x:.{prec}f}")
    v |= {s.lstrip("0") for s in list(v) if s.startswith("0.")}
    v |= {s.rstrip("0").rstrip(".") for s in list(v) if "." in s}
    # percentage <-> fraction (a paper may print 91.2 where we stored 0.912)
    if 0 < abs(x) <= 1:
        v |= {f"{x*100:.{p}f}" for p in (0, 1, 2, 3)}
    elif 1 < abs(x) <= 100:
        v |= {f"{x/100:.{p}f}" for p in (2, 3, 4, 5)}
    return {s for s in v if s and s not in ("0", "0.0")}


def verify_score(text, x):
    if x is None:
        return "na"
    for s in score_variants(x):
        if s in text:
            return "found"
    return "missing"


def ladder_rung(pid, live, audit, judged):
    if pid not in live:
        return "dead"
    a = audit.get(pid)
    if not a or a.get("status") != "cloned":
        return "unverifiable" if a else "dead"
    j = judged.get(pid, {})
    n_src = (a.get("n_source_files") or 0) + (a.get("n_notebooks") or 0)
    n_env = len(a.get("env_files") or [])
    run = j.get("run_instructions", "no")
    data = j.get("data_instructions", "no")
    if n_src == 0:
        # no code at all: a dataset drop still beats an empty shell
        return "placeholder" if not a.get("data_files") else "data_only"
    if n_env == 0 and run == "no":
        return "code_only"
    if n_env > 0 and run == "yes" and data == "yes":
        return "fully_specified"
    return "runnable_looking"


def main():
    wave_a = load_journal(JA)
    wave_b = load_journal(JB)
    classified = {r["id"]: r for r in json.load(open(f"{HERE}/classified_all.json"))}
    kw = json.load(open(f"{HERE}/keyword_profiles.json"))
    code_rel = json.load(open(f"{HERE}/code_release_core.json"))
    liveness = json.load(open(f"{HERE}/own_repo_liveness.json"))
    audit = {r["id"]: r for r in json.load(open(f"{HERE}/repo_audit_raw.json"))}
    judged = {r["id"]: r for r in json.load(open(f"{HERE}/repo_readme_judgments.json"))}
    aff_mech = json.load(open(f"{HERE}/affiliations_mechanical.json"))
    fable = set(json.load(open(f"{HERE}/coded_by_fable5.json"))["A"])

    own_live = {pid for pid, _u, _s in liveness["live"]} | OWN_ADD
    own_dead = {pid for pid, _u, _s in liveness["dead"]}
    own_all = (own_live | own_dead) - OWN_DROP
    own_live -= OWN_DROP

    # ---------- artifact ladder ----------
    ladder = {}
    for pid in sorted(own_all):
        ladder[pid] = {
            "rung": ladder_rung(pid, own_live, audit, judged),
            "url": next((u for i, u, _ in liveness["live"] + liveness["dead"]
                         if i == pid), None),
            "n_source_files": (audit.get(pid) or {}).get("n_source_files"),
            "n_notebooks": (audit.get(pid) or {}).get("n_notebooks"),
            "env_files": (audit.get(pid) or {}).get("env_files"),
            "commit_count": (audit.get(pid) or {}).get("commit_count"),
            "last_commit": (audit.get(pid) or {}).get("last_commit"),
            "run_instructions": judged.get(pid, {}).get("run_instructions"),
            "data_instructions": judged.get(pid, {}).get("data_instructions"),
            "paper_specific": judged.get(pid, {}).get("paper_specific"),
            "note": judged.get(pid, {}).get("note", ""),
        }

    # papers whose availability claim sits on a host the URL extractor missed
    # (Zenodo DOIs, OSF, figshare, HuggingFace, Colab): audited separately, folded
    # in here so the ladder covers every claim rather than every extracted link
    extra_path = f"{HERE}/repo_audit_extra.json"
    if os.path.exists(extra_path):
        for pid, e in json.load(open(extra_path)).items():
            st, src = e.get("status"), e.get("n_source_files")
            n_env = len(e.get("env_files") or [])
            http = e.get("http_status") or 0
            if st == "no_url_in_text":
                rung = "claim_without_link"
            elif st == "cloned":
                rung = ("data_only" if not src else
                        "runnable_looking" if n_env else "code_only")
            elif 200 <= http < 300:
                # the link resolves, but the host renders via JS: we can confirm
                # that something is there and nothing more
                rung = "resolves_uninspectable"
            else:
                rung = "dead"
            ladder[pid] = {
                "rung": rung, "url": e.get("url"), "n_source_files": src,
                "n_notebooks": None, "env_files": e.get("env_files"),
                "commit_count": None, "last_commit": None,
                "run_instructions": None, "data_instructions": None,
                "paper_specific": None, "extended_audit": True,
                "note": "host outside the extractor's list; "
                        "content inspection limited" if st != "cloned" else "",
            }
    json.dump(ladder, open(f"{HERE}/repo_ladder.json", "w"), indent=1)

    # ---------- merge Wave A ----------
    merged, flags = {}, []
    for pid, c in classified.items():
        if c["relevance"] != "core":
            continue
        a = wave_a.get(pid)
        rec = {"id": pid, "title": c["title"], "month": c["month"],
               "published": c["published"], "contribution_type": c["contribution_type"],
               "fraud_domain": c["fraud_domain"], "data_types": c["data_types"],
               "deployment_abstract": c["deployment_evidence"],
               "coder_model": "fable5" if pid in fable else "opus5",
               "coded": bool(a)}
        if not a:
            merged[pid] = rec
            continue
        rec.update({k: a[k] for k in (
            "primary_method", "primary_method_name", "component_methods",
            "baseline_methods", "strongest_baseline_family",
            "strongest_baseline_evidence", "affiliation_type", "institutions",
            "email_domains", "recurring_benchmarks_used", "other_named_datasets",
            "has_comparison_table", "uncertain_fields", "notes")})
        for q in ("q_temporal_split", "q_realistic_prevalence",
                  "q_strong_classical_baseline", "q_multi_seed_or_ci",
                  "q_cost_aware_metric", "q_public_code", "q_public_data",
                  "q_deployment"):
            rec[q] = a[q]["value"]
            rec[q + "_ev"] = a[q]["evidence"]

        # ---------- derived ----------
        rec["primary_family"] = MODEL_TO_FAMILY.get(a["primary_method"], "other")
        used = set([a["primary_method"]]) | set(a["component_methods"]) | \
            set(a["baseline_methods"])
        mentioned = set((kw.get(pid) or {}).get("models", {}))
        rec["methods_mentioned_only"] = sorted(mentioned - used)
        rec["realism_count"] = sum(rec[q] == "yes" for q in (
            "q_temporal_split", "q_realistic_prevalence", "q_cost_aware_metric"))
        rec["industry_involved"] = a["affiliation_type"] in ("industry", "mixed")
        rec["benchmark_user"] = bool(a["recurring_benchmarks_used"])
        rec["evaluating"] = (a["primary_method"] != "not_applicable"
                             and c["contribution_type"] not in ("survey", "theory"))
        rec["artifact_rung"] = ladder.get(pid, {}).get("rung", "none_claimed")
        # counted as an artifact: we opened it and found code or data. A link that
        # only resolves (JS-rendered host) does not count; a dataset or model-weight
        # drop does, because for some papers that is the contribution
        rec["artifact_live"] = rec["artifact_rung"] in (
            "code_only", "runnable_looking", "fully_specified", "data_only")
        rec["artifact_resolves"] = rec["artifact_live"] or \
            rec["artifact_rung"] == "resolves_uninspectable"

        # ---------- cross-checks ----------
        prot = (kw.get(pid) or {}).get("protocol", {})
        met = (kw.get(pid) or {}).get("metrics", {})
        def flag(field, detail):
            flags.append({"id": pid, "field": field, "detail": detail})
        if rec["q_temporal_split"] == "yes" and prot.get("temporal_split", 0) == 0:
            flag("q_temporal_split", "coded yes, 0 temporal-split keyword mentions")
        if rec["q_temporal_split"] == "no" and prot.get("temporal_split", 0) >= 3:
            flag("q_temporal_split",
                 f"coded no, {prot['temporal_split']} temporal-split mentions")
        if rec["q_multi_seed_or_ci"] == "yes" and prot.get("multi_seed_ci", 0) == 0:
            flag("q_multi_seed_or_ci", "coded yes, 0 seed/CI mentions")
        if rec["q_cost_aware_metric"] == "yes" and not any(
                met.get(k) for k in ("cost_money_metrics", "alert_budget_workload",
                                     "precision_at_k", "recall_at_fpr")):
            flag("q_cost_aware_metric", "coded yes, no cost/budget metric mentions")
        claims_code = pid in {i for i, _u, _c in code_rel["own"]}
        if (rec["q_public_code"] == "yes") != claims_code:
            flag("q_public_code",
                 f"coded {rec['q_public_code']}, first-pass own-link={claims_code}")
        pub_data_first = "public_datasets" in c["data_types"] or \
            "public_blockchain" in c["data_types"]
        if (rec["q_public_data"] == "yes") != pub_data_first:
            flag("q_public_data",
                 f"coded {rec['q_public_data']}, first-pass public-data={pub_data_first}")
        if rec["q_deployment"] == "yes" and c["deployment_evidence"] not in (
                "production", "pilot"):
            flag("q_deployment", f"UPGRADE: abstract said {c['deployment_evidence']}")
        if rec["q_deployment"] != "yes" and c["deployment_evidence"] in (
                "production", "pilot"):
            flag("q_deployment", f"DOWNGRADE: abstract said {c['deployment_evidence']}")
        mech = aff_mech.get(pid, {}).get("verdict")
        if mech and mech not in ("no_html", "unclear") and \
                mech != a["affiliation_type"]:
            flag("affiliation_type", f"coded {a['affiliation_type']}, parser {mech}")
        if a["uncertain_fields"]:
            flag("uncertain", ",".join(a["uncertain_fields"]))
        merged[pid] = rec

    json.dump(merged, open(f"{HERE}/wave_a_merged.json", "w"), indent=1)

    # ---------- Wave B verification ----------
    verified, vstats = [], Counter()
    no_model = {pid for pid, r in merged.items()
                if r.get("primary_method") == "not_applicable"}
    for pid, b in wave_b.items():
        text = read_text(pid)
        records = ADJ_RECORDS.get(pid, b["records"])
        for r in records:
            r = dict(r, id=pid)
            if pid in ADJ_RECORDS:
                r["adjudicated"] = True
            r["v_proposed"] = verify_score(text, r["proposed_score"])
            r["v_classical"] = verify_score(text, r["best_classical_score"])
            r["quarantined"] = (r["v_proposed"] == "missing"
                                or r["v_classical"] == "missing")
            if r["best_classical_score"] is not None and r["proposed_score"] is not None:
                r["delta"] = round(r["proposed_score"] - r["best_classical_score"], 6)
                r["proposed_wins"] = r["delta"] > 0
            else:
                r["delta"] = None
                r["proposed_wins"] = None
            if pid in ADJ_EXCLUDE:
                r["excluded_reason"] = ADJ_EXCLUDE[pid]
            elif pid in no_model:
                r["excluded_reason"] = "paper proposes no model of its own"
            else:
                r["excluded_reason"] = None
            r["usable"] = bool(
                not r["quarantined"] and r["delta"] is not None
                and r["own_run"] == "yes" and r["confidence"] in ("high", "medium")
                and r["excluded_reason"] is None)
            vstats["quarantined" if r["quarantined"] else "verified"] += 1
            vstats["excluded_no_proposed_model"] += bool(r["excluded_reason"])
            vstats["usable"] += bool(r["usable"])
            verified.append(r)
    json.dump({"records": verified,
               "no_records": {pid: b["no_records_reason"] for pid, b in wave_b.items()
                              if not b["records"]},
               "notes": {pid: b["notes"] for pid, b in wave_b.items() if b["notes"]}},
              open(f"{HERE}/deltas_verified.json", "w"), indent=1)

    json.dump(flags, open(f"{HERE}/flags_report.json", "w"), indent=1)

    coded = [r for r in merged.values() if r.get("coded")]
    print(f"Wave A: {len(coded)}/{len(merged)} core papers coded "
          f"({sum(r['coder_model'] == 'fable5' for r in coded)} pre-switch)")
    print("primary family:", Counter(r["primary_family"] for r in coded).most_common())
    print("affiliation:", Counter(r["affiliation_type"] for r in coded).most_common())
    print("temporal split:", Counter(r["q_temporal_split"] for r in coded))
    print("realism count:", Counter(r["realism_count"] for r in coded))
    print("ladder:", Counter(v["rung"] for v in ladder.values()).most_common())
    print("Wave B:", dict(vstats), f"papers={len(wave_b)}")
    print("flags:", Counter(f["field"] for f in flags).most_common())


if __name__ == "__main__":
    main()
