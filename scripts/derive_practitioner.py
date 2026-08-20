#!/usr/bin/env python3
"""Merge the three practitioner coding waves (mentor round).

P  production dossier   21 deployed systems, coded twice, disagreements resolved
                        conservatively and listed for human review
L  LLM roles            56 papers that use a language model, 20 coded twice
V  domain reliability   40 papers re-coded from full text against the
                        abstract-level fraud_domain label the heatmap rests on

Usage: python3 derive_practitioner.py <workflow_transcript_dir>
Writes: production_dossier.json, llm_roles.json, domain_recode_kappa.json,
        practitioner_queue.json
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
WF = sys.argv[1]

ID_RE = re.compile(r"arXiv id: (\d{4}\.\d{4,5})|arXiv paper (\d{4}\.\d{4,5})")
# Weaker claims first: when two coders disagree we keep the weaker one.
DEPLOY_ORDER = ["unclear", "aspirational", "offline_only_on_production_data",
                "pilot_or_trial", "in_production"]
EVAL_ORDER = ["unclear", "offline_on_public_data", "offline_on_production_data",
              "online_shadow_or_monitoring", "online_ab_test",
              "live_deployment_report"]


def kappa(a, b):
    """Cohen's kappa for two label sequences."""
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if pe >= 1:
        return 1.0
    return round((po - pe) / (1 - pe), 3)


def classify(head):
    """Which wave an agent belonged to, from its own prompt."""
    if "operational facts of one deployed" in head:
        return "P"
    if "uses a large language model" in head:
        return "L"
    if "which fraud domain" in head:
        return "V"
    return None


def index_agents(wf):
    out = {}
    for fn in os.listdir(wf):
        if not fn.startswith("agent-") or not fn.endswith(".jsonl"):
            continue
        aid = fn[len("agent-"):-len(".jsonl")]
        head = open(os.path.join(wf, fn), encoding="utf-8",
                    errors="replace").read(12000)
        m = ID_RE.search(head)
        w = classify(head)
        if m and w:
            out[aid] = (m.group(1) or m.group(2), w)
    return out


def main():
    idx = index_agents(WF)
    seen = defaultdict(list)          # (wave, pid) -> [result, ...]
    order = []
    for line in open(os.path.join(WF, "journal.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") == "result" and d.get("agentId") in idx:
            pid, w = idx[d["agentId"]]
            seen[(w, pid)].append(d["result"])
            order.append((w, pid))

    queue = []
    merged = json.load(open(f"{HERE}/wave_a_merged.json"))

    # ------------------------------------------------------------------ P
    prod, pdis = {}, Counter()
    for (w, pid), rs in sorted(seen.items()):
        if w != "P":
            continue
        a = rs[0]
        b = rs[1] if len(rs) > 1 else None
        rec = dict(a)
        rec["n_coders"] = len(rs)
        if b:
            for f, order_ in (("deployment_status", DEPLOY_ORDER),
                              ("evaluation_mode", EVAL_ORDER)):
                if a[f] != b[f]:
                    pdis[f] += 1
                    rank = {v: i for i, v in enumerate(order_)}
                    rec[f] = min(a[f], b[f], key=lambda v: rank.get(v, 0))
                    queue.append({"wave": "P", "id": pid, "field": f,
                                  "a": a[f], "b": b[f], "kept": rec[f],
                                  "evidence_a": a.get(f + "_evidence"),
                                  "evidence_b": b.get(f + "_evidence")})
            for f in ("company", "incumbent_system", "business_metric",
                      "latency_constraint", "scale"):
                if (a[f] is None) != (b[f] is None):
                    pdis[f] += 1
                    # a claim only one coder could evidence is kept, flagged
                    rec[f] = a[f] if a[f] is not None else b[f]
                    queue.append({"wave": "P", "id": pid, "field": f,
                                  "a": a[f], "b": b[f], "kept": rec[f]})
            rec["confidence"] = min(a["confidence"], b["confidence"],
                                    key=lambda c: ["low", "medium", "high"].index(c))
        rec["title"] = merged.get(pid, {}).get("title", "")
        rec["primary_family"] = merged.get(pid, {}).get("primary_family")
        rec["fraud_domain"] = merged.get(pid, {}).get("fraud_domain", [])
        prod[pid] = rec
    kap_p = {}
    for f in ("deployment_status", "evaluation_mode"):
        pairs = [(rs[0][f], rs[1][f]) for (w, pid), rs in seen.items()
                 if w == "P" and len(rs) > 1]
        kap_p[f] = kappa([x for x, _ in pairs], [y for _, y in pairs])
    prod_out = {
        "n_papers": len(prod),
        "dual_coded": sum(r["n_coders"] > 1 for r in prod.values()),
        "field_disagreements": dict(pdis),
        "kappa": kap_p,
        "deployment_status": dict(Counter(r["deployment_status"]
                                          for r in prod.values()).most_common()),
        "evaluation_mode": dict(Counter(r["evaluation_mode"]
                                        for r in prod.values()).most_common()),
        "n_named_company": sum(bool(r["company"]) for r in prod.values()),
        "n_with_incumbent": sum(bool(r["incumbent_system"]) for r in prod.values()),
        "n_with_business_metric": sum(bool(r["business_metric"]) for r in prod.values()),
        "n_with_latency": sum(bool(r["latency_constraint"]) for r in prod.values()),
        "n_online": sum(r["evaluation_mode"] in
                        ("online_ab_test", "online_shadow_or_monitoring",
                         "live_deployment_report") for r in prod.values()),
        "papers": prod,
    }
    json.dump(prod_out, open(f"{HERE}/production_dossier.json", "w"), indent=1)

    # ------------------------------------------------------------------ L
    roles, ldual = {}, []
    for (w, pid), rs in sorted(seen.items()):
        if w != "L":
            continue
        roles[pid] = dict(rs[0], n_coders=len(rs),
                          title=merged.get(pid, {}).get("title", ""),
                          primary_family=merged.get(pid, {}).get("primary_family"))
        if len(rs) > 1:
            ldual.append((rs[0], rs[1], pid))
    for a, b, pid in ldual:
        for f in ("role", "in_decision_path", "deployment"):
            if a[f] != b[f]:
                queue.append({"wave": "L", "id": pid, "field": f,
                              "a": a[f], "b": b[f],
                              "evidence_a": a.get(f + "_evidence") or a.get("role_evidence"),
                              "evidence_b": b.get(f + "_evidence") or b.get("role_evidence")})
    by_role = defaultdict(list)
    for pid, r in roles.items():
        by_role[r["role"]].append(pid)
    roles_out = {
        "n_papers": len(roles),
        "dual_coded": len(ldual),
        "kappa": {f: kappa([a[f] for a, _b, _p in ldual], [b[f] for _a, b, _p in ldual])
                  for f in ("role", "in_decision_path", "deployment",
                            "latency_reported", "human_in_loop")},
        "roles": {role: {
            "n": len(pids),
            "n_in_decision_path": sum(roles[p]["in_decision_path"] == "yes" for p in pids),
            "n_latency_reported": sum(roles[p]["latency_reported"] == "yes" for p in pids),
            "n_human_in_loop": sum(roles[p]["human_in_loop"] == "yes" for p in pids),
            "n_deployment": sum(roles[p]["deployment"] == "yes" for p in pids),
            "mitigations": dict(Counter(roles[p]["hallucination_mitigation"]
                                        for p in pids).most_common()),
            "ids": sorted(pids),
        } for role, pids in sorted(by_role.items(), key=lambda kv: -len(kv[1]))},
        "n_in_decision_path": sum(r["in_decision_path"] == "yes" for r in roles.values()),
        "n_latency_reported": sum(r["latency_reported"] == "yes" for r in roles.values()),
        "papers": roles,
    }
    json.dump(roles_out, open(f"{HERE}/llm_roles.json", "w"), indent=1)

    # ------------------------------------------------------------------ V
    rows = []
    for (w, pid), rs in sorted(seen.items()):
        if w != "V":
            continue
        coded = merged.get(pid, {}).get("fraud_domain") or []
        recode = rs[0]["fraud_domain"]
        rows.append({"id": pid, "abstract_level": coded, "full_text": recode,
                     "primary_match": bool(coded) and coded[0] == recode[0],
                     "any_overlap": bool(set(coded) & set(recode)),
                     "confidence": rs[0]["confidence"],
                     "evidence": rs[0]["evidence"]})
        if not (set(coded) & set(recode)):
            queue.append({"wave": "V", "id": pid, "field": "fraud_domain",
                          "a": coded, "b": recode, "evidence_b": rs[0]["evidence"]})
    dom_out = {
        "n": len(rows),
        "kappa_primary_label": kappa([r["abstract_level"][0] if r["abstract_level"] else "none"
                                      for r in rows],
                                     [r["full_text"][0] for r in rows]),
        "primary_agreement": round(sum(r["primary_match"] for r in rows) / len(rows), 3)
        if rows else None,
        "any_overlap": round(sum(r["any_overlap"] for r in rows) / len(rows), 3)
        if rows else None,
        "rows": rows,
    }
    json.dump(dom_out, open(f"{HERE}/domain_recode_kappa.json", "w"), indent=1)
    json.dump(queue, open(f"{HERE}/practitioner_queue.json", "w"), indent=1)

    print(json.dumps({
        "production": {k: prod_out[k] for k in
                       ("n_papers", "dual_coded", "kappa", "deployment_status",
                        "evaluation_mode", "n_with_incumbent",
                        "n_with_business_metric", "n_with_latency", "n_online")},
        "llm_roles": {k: roles_out[k] for k in ("n_papers", "dual_coded", "kappa",
                                                "n_in_decision_path",
                                                "n_latency_reported")},
        "llm_role_counts": {k: v["n"] for k, v in roles_out["roles"].items()},
        "domain": {k: dom_out[k] for k in ("n", "kappa_primary_label",
                                           "primary_agreement", "any_overlap")},
        "queue_items": len(queue),
    }, indent=1))


if __name__ == "__main__":
    main()
