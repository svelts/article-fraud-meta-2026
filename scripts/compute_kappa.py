#!/usr/bin/env python3
"""Inter-coder agreement between the production Wave A coding and an independent
re-coding of the reliability sample.

Cohen's kappa is computed per field (never pooled) on the pre-adjudication
codes, because that is what the production process actually produces. Binary
rubric fields are scored on the analysis variable (yes vs not-yes); categorical
fields on their coded value.

Usage: python3 compute_kappa.py <waveA_journal> <dual_journal>
"""
import json
import os
import sys
from collections import Counter

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
JA, JD = sys.argv[1], sys.argv[2]

MODEL_TO_FAMILY = json.load(open(f"{HERE}/family_map.json")) if \
    os.path.exists(f"{HERE}/family_map.json") else None
if MODEL_TO_FAMILY is None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("dc", f"{_SELF}/derive_codes.py")
    dc = importlib.util.module_from_spec(spec)
    sys.argv = ["x", "/tmp", "a", "b"]
    spec.loader.exec_module(dc)
    MODEL_TO_FAMILY = dc.MODEL_TO_FAMILY
    load_journal = dc.load_journal
else:
    def load_journal(path):
        out = {}
        for line in open(path):
            r = json.loads(line)
            if r.get("type") == "result" and isinstance(r.get("result"), dict):
                out[r["result"]["id"]] = r["result"]
        return out

QF = ["q_temporal_split", "q_realistic_prevalence", "q_strong_classical_baseline",
      "q_multi_seed_or_ci", "q_cost_aware_metric", "q_public_code", "q_public_data",
      "q_deployment"]


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    cats = sorted({x for p in pairs for x in p})
    po = sum(a == b for a, b in pairs) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if pe == 1:
        return {"kappa": 1.0, "agreement": po, "n": n, "note": "degenerate (pe=1)"}
    k = (po - pe) / (1 - pe)
    # standard error (Fleiss-Cohen approximation)
    se = ((po * (1 - po)) / (n * (1 - pe) ** 2)) ** 0.5
    return {"kappa": round(k, 3), "ci": [round(k - 1.96 * se, 3), round(k + 1.96 * se, 3)],
            "agreement": round(po, 3), "n": n,
            "distribution": {c: [ca[c], cb[c]] for c in cats}}


def main():
    prod = load_journal(JA)
    dual = load_journal(JD)
    ids = sorted(set(prod) & set(dual))
    fields, disagreements = {}, []

    for f in QF:
        pairs = [(prod[i][f]["value"] == "yes", dual[i][f]["value"] == "yes")
                 for i in ids]
        fields[f] = kappa(pairs)
        for i in ids:
            if (prod[i][f]["value"] == "yes") != (dual[i][f]["value"] == "yes"):
                disagreements.append({
                    "id": i, "field": f, "A": prod[i][f]["value"],
                    "B": dual[i][f]["value"],
                    "evidence_A": (prod[i][f]["evidence"] or "")[:180],
                    "evidence_B": (dual[i][f]["evidence"] or "")[:180]})

    fields["affiliation_type"] = kappa(
        [(prod[i]["affiliation_type"], dual[i]["affiliation_type"]) for i in ids])
    fields["industry_involved"] = kappa(
        [(prod[i]["affiliation_type"] in ("industry", "mixed"),
          dual[i]["affiliation_type"] in ("industry", "mixed")) for i in ids])
    fields["primary_family"] = kappa(
        [(MODEL_TO_FAMILY.get(prod[i]["primary_method"], "other"),
          MODEL_TO_FAMILY.get(dual[i]["primary_method"], "other")) for i in ids])
    fields["primary_method"] = kappa(
        [(prod[i]["primary_method"], dual[i]["primary_method"]) for i in ids])
    fields["strongest_baseline_family"] = kappa(
        [(prod[i]["strongest_baseline_family"], dual[i]["strongest_baseline_family"])
         for i in ids])
    fields["benchmark_user"] = kappa(
        [(bool(prod[i]["recurring_benchmarks_used"]),
          bool(dual[i]["recurring_benchmarks_used"])) for i in ids])
    for f in ("affiliation_type", "primary_family"):
        for i in ids:
            a = prod[i][f] if f in prod[i] else MODEL_TO_FAMILY.get(prod[i]["primary_method"])
            b = dual[i][f] if f in dual[i] else MODEL_TO_FAMILY.get(dual[i]["primary_method"])
            if a != b:
                disagreements.append({"id": i, "field": f, "A": a, "B": b,
                                      "evidence_A": "", "evidence_B": ""})

    ks = [v["kappa"] for v in fields.values() if v and "kappa" in v]
    ks.sort()
    report = {
        "summary": {"n_papers": len(ids), "min_kappa": min(ks),
                    "median_kappa": ks[len(ks) // 2], "max_kappa": max(ks),
                    "fields_below_06": [f for f, v in fields.items()
                                        if v and v.get("kappa", 1) < 0.6]},
        "fields": fields,
        "disagreements": disagreements,
    }
    json.dump(report, open(f"{HERE}/kappa_report.json", "w"), indent=1)
    for f, v in sorted(fields.items(), key=lambda t: t[1]["kappa"] if t[1] else 0):
        print(f"{f:32s} kappa={v['kappa']:.2f}  agreement={v['agreement']:.2f}  n={v['n']}")
    print(f"\n{len(disagreements)} field-level disagreements across {len(ids)} papers")


if __name__ == "__main__":
    main()
