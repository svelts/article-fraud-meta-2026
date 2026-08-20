#!/usr/bin/env python3
"""Merge the corpus-wide delta re-extraction (mentor round) into deltas_v2.json.

The first extraction wave sampled papers by their engagement with five recurring
public benchmarks and then took comparisons from whatever dataset each paper
used, which mixes the sampling frame with the analysis population. This script
merges those already-verified records with a second wave run over every
remaining evaluating paper, so the population is "papers that evaluate", not
"papers that mention a benchmark".

Records from the first wave are carried through unchanged; only new ones are
verified here, with the same rule: a score that cannot be found verbatim in the
text the coder read is quarantined and never reaches the analysis.

Usage: python3 derive_deltas_v2.py <workflow_transcript_dir>
Reads:  deltas_verified.json, wave_a_merged.json, .cache/{fulltext_txt,pdf_fallback}
Writes: deltas_v2.json, deltas_v2_dual.json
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
CACHE = os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
WF = sys.argv[1]

ID_RE = re.compile(r"Paper arXiv id: (\d{4}\.\d{4,5})")
DUAL_MARK = "independent second extraction"


def read_text(pid):
    """The exact text the extraction agent read, for score verification."""
    for p in (os.path.join(CACHE, "fulltext_txt", pid + ".txt"),
              os.path.join(CACHE, "pdf_fallback", pid + ".txt")):
        if os.path.exists(p):
            return open(p, encoding="utf-8", errors="replace").read()
    return ""


def score_variants(x):
    """Plausible printed forms of an extracted number (as in derive_codes.py)."""
    if x is None:
        return []
    v = {repr(x), str(x)}
    for prec in (0, 1, 2, 3, 4, 5):
        v.add(f"{x:.{prec}f}")
    v |= {s.lstrip("0") for s in list(v) if s.startswith("0.")}
    v |= {s.rstrip("0").rstrip(".") for s in list(v) if "." in s}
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


def agent_index(wf):
    """agentId -> (paper id, is_dual), recovered from each agent's own prompt."""
    out = {}
    for fn in os.listdir(wf):
        if not fn.startswith("agent-") or not fn.endswith(".jsonl"):
            continue
        aid = fn[len("agent-"):-len(".jsonl")]
        head = open(os.path.join(wf, fn), encoding="utf-8",
                    errors="replace").read(12000)
        m = ID_RE.search(head)
        if m:
            out[aid] = (m.group(1), DUAL_MARK in head)
    return out


def main():
    idx = agent_index(WF)
    results = {}
    for line in open(os.path.join(WF, "journal.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if d.get("type") == "result" and d.get("agentId") in idx:
            results[d["agentId"]] = d["result"]

    merged = json.load(open(f"{HERE}/wave_a_merged.json"))
    no_model = {pid for pid, r in merged.items()
                if r.get("primary_method") == "not_applicable"}
    old = json.load(open(f"{HERE}/deltas_verified.json"))

    records = [dict(r, wave="benchmark_frame") for r in old["records"]]
    no_records = {pid: v for pid, v in old["no_records"].items()}
    notes = dict(old.get("notes") or {})
    dual = defaultdict(dict)
    stats = Counter()

    for aid, res in sorted(results.items()):
        pid, is_dual = idx[aid]
        if is_dual:
            dual[pid]["b"] = res
            continue
        dual[pid]["a"] = res
        text = read_text(pid)
        if not res.get("records"):
            no_records[pid] = res.get("no_records_reason") or "other"
            if res.get("notes"):
                notes[pid] = res["notes"]
            stats["papers_no_records"] += 1
            continue
        stats["papers_with_records"] += 1
        for r in res["records"]:
            r = dict(r, id=pid, wave="corpus_wide")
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
            r["excluded_reason"] = ("paper proposes no model of its own"
                                    if pid in no_model else None)
            r["usable"] = bool(
                not r["quarantined"] and r["proposed_score"] is not None
                and r["own_run"] == "yes" and r["confidence"] in ("high", "medium")
                and r["excluded_reason"] is None)
            stats["quarantined" if r["quarantined"] else "verified"] += 1
            stats["usable"] += bool(r["usable"])
            records.append(r)

    # ---- dual-extraction agreement on the reliability sample
    # Records are paired on the named dataset, not the coarse enum: a paper with
    # three public datasets produces three records all coded "other_public", and
    # pairing on the enum would compare a coder's dataset A against the other's
    # dataset B and score it as a disagreement. Two rates are reported: exact
    # agreement on both scores, and agreement on the sign of the comparison,
    # which is what the primary statistic (win/loss) actually rests on.
    def toks(r):
        s = (r.get("dataset_name") or r["dataset"]).lower()
        return set(re.findall(r"[a-z0-9]+", s)) - {"dataset", "data", "the", "of"}

    def pair_records(ra, rb):
        """Greedy within-metric pairing on dataset-name overlap.

        Coders write the dataset name freely ("DataCo" vs "DataCo Smart Supply
        Chain Dataset"), and a multi-dataset paper produces several records all
        carrying the same coarse enum, so neither field alone identifies a row.
        """
        out = []
        for met in {r["metric"] for r in ra} & {r["metric"] for r in rb}:
            A = [r for r in ra if r["metric"] == met]
            B = [r for r in rb if r["metric"] == met]
            used = set()
            for x in A:
                tx = toks(x)
                best, score = None, -1.0
                for j, y in enumerate(B):
                    if j in used:
                        continue
                    ty = toks(y)
                    s = len(tx & ty) / max(1, len(tx | ty))
                    if len(A) == 1 and len(B) == 1:
                        s = max(s, 0.01)
                    if s > score:
                        best, score = j, s
                if best is not None and score > 0:
                    used.add(best)
                    out.append((x, B[best]))
        return out

    def nrm(v):
        return None if v is None else (v / 100.0 if v > 1.5 else v)

    agree = {"papers": 0, "pairs_compared": 0, "pairs_agreeing": 0,
             "sign_compared": 0, "sign_agreeing": 0,
             "disagreements": [], "no_records_agreement": [0, 0]}
    for pid, pair in sorted(dual.items()):
        if "b" not in pair or "a" not in pair:
            continue
        agree["papers"] += 1
        a, b = pair["a"], pair["b"]
        if not a["records"] or not b["records"]:
            agree["no_records_agreement"][1] += 1
            agree["no_records_agreement"][0] += bool(a["records"]) == bool(b["records"])
            continue
        for r, o in pair_records(a["records"], b["records"]):
            agree["pairs_compared"] += 1

            def close(x, y):
                x, y = nrm(x), nrm(y)
                if x is None or y is None:
                    return x is None and y is None
                return abs(x - y) < 0.005
            ok = close(r["proposed_score"], o["proposed_score"]) and \
                close(r["best_classical_score"], o["best_classical_score"])
            agree["pairs_agreeing"] += ok
            da = (nrm(r["proposed_score"]), nrm(r["best_classical_score"]))
            db = (nrm(o["proposed_score"]), nrm(o["best_classical_score"]))
            if None not in da and None not in db:
                agree["sign_compared"] += 1
                agree["sign_agreeing"] += ((da[0] > da[1]) == (db[0] > db[1]))
            if not ok:
                agree["disagreements"].append({
                    "id": pid, "dataset": r.get("dataset_name") or r["dataset"],
                    "metric": r["metric"],
                    "a": [r["proposed_score"], r["best_classical_score"],
                          r.get("proposed_name"), r.get("best_classical_name")],
                    "b": [o["proposed_score"], o["best_classical_score"],
                          o.get("proposed_name"), o.get("best_classical_name")]})
    agree["rate"] = (round(agree["pairs_agreeing"] / agree["pairs_compared"], 3)
                     if agree["pairs_compared"] else None)
    agree["sign_rate"] = (round(agree["sign_agreeing"] / agree["sign_compared"], 3)
                          if agree["sign_compared"] else None)

    out = {"records": records, "no_records": no_records, "notes": notes,
           "wave_stats": dict(stats), "dual_agreement": agree}
    json.dump(out, open(f"{HERE}/deltas_v2.json", "w"), indent=1)
    json.dump({k: v for k, v in dual.items() if "b" in v},
              open(f"{HERE}/deltas_v2_dual.json", "w"), indent=1)
    print(json.dumps({"records": len(records),
                      "papers": len({r['id'] for r in records}) + len(no_records),
                      "no_records": len(no_records),
                      "wave_stats": dict(stats),
                      "dual": {k: v for k, v in agree.items()
                               if k != "disagreements"}}, indent=1))


if __name__ == "__main__":
    main()
