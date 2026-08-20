#!/usr/bin/env python3
"""Pick the Wave A reliability sample: 40 papers, stratified, deterministic.

Strata (in priority order, no double counting):
  1. every paper coded industry or mixed        (drives H2 on a small cell)
  2. every paper whose deployment code changed against the abstract-level pass
  3. >= 8 papers read from PDF rather than HTML  (the harder read)
  4. >= 8 papers coded before the model switch   (covers the coder-model boundary)
  5. random fill to 40, seeded

Prints the roster as JSON for the dual-coding workflow.
"""
import json
import os
import random

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
SCRATCH = os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
TARGET = 40
SEED = 20260819

merged = json.load(open(f"{HERE}/wave_a_merged.json"))
roster = {e["id"]: e for e in json.load(open(f"{SCRATCH}/roster_waveA.json"))}
coded = {k: v for k, v in merged.items() if v.get("coded")}

flags = json.load(open(f"{HERE}/flags_report.json"))
flagged = {f["id"] for f in flags if f["field"] != "uncertain"}

sel, why = [], {}
rng = random.Random(SEED)


def take(pid, reason):
    if pid not in why:
        why[pid] = reason
        sel.append(pid)


def stratum(pool, n, reason):
    """Fill a quota from a pool, counting papers already selected for it."""
    have = sum(1 for p in sel if p in pool)
    cand = [p for p in sorted(pool) if p not in why]
    rng.shuffle(cand)
    for pid in cand[:max(0, n - have)]:
        take(pid, reason)


# every paper whose deployment coding moved against the abstract-level pass:
# this cell feeds the abstract and H2, so it is checked exhaustively
deploy_changed = {p for p, r in coded.items()
                  if (r["q_deployment"] == "yes") !=
                  (r["deployment_abstract"] in ("production", "pilot"))}
for pid in sorted(deploy_changed):
    take(pid, "deployment code changed")

stratum({p for p in coded if roster[p]["read_source"] != "html"}, 8, "pdf read")
stratum({p for p in coded if coded[p]["coder_model"] == "fable5"}, 8, "pre-switch coder")
stratum({p for p in coded if coded[p]["industry_involved"]}, 8, "industry-involved")
stratum(flagged & set(coded), 8, "cross-check flagged")

rest = [p for p in sorted(coded) if p not in why]
rng.shuffle(rest)
for pid in rest:
    if len(sel) >= TARGET:
        break
    take(pid, "random fill")

sel = sel[:TARGET]
out = [[p, roster[p]["read_source"]] for p in sel]
json.dump({"sample": out, "reasons": {p: why[p] for p in sel}},
          open(f"{HERE}/dual_sample.json", "w"), indent=1)
from collections import Counter
print(Counter(why[p] for p in sel))
print("pdf reads:", sum(1 for p in sel if roster[p]["read_source"] != "html"),
      "| pre-switch:", sum(1 for p in sel if coded[p]["coder_model"] == "fable5"))
print(json.dumps(out, separators=(",", ":")))
