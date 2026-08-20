#!/usr/bin/env python3
"""Fetch arXiv HTML full text for all sweep papers (resumable)."""
import json
import os
import time
import urllib.request

SCRATCH = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRATCH, "fulltext")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(SCRATCH, "fetch_log.jsonl")

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "fraud-survey-research/0.1 (mailto:svelts@gmail.com)"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.status, r.read()

data = json.load(open(os.path.join(SCRATCH, "arxiv_2026_fraud.json")))
done = set()
if os.path.exists(LOG):
    for line in open(LOG):
        try:
            done.add(json.loads(line)["id"])
        except Exception:
            pass

log = open(LOG, "a")
for i, d in enumerate(data):
    vid = d["id"]
    base = vid.split("v")[0]
    if base in done:
        continue
    dest = os.path.join(OUT, base + ".html")
    rec = {"id": base, "vid": vid, "status": "miss"}
    for url in (f"https://arxiv.org/html/{vid}", f"https://arxiv.org/html/{base}"):
        try:
            status, body = get(url)
            if status == 200 and len(body) > 5000:
                open(dest, "wb").write(body)
                rec["status"] = "ok"
                rec["bytes"] = len(body)
                rec["url"] = url
                break
        except Exception as ex:
            rec["err"] = str(ex)[:120]
        time.sleep(1.5)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(f"[{i+1}/{len(data)}] {base} {rec['status']}", flush=True)
    time.sleep(2.5)
print("DONE")
