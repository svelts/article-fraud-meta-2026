#!/usr/bin/env python3
"""Sweep arXiv API for 2026 fraud/AML/fincrime ML papers."""
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    'all:"fraud detection"',
    'all:"payment fraud"',
    'all:"credit card fraud"',
    'all:"transaction fraud"',
    'all:"money laundering"',
    'all:"anti-money laundering"',
    'all:"financial fraud"',
    'all:"fraudulent transactions"',
    'all:"scam detection"',
    'all:"phishing detection" AND all:financial',
    'all:"identity fraud"',
    'all:"blockchain fraud"',
    'all:"Ponzi"',
    'all:"account takeover"',
    'all:"insurance fraud"',
    'all:"e-commerce fraud"',
    'all:fraud AND all:"large language model"',
    'all:fraud AND all:"graph neural network"',
]

def fetch(query, start=0, max_results=100):
    url = (
        "http://export.arxiv.org/api/query?search_query="
        + urllib.parse.quote(query)
        + f"&start={start}&max_results={max_results}"
        + "&sortBy=submittedDate&sortOrder=descending"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "fraud-survey-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.findall("a:entry", NS):
        eid = e.findtext("a:id", "", NS)
        arxiv_id = eid.rsplit("/", 1)[-1]
        published = e.findtext("a:published", "", NS)  # v1 date
        title = " ".join(e.findtext("a:title", "", NS).split())
        summary = " ".join(e.findtext("a:summary", "", NS).split())
        authors = [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)]
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        out.append({
            "id": arxiv_id,
            "published": published,
            "title": title,
            "authors": authors,
            "categories": cats,
            "abstract": summary,
        })
    return out

def main():
    seen = {}
    for q in QUERIES:
        # page through until we drop below 2026-01-01 (results sorted by date desc)
        start = 0
        while start < 900:
            try:
                entries = parse(fetch(q, start=start))
            except Exception as ex:
                print(f"[warn] {q!r} start={start}: {ex}", file=sys.stderr)
                time.sleep(5)
                break
            if not entries:
                break
            for ent in entries:
                if ent["published"] >= "2025-08-01" and ent["published"] <= "2026-08-19T23:59:59Z":
                    base = ent["id"].split("v")[0]
                    if base not in seen:
                        ent["matched_queries"] = [q]
                        seen[base] = ent
                    else:
                        if q not in seen[base]["matched_queries"]:
                            seen[base]["matched_queries"].append(q)
            oldest = entries[-1]["published"]
            print(f"query={q!r} start={start} got={len(entries)} oldest={oldest}", file=sys.stderr)
            if oldest < "2025-08-01":
                break
            start += 100
            time.sleep(3)  # arXiv API politeness
        time.sleep(3)
    results = sorted(seen.values(), key=lambda x: x["published"])
    print(json.dumps(results, indent=1))
    print(f"TOTAL unique papers in window: {len(results)}", file=sys.stderr)

if __name__ == "__main__":
    main()
