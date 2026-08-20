#!/usr/bin/env python3
"""Verify that extracted code-repo URLs actually resolve. Writes repo_status.json."""
import json
import os
import re
import subprocess
import time

SCRATCH = os.path.dirname(os.path.abspath(__file__))
scan = json.load(open(os.path.join(SCRATCH, "fulltext_scan.json")))

def normalize(u):
    u = re.sub(r"[#?].*$", "", u)
    u = u.rstrip("/").removesuffix(".git")
    m = re.match(r"https?://(?:www\.)?(github\.com|gitlab\.com|bitbucket\.org)/([^/]+)/([^/]+)", u, re.I)
    if m:
        return f"https://{m.group(1).lower()}/{m.group(2)}/{m.group(3)}"
    m = re.match(r"https?://(?:www\.)?(github\.com|gitlab\.com)/([^/]+)$", u, re.I)  # org-only link
    if m:
        return f"https://{m.group(1).lower()}/{m.group(2)}"
    m = re.match(r"https?://(?:www\.)?(zenodo\.org|huggingface\.co|figshare\.com|kaggle\.com|osf\.io)/(.+)", u, re.I)
    if m:
        return f"https://{m.group(1).lower()}/{m.group(2)}"
    return u

repo_papers = {}
for pid, rec in scan.items():
    for uo in rec["urls"]:
        nu = normalize(uo["url"])
        repo_papers.setdefault(nu, set()).add(pid)

status = {}
for i, url in enumerate(sorted(repo_papers)):
    code = subprocess.run(
        ["curl", "-sL", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "30",
         "-A", "Mozilla/5.0 (research reproducibility check)", url],
        capture_output=True, text=True,
    ).stdout.strip()
    status[url] = {"http": code, "papers": sorted(repo_papers[url])}
    print(f"[{i+1}/{len(repo_papers)}] {code} {url}", flush=True)
    time.sleep(1.2)

json.dump(status, open(os.path.join(SCRATCH, "repo_status.json"), "w"), indent=1)
print(f"checked {len(status)} unique urls")
