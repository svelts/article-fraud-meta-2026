#!/usr/bin/env python3
"""Extend the artifact audit to papers whose availability claim the URL
extractor missed (hosts outside its list: Zenodo DOIs, OSF, figshare,
HuggingFace, Colab, project pages).

The second-pass coder found these claims in the full text; here we resolve
each link, clone what can be cloned, and place it on the same ladder.

Usage: python3 audit_extra_artifacts.py <clone_dir>
"""
import json
import os
import re
import subprocess
import sys
import urllib.request

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
CLONE_DIR = sys.argv[1]
SCRATCH = os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
OUT = os.path.join(HERE, "repo_audit_extra.json")

URL_RE = re.compile(r"https?://[^\s,;)\"'\]<>]+")
CLAIM_RE = re.compile(
    r"(code|implementation|replication package|dataset|artifact|models?)[^.]{0,120}?"
    r"(available|released|released at|can be found|provide)[^.]{0,160}?"
    r"(https?://[^\s,;)\"'\]<>]+)", re.I)
CODE_HOST = re.compile(
    r"github\.com|gitlab|bitbucket|zenodo|doi\.org/10\.5281|huggingface\.co|osf\.io|"
    r"figshare|colab\.research|codeberg|gitee|sourceforge|kaggle\.com/(datasets|code)",
    re.I)


def find_claim_url(pid, evidence):
    """Prefer the URL in the coder's evidence quote; else scan the full text."""
    if evidence:
        m = URL_RE.search(evidence)
        if m and CODE_HOST.search(m.group(0)):
            return m.group(0).rstrip(".,;")
    for p in (f"{SCRATCH}/fulltext_txt/{pid}.txt", f"{SCRATCH}/pdf_fallback/{pid}.txt"):
        if os.path.exists(p):
            txt = open(p, encoding="utf-8", errors="replace").read()
            for m in CLAIM_RE.finditer(txt):
                u = m.group(3).rstrip(".,;")
                if CODE_HOST.search(u):
                    return u
    return None


def http_status(url):
    req = urllib.request.Request(url, method="GET",
                                 headers={"User-Agent": "artifact-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status, r.read(200000).decode("utf-8", "replace")
    except Exception as e:
        code = getattr(e, "code", None)
        return code or 0, ""


def main():
    merged = json.load(open(f"{HERE}/wave_a_merged.json"))
    # the base audit covers links the URL extractor found; this pass covers the
    # rest, so it keys off that list rather than the merged ladder (which the
    # previous run of this script already extended)
    liveness = json.load(open(f"{HERE}/own_repo_liveness.json"))
    covered = {pid for pid, _u, _s in liveness["live"] + liveness["dead"]}
    extra = [p for p, r in merged.items()
             if r.get("coded") and r["q_public_code"] == "yes" and p not in covered]
    out = {}
    for pid in sorted(extra):
        ev = merged[pid].get("q_public_code_ev")
        url = find_claim_url(pid, ev)
        rec = {"id": pid, "url": url, "evidence": (ev or "")[:200]}
        if not url:
            rec["status"] = "no_url_in_text"
            out[pid] = rec
            print(f"{pid}: no resolvable URL in claim")
            continue
        status, body = http_status(url)
        rec["http_status"] = status
        if "github.com" in url or "huggingface.co" in url:
            slug = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[-1])[:90]
            dest = os.path.join(CLONE_DIR, "extra_" + slug)
            if not os.path.isdir(os.path.join(dest, ".git")):
                subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                                "--quiet", url, dest],
                               capture_output=True, timeout=300,
                               env=dict(os.environ, GIT_TERMINAL_PROMPT="0",
                                        GIT_LFS_SKIP_SMUDGE="1"))
            if os.path.isdir(os.path.join(dest, ".git")):
                ls = subprocess.run(["git", "ls-tree", "-r", "HEAD", "--name-only"],
                                    cwd=dest, capture_output=True, text=True)
                files = [f for f in ls.stdout.splitlines() if f.strip()]
                rec["n_files"] = len(files)
                rec["n_source_files"] = sum(
                    1 for f in files if os.path.splitext(f)[1].lower() in
                    {".py", ".ipynb", ".r", ".jl", ".java", ".cpp", ".c", ".js", ".ts",
                     ".go", ".rs", ".sh", ".sql", ".cu", ".m"})
                rec["env_files"] = [f for f in files if re.search(
                    r"(^|/)(requirements[^/]*\.txt|environment[^/]*\.ya?ml|setup\.py|"
                    r"pyproject\.toml|Dockerfile|Makefile|package\.json)$", f, re.I)]
                rec["status"] = "cloned"
            else:
                rec["status"] = "clone_failed" if status not in (200, 302) else "live"
        else:
            # non-git host: resolution plus a crude emptiness check on the landing page
            # 2xx = the link resolves; these hosts render via JS, so the
            # contents cannot be inspected the way a clone can
            rec["status"] = "resolves_uninspectable" if 200 <= status < 300 else "dead"
            rec["body_len"] = len(body)
        out[pid] = rec
        print(f"{pid}: {url} -> {rec['status']} (HTTP {status})")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT} ({len(out)} papers)")


if __name__ == "__main__":
    main()
