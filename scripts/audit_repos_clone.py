#!/usr/bin/env python3
"""Deep artifact audit via blobless git clones (no GitHub API rate limits).

For each live own-artifact URL from own_repo_liveness.json:
  git clone --filter=blob:none --no-checkout  (full history, no file contents)
then read: commit count, file listing, last-commit date, and selectively fetch
README / environment files. Emits raw signals to repo_audit_raw.json; the
ladder rung (dead / placeholder / code_only / runnable_looking / fully_specified)
is assigned downstream in derive_codes.py so criteria stay adjustable.

Usage: python3 audit_repos_clone.py <clone_dir>
"""
import json
import os
import re
import subprocess
import sys

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
CLONE_DIR = sys.argv[1]
OUT = os.path.join(HERE, "repo_audit_raw.json")

SOURCE_EXT = {".py", ".ipynb", ".r", ".R", ".jl", ".java", ".scala", ".cpp", ".cc",
              ".c", ".h", ".js", ".ts", ".go", ".rs", ".m", ".sh", ".sql", ".cu"}
ENV_NAMES = re.compile(
    r"(^|/)(requirements[^/]*\.txt|environment[^/]*\.ya?ml|setup\.py|setup\.cfg|"
    r"pyproject\.toml|Pipfile|poetry\.lock|conda[^/]*\.ya?ml|Dockerfile|docker-compose[^/]*\.ya?ml|"
    r"Makefile|renv\.lock|package\.json)$", re.I)
README_RE = re.compile(r"(^|/)readme[^/]*$", re.I)
DATA_EXT = {".csv", ".parquet", ".pkl", ".pickle", ".npz", ".json", ".jsonl",
            ".tsv", ".xlsx", ".h5", ".feather", ".zip", ".gz"}


def run(args, cwd=None, timeout=240):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                          timeout=timeout)


def audit_one(pid, url):
    rec = {"id": pid, "url": url}
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("://", 1)[-1])[:100]
    dest = os.path.join(CLONE_DIR, slug)
    if not os.path.isdir(os.path.join(dest, ".git")):
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
        clone_url = url if url.endswith(".git") else url
        args = ["git", "clone", "--filter=blob:none", "--no-checkout", "--quiet",
                clone_url, dest]
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=300,
                               env=env)
        except subprocess.TimeoutExpired:
            rec["status"] = "clone_timeout"
            return rec
        if r.returncode != 0:
            # some hosts (huggingface) reject --filter; retry shallow
            try:
                r = subprocess.run(["git", "clone", "--depth", "1", "--quiet",
                                    clone_url, dest],
                                   capture_output=True, text=True, timeout=300,
                                   env=env)
            except subprocess.TimeoutExpired:
                rec["status"] = "clone_timeout"
                return rec
            if r.returncode != 0:
                rec["status"] = "clone_failed"
                rec["stderr"] = r.stderr.strip()[-400:]
                return rec
            rec["shallow"] = True
    rec["status"] = "cloned"

    cc = run(["git", "rev-list", "--count", "HEAD"], cwd=dest)
    rec["commit_count"] = int(cc.stdout.strip()) if cc.returncode == 0 else None
    if rec.get("shallow"):
        rec["commit_count"] = None  # depth-1 clone: count meaningless

    lg = run(["git", "log", "-1", "--format=%cI"], cwd=dest)
    rec["last_commit"] = lg.stdout.strip() if lg.returncode == 0 else None

    ls = run(["git", "ls-tree", "-r", "HEAD", "--name-only"], cwd=dest)
    files = [f for f in ls.stdout.splitlines() if f.strip()][:5000]
    rec["n_files"] = len(files)
    exts = [os.path.splitext(f)[1] for f in files]
    rec["n_source_files"] = sum(1 for e in exts if e in SOURCE_EXT or e.lower() in
                                {x.lower() for x in SOURCE_EXT})
    rec["n_notebooks"] = sum(1 for e in exts if e.lower() == ".ipynb")
    rec["env_files"] = [f for f in files if ENV_NAMES.search(f)][:20]
    rec["data_files"] = [f for f in files
                         if os.path.splitext(f)[1].lower() in DATA_EXT][:30]
    rec["file_sample"] = files[:120]

    readmes = [f for f in files if README_RE.search(f)]
    rec["readme_files"] = readmes[:5]
    readme_text = ""
    for rf in readmes[:2]:
        # fetch just this blob
        run(["git", "checkout", "HEAD", "--", rf], cwd=dest)
        p = os.path.join(dest, rf)
        if os.path.exists(p):
            try:
                readme_text += open(p, encoding="utf-8",
                                    errors="replace").read()[:20000] + "\n"
            except OSError:
                pass
    rec["readme_text"] = readme_text
    rec["readme_len"] = len(readme_text)
    return rec


def main():
    os.makedirs(CLONE_DIR, exist_ok=True)
    live = json.load(open(os.path.join(HERE, "own_repo_liveness.json")))["live"]
    results = []
    for pid, url, _status in live:
        print(f"[{pid}] {url}", flush=True)
        try:
            results.append(audit_one(pid, url))
        except Exception as e:  # keep going; a broken repo is itself a datum
            results.append({"id": pid, "url": url, "status": "error",
                            "error": repr(e)[:300]})
    json.dump(results, open(OUT, "w"), indent=1)
    from collections import Counter
    print(Counter(r["status"] for r in results))
    print(f"wrote {OUT} ({len(results)} repos)")


if __name__ == "__main__":
    main()
