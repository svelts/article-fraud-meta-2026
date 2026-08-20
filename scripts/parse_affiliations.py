#!/usr/bin/env python3
"""Mechanical affiliation extraction — an independent cross-check on the coders.

Reads the author block of each core paper's arXiv HTML (LaTeXML emits it as
<div class="ltx_authors">) and classifies the paper as academic / industry /
mixed / public_sector / unclear from institution strings and e-mail domains.
This never overrides the LLM coder; derive_codes.py flags disagreements.

Usage: python3 parse_affiliations.py <scratchpad_dir>
"""
import json
import os
import re
import sys

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
OUT = os.path.join(HERE, "affiliations_mechanical.json")

ACADEMIC = re.compile(
    r"\buniversit|\bunivers[ai]|\buniv\.|\bcollege\b|\bpolytechnic|\bpolitec|"
    r"institute of technology|\bschool of (computing|engineering|business|management|"
    r"information|data)|academy of sciences|\bcnrs\b|max planck|\bETH\b|\bEPFL\b|"
    r"\bIIT\b|\bIIIT\b|\bNIT\b|research institute|\bfaculty of\b|\bdepartment of\b|"
    r"\bdept\.|\blaborator(y|ies)\b|\binstitut\b|\bacadem(y|ia)\b|\bhochschule\b|"
    r"\buniversidad|\buniversidade|\bуниверситет", re.I)
INDUSTRY = re.compile(
    r"\binc\.|\bltd\.?\b|\bllc\b|\bgmbh\b|\bcorp\.?\b|\bcorporation\b|\bco\.,? ?ltd|"
    r"\bs\.?a\.?s\b|\bplc\b|\bb\.?v\.?\b|"
    r"amazon|google|deepmind|microsoft|meta platforms|tencent|wechat|weixin|alibaba|"
    r"ant group|baidu|bytedance|jd\.com|meituan|\brevolut\b|booking\.com|paypal|stripe|"
    r"visa\b|mastercard|american express|\bnvidia\b|\bibm\b|huawei|samsung|grab\b|"
    r"capital one|\bjpmorgan|goldman sachs|morgan stanley|wells fargo|citigroup|"
    r"\bhsbc\b|barclays|santander|\bbbva\b|\bING Bank\b|rabobank|deutsche bank|unicredit|"
    r"feedzai|featurespace|nice actimize|\bsas institute|fico\b|experian|equifax|"
    r"transunion|\bnubank|\bstone\b|\buveye\b|sherpa\.ai|\bworldline\b|\bklarna\b", re.I)
PUBLIC = re.compile(
    r"\bministry\b|\bcentral bank\b|federal reserve|\bnational bank of\b|"
    r"securities (and exchange|regulatory) commission|\bfinancial (conduct|intelligence) "
    r"(authority|unit)\b|\bausTRAC\b|\bfincen\b|\birs\b|\bhm revenue|\btreasury\b|"
    r"\beuropean commission\b|\bunited nations\b|\bworld bank\b|\bagency\b|"
    r"\bauthority\b|\bregulator", re.I)

ACAD_DOMAIN = re.compile(r"\.(edu|edu\.[a-z]{2}|ac\.[a-z]{2})$|"
                         r"(uni|univ)[a-z-]*\.[a-z]{2,3}$", re.I)
GOV_DOMAIN = re.compile(r"\.gov(\.[a-z]{2})?$|\.gouv\.|\.int$", re.I)
FREEMAIL = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "yahoo.com",
            "163.com", "qq.com", "126.com", "protonmail.com", "icloud.com", "mail.ru"}


def author_block(raw):
    m = re.search(r'<div class="ltx_authors">(.*?)</div>\s*</div>', raw, re.S)
    if not m:
        m = re.search(r'<div class="ltx_authors">(.{0,6000})', raw, re.S)
    if not m:
        return ""
    txt = re.sub(r"<[^>]+>", " ", m.group(1))
    txt = re.sub(r"&[a-z]+;|&#\d+;", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # the fallback capture can run past the author block into the abstract
    return re.split(r"\bAbstract\b", txt)[0]


def classify(block):
    emails = re.findall(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", block)
    emails += re.findall(r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", block)
    domains = sorted({d.lower().rstrip(".,;") for d in emails})
    sig = set()
    if ACADEMIC.search(block):
        sig.add("academic")
    if INDUSTRY.search(block):
        sig.add("industry")
    if PUBLIC.search(block):
        sig.add("public_sector")
    for d in domains:
        if d in FREEMAIL:
            continue
        if ACAD_DOMAIN.search(d):
            sig.add("academic")
        elif GOV_DOMAIN.search(d):
            sig.add("public_sector")
        elif INDUSTRY.search(d):
            sig.add("industry")
    if "academic" in sig and "industry" in sig:
        verdict = "mixed"
    elif "industry" in sig:
        verdict = "industry"
    elif "academic" in sig:
        verdict = "academic"
    elif "public_sector" in sig:
        verdict = "public_sector"
    else:
        verdict = "unclear"
    return verdict, domains, sorted(sig)


def main():
    classified = json.load(open(os.path.join(HERE, "classified_all.json")))
    core = [r["id"] for r in classified if r["relevance"] == "core"]
    out = {}
    for pid in core:
        p = os.path.join(SCRATCH, "fulltext", pid + ".html")
        if not os.path.exists(p):
            out[pid] = {"verdict": "no_html", "domains": [], "signals": [],
                        "block": ""}
            continue
        block = author_block(open(p, encoding="utf-8", errors="replace").read())
        verdict, domains, sig = classify(block)
        out[pid] = {"verdict": verdict, "domains": domains, "signals": sig,
                    "block": block[:600]}
    json.dump(out, open(OUT, "w"), indent=1)
    from collections import Counter
    print(Counter(v["verdict"] for v in out.values()))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
