#!/usr/bin/env python3
"""Extract code-repo links, dataset mentions, availability phrases from fetched arXiv HTML (fast)."""
import html as htmllib
import json
import os
import re

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
CACHE = os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
FT = os.path.join(CACHE, "fulltext")

URL_RE = re.compile(
    r'https?://(?:www\.)?(github\.com|gitlab\.com|bitbucket\.org|zenodo\.org|huggingface\.co|figshare\.com|kaggle\.com|osf\.io|paperswithcode\.com|anonymous\.4open\.science|gitee\.com|codeberg\.org|sourceforge\.net)/[^\s"\'<>\)\]\},;]+',
    re.I,
)
TAG_RE = re.compile(r"<[^>]+>")

DATASETS = {
    "IEEE-CIS": r"ieee[\s-]?cis|vesta corporation",
    "PaySim": r"paysim",
    "Elliptic": r"elliptic(?![- ]curve)",
    "ULB-CreditCard": r"european cardholders|creditcardfraud\b|mlg-ulb|\bulb\b",
    "Sparkov": r"sparkov",
    "S-FFSD": r"s-?ffsd",
    "AMLSim/IBM-AML": r"amlsim|ibm aml|ibm anti-money|ibm transaction",
    "SAML-D": r"saml-?d",
    "YelpChi": r"yelpchi|yelp-?chi",
    "Amazon-fraud": r"amazon fraud|amazon dataset|amazon review",
    "T-Finance": r"t-finance",
    "DGraph": r"dgraph",
    "BankSim": r"banksim",
    "Etherscan/XBlock": r"etherscan|xblock",
    "EBES": r"\bebes\b",
    "Kaggle-mention": r"kaggle",
    "FantasyID": r"fantasyid",
    "TeleGuard": r"teleguard",
    "Sichuan-telecom": r"sichuan",
}
DS_COMPILED = {k: re.compile(v) for k, v in DATASETS.items()}

AVAIL_KEY = re.compile(
    r"(code (?:is |are |will be |can be )?(?:publicly )?(?:available|released|found|accessed)|"
    r"open[- ]sourc\w*|we release|will be released|upon publication|"
    r"publicly available|available at http|supplementary material|reproducib\w*)",
    re.I,
)

out = {}
for fn in sorted(os.listdir(FT)):
    if not fn.endswith(".html"):
        continue
    pid = fn[:-5]
    raw = open(os.path.join(FT, fn), encoding="utf-8", errors="replace").read()
    urls = []
    for m in URL_RE.finditer(raw):
        u = m.group(0).rstrip(".,;:'\"”’")
        s = max(0, m.start() - 300)
        ctx = TAG_RE.sub(" ", raw[s : m.end() + 300])
        ctx = " ".join(htmllib.unescape(ctx).split())
        urls.append({"url": u, "pos_frac": round(m.start() / max(1, len(raw)), 2), "ctx": ctx[:350]})
    # visible text: crude but fast tag strip (scripts leave js noise; acceptable for keyword counts)
    text = TAG_RE.sub(" ", raw)
    text = " ".join(htmllib.unescape(text).split())
    low = text.lower()
    ds_hits = {}
    for name, pat in DS_COMPILED.items():
        n = len(pat.findall(low))
        if n:
            ds_hits[name] = n
    phrases = []
    for m in AVAIL_KEY.finditer(text):
        s = max(0, m.start() - 150)
        phrases.append(" ".join(text[s : m.end() + 150].split())[:300])
        if len(phrases) >= 10:
            break
    out[pid] = {"urls": urls, "dataset_hits": ds_hits, "availability_phrases": phrases, "text_len": len(text)}

json.dump(out, open(os.path.join(HERE, "fulltext_scan.json"), "w"), indent=1)
print(f"scanned {len(out)} papers")
