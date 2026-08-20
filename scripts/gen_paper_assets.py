#!/usr/bin/env python3
"""Generate references.bib and appendix tables for the paper from sweep + classification data.

Reads:  arxiv-2025-2026-sweep.json, classified_all.json, code_release_core.json,
        own_repo_liveness.json, repo_substance.json
Writes: ../paper/references.bib, ../paper/table_core.tex, ../paper/table_artifacts.tex
"""
import json
import os
import re

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
PAPER = os.path.join(HERE, "..", "paper")

sweep = json.load(open(next(p for p in (os.path.join(HERE, "arxiv-2025-2026-sweep.json"),
                                  os.path.join(HERE, "..", "arxiv-2025-2026-sweep.json"))
                        if os.path.exists(p))))
allc = json.load(open(os.path.join(HERE, "classified_all.json")))
meta = {d["id"].split("v")[0]: d for d in sweep}
core = sorted([c for c in allc if c["relevance"] == "core"], key=lambda c: c["published"])

def key(pid):
    return "a" + pid.replace(".", "")

def esc(s):
    s = s.replace("\\", "")
    for ch in "&%$#_":
        s = s.replace(ch, "\\" + ch)
    s = s.replace("^", "\\textasciicircum{}")
    s = s.replace("~", "\\textasciitilde{}")
    return s

# ---------------- references.bib ----------------
lines = ["% Auto-generated from arXiv metadata by gen_paper_assets.py. Do not edit by hand.\n"]
for pid, d in sorted(meta.items()):
    authors = " and ".join(d["authors"]) if d["authors"] else "Unknown"
    # The cited preprint's own year, not the year this study was written: ids
    # 2508-2512 are 2025 and had all been stamped 2026. Taken from the arXiv id
    # rather than from d["published"], so that the year always agrees with the
    # identifier printed beside it; the two differ for one paper in the corpus,
    # announced two months after its v1 (the analysis keeps using published).
    year = "20" + pid[:2]
    month = int(d["published"][5:7])
    lines.append(
        f"@article{{{key(pid)},\n"
        f"  title   = {{{{{esc(d['title'])}}}}},\n"
        f"  author  = {{{esc(authors)}}},\n"
        f"  journal = {{arXiv preprint arXiv:{pid}}},\n"
        f"  year    = {{{year}}},\n"
        f"}}\n"
    )

EXTERNAL = r"""
@article{weber2019elliptic,
  title   = {{Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics}},
  author  = {Weber, Mark and Domeniconi, Giacomo and Chen, Jie and Weidele, Daniel Karl I. and Bellei, Claudio and Robinson, Tom and Leiserson, Charles E.},
  journal = {arXiv preprint arXiv:1908.02591},
  year    = {2019},
}
@inproceedings{dalpozzolo2015calibrating,
  title     = {{Calibrating Probability with Undersampling for Unbalanced Classification}},
  author    = {Dal Pozzolo, Andrea and Caelen, Olivier and Johnson, Reid A. and Bontempi, Gianluca},
  booktitle = {IEEE Symposium Series on Computational Intelligence},
  year      = {2015},
}
@inproceedings{lopezrojas2016paysim,
  title     = {{PaySim: A Financial Mobile Money Simulator for Fraud Detection}},
  author    = {Lopez-Rojas, Edgar Alonso and Elmir, Ahmad and Axelsson, Stefan},
  booktitle = {28th European Modeling and Simulation Symposium},
  year      = {2016},
}
@article{hollmann2025tabpfn,
  title   = {{Accurate Predictions on Small Data with a Tabular Foundation Model}},
  author  = {Hollmann, Noah and M{\"u}ller, Samuel and Purucker, Lennart and Krishnakumar, Arjun and K{\"o}rfer, Max and Hoo, Shi Bin and Schirrmeister, Robin Tibor and Hutter, Frank},
  journal = {Nature},
  volume  = {637},
  pages   = {319--326},
  year    = {2025},
}
@article{korshunov2025fantasyid,
  title   = {{FantasyID: A Dataset for Detecting Digital Manipulations of ID-Documents}},
  author  = {Korshunov, Pavel and Mohammadi, Amir and Vidit, Vidit and Ecabert, Christophe and Marcel, S{\'e}bastien},
  journal = {arXiv preprint arXiv:2507.20808},
  year    = {2025},
}
@article{page2021prisma,
  title   = {{The PRISMA 2020 Statement: An Updated Guideline for Reporting Systematic Reviews}},
  author  = {Page, Matthew J. and McKenzie, Joanne E. and Bossuyt, Patrick M. and others},
  journal = {BMJ},
  volume  = {372},
  year    = {2021},
}
"""
lines.append(EXTERNAL)
open(os.path.join(PAPER, "references.bib"), "w").write("\n".join(lines))

# ---------------- appendix longtable: all core papers ----------------
DOM = {"payments_card": "Pay", "banking_transactions": "Bank", "aml_mules": "AML",
       "crypto_web3": "Crypto", "identity_kyc": "ID", "scams_social_engineering": "Scam",
       "ecommerce_platform_abuse": "Ecom", "insurance": "Ins", "telecom": "Tel",
       "market_accounting_fraud": "Mkt", "cross_domain_general": "Gen", "not_applicable": "--"}
METH = {"gnn_graph": "GNN", "llm_agents": "LLM", "sequence_models": "Seq",
        "tabular_classical": "Tab", "anomaly_unsupervised": "AD", "federated_privacy": "Fed",
        "quantum": "Qnt", "vision_audio_multimodal": "Vis", "synthetic_data_gen": "SynG",
        "reinforcement_learning": "RL", "theory_stats": "Thr", "human_process_governance": "Gov",
        "other": "Oth"}
CONTRIB = {"new_method": "method", "benchmark_or_dataset": "benchmark",
           "evaluation_or_critique": "evaluation", "system_deployment": "system",
           "survey": "survey", "theory": "theory", "application_report": "application"}
DATA = {"public_datasets": "P", "proprietary_industry": "I", "synthetic_generated": "S",
        "public_blockchain": "B", "human_subjects_survey": "H", "none_theoretical": "--"}
DEP = {"production": "prod", "pilot": "pilot", "offline_only": "", "none_stated": ""}

rows = []
for c in core:
    title = esc(meta[c["id"]]["title"])
    if len(title) > 86:
        title = title[:83] + "\\ldots"
    dom = "/".join(DOM[d] for d in c["fraud_domain"])
    mth = "/".join(METH[m] for m in c["method_family"])
    dat = "/".join(DATA[d] for d in c["data_types"]) if c["data_types"] else "?"
    dep = DEP[c["deployment_evidence"]]
    rows.append(f"\\citet{{{key(c['id'])}}} & {title} & {dom} & {mth} & {CONTRIB[c['contribution_type']]} & {dat} & {dep} \\\\")

table = (
    "% Auto-generated by gen_paper_assets.py. Do not edit by hand.\n"
    "{\\footnotesize\n"
    "\\setlength{\\tabcolsep}{3.5pt}\n"
    "\\begin{longtable}{@{}p{2.05cm}p{6.25cm}p{1.7cm}p{1.55cm}p{1.55cm}p{0.8cm}p{0.7cm}@{}}\n"
    "\\caption{All 204 core papers, in submission order. Domain: Pay=payments/cards, Bank=banking, AML=AML/mules, Crypto=crypto/web3, ID=identity/KYC, Scam=scams/social engineering, Ecom=e-commerce/platform, Ins=insurance, Tel=telecom, Mkt=market/accounting, Gen=cross-domain. Method: GNN=graph, LLM=LLM/agents, Seq=sequence, Tab=classical tabular, AD=unsupervised anomaly, Fed=federated/privacy, Qnt=quantum, Vis=vision/audio, SynG=synthetic-data generation, RL=reinforcement learning, Thr=theory, Gov=human/process. Data: P=public, I=proprietary industry, S=synthetic, B=public blockchain, H=human subjects. Deploy: stated production/pilot evidence.}\\label{tab:core}\\\\\n"
    "\\toprule\n"
    "Paper & Title & Domain & Method & Contribution & Data & Deploy \\\\\n"
    "\\midrule\n\\endfirsthead\n"
    "\\toprule\nPaper & Title & Domain & Method & Contribution & Data & Deploy \\\\\n\\midrule\n\\endhead\n"
    "\\midrule\\multicolumn{7}{r}{\\emph{continued on next page}}\\\\\n\\endfoot\n"
    "\\bottomrule\n\\endlastfoot\n"
    + "\n".join(rows)
    + "\n\\end{longtable}\n}\n"
)
open(os.path.join(PAPER, "table_core.tex"), "w").write(table)

# ---------------- artifact audit table ----------------
own = json.load(open(os.path.join(HERE, "code_release_core.json")))["own"]
own_ids = [x[0] for x in own] + ["2607.17353"]
own_urls = {x[0]: x[1] for x in own}
own_urls["2607.17353"] = "https://github.com/cemtopcuoglu/genai_scam_detection"
own_ids = [i for i in dict.fromkeys(own_ids) if i != "2604.23494"]  # dataset pointer, not own release
dead = {"2604.14235", "2604.22096", "2606.08146", "2607.19259"}
anon_expired = {"2601.01392", "2601.13581", "2602.15773", "2605.01207", "2606.16659", "2608.15177", "2509.03860", "2512.06555"}
substance = json.load(open(os.path.join(HERE, "repo_substance.json")))

arows = []
for pid in sorted(own_ids):
    url = own_urls[pid].replace("https://", "").replace("http://", "")
    url = re.sub(r"\.git$", "", url)
    if pid in dead:
        status = "dead (404)"
    elif pid in anon_expired:
        status = "expired anon.\\ mirror"
    else:
        s = substance.get(pid, {})
        kb = s.get("size_kb")
        if kb is None:
            status = "live"
        elif kb <= 8:
            status = f"empty ({kb}\\,KB)"
        else:
            status = f"live ({kb//1024}\\,MB)" if kb >= 1024 else f"live ({kb}\\,KB)"
    arows.append(f"\\citet{{{key(pid)}}} & \\path{{{url}}} & {status} \\\\")

atable = (
    "% Auto-generated by gen_paper_assets.py. Do not edit by hand.\n"
    "{\\footnotesize\n"
    "\\begin{longtable}{@{}p{2.6cm}p{9.4cm}p{2.6cm}@{}}\n"
    "\\caption{Artifact audit: the 44 core papers that advertise their own code/data artifact, with verified status as of 19 August 2026. ``Empty'' = repository resolves but contains at most a README (\\,$\\le$\\,8\\,KB); ``expired anon.\\ mirror'' = an anonymous.4open.science link whose anonymized repository is no longer connected.}\\label{tab:artifacts}\\\\\n"
    "\\toprule\nPaper & Advertised artifact & Verified status \\\\\n\\midrule\n\\endfirsthead\n"
    "\\toprule\nPaper & Advertised artifact & Verified status \\\\\n\\midrule\n\\endhead\n"
    "\\bottomrule\n\\endlastfoot\n"
    + "\n".join(arows)
    + "\n\\end{longtable}\n}\n"
)
open(os.path.join(PAPER, "table_artifacts.tex"), "w").write(atable)

print(f"bib entries: {len(meta)} arXiv + external; core table rows: {len(rows)}; artifact rows: {len(arows)}")
