# A Year of Machine Learning for Fraud Prevention: Data & Code

Companion repository for the paper *"A Year of Machine Learning for Fraud Prevention: A Systematic Meta-Research Study of 385 arXiv Papers"* — `paper/main.pdf`, deposited on Zenodo: [10.5281/zenodo.22024048](https://doi.org/10.5281/zenodo.22024048).

Every aggregate, figure, table, and in-text number in the paper is recomputable from the per-paper records in `data/` using the scripts in `scripts/`. The paper's prose cites LaTeX macros generated from `data/stats_results.json`, so no number in the text can drift from the released data.

Quick check that the release is intact, from a fresh clone:

```
pip install -r requirements.txt
python3 scripts/run_stats.py      # rewrites data/stats_results.json — should be unchanged
python3 scripts/gen_numbers.py    # rewrites paper/numbers.tex — should be unchanged
git diff --stat                   # expected: no changes
```

## Contents

```
data/
  arxiv-2025-2026-sweep.json   385 papers from the arXiv API sweep (id, title, authors,
                               abstract, categories, v1 date, matched queries)
  classified_all.json          first-pass abstract-level rubric classification
  wave_a_merged.json           SECOND-PASS use-level codes for all 202 core papers with
                               a full text: proposed method, components, author-run
                               baselines, strongest baseline family, 8 evaluation-quality
                               flags with evidence quotes, affiliation type, benchmark
                               use, plus derived fields (realism count, artifact rung)
  deltas_verified.json         first extraction wave (benchmark-engagement frame):
                               proposed model vs strongest author-run conventional
                               baseline, per (paper, dataset, metric), each score
                               verified verbatim in the source
  deltas_v2.json               the corpus-wide extraction that supersedes it: the same
                               comparison taken from every evaluating paper (181 read,
                               509 records, 326 usable, 0 quarantined), with the
                               dual-extraction agreement block
  deltas_v2_dual.json          both independent extractions of the reliability sample
  production_dossier.json      the 21 papers with production or pilot evidence, coded
                               twice per field with a verbatim quote required: company,
                               use case, incumbent system, business metric, evaluation
                               mode, deployment status, latency, scale
  llm_roles.json               what a language model is for in each of the 56 papers
                               using one: role, decision-path placement, latency
                               reporting, hallucination handling, deployment
  domain_recode_kappa.json     40-paper full-text re-code of the fraud-domain label
                               against the abstract-level pass
  practitioner_queue.json      the residual coder disagreements, for human review
  roster_wave_r.json,          which papers each mentor-round wave covered
  roster_waves_plv.json
  delta_adjudications.json     rulings on the four inter-coder disagreements
  kappa_report.json            per-field Cohen's kappa on the 40-paper reliability
                               sample, pre-adjudication, plus every disagreement
  dual_sample.json             which papers were re-coded, and why they were selected
  flags_report.json            mechanical cross-check flags (coded value vs keyword
                               profile, artifact links, abstract-level codes)
  stats_results.json           FROZEN statistics: descriptives with Wilson intervals,
                               H1-H5 tests, Holm correction, delta distributions,
                               logistic trend fits, window simulations, and the
                               realism_venn block (joint distribution of the three
                               evaluation-realism properties against independence);
                               plus the mentor-round blocks: deltas_v2 (corpus-wide
                               synthesis, win rate and per-metric magnitudes),
                               ascertainment (method shares recomputed on the
                               method-agnostic query frame), domain_method,
                               attention_vs_deployment, realism_mixture, production,
                               llm_roles, domain_reliability
  repo_ladder.json             reproducibility-readiness rung per advertised artifact
  repo_audit_raw.json          blobless-clone inspection of every live repository
  repo_audit_extra.json        artifacts on hosts outside the URL extractor's list
  repo_readme_judgments.json   run/data-instruction assessment of each README
  affiliations_mechanical.json independent regex parse of author-affiliation blocks
  keyword_profiles.json        full-text keyword profiles (models, metrics, protocols)
  fulltext_scan.json           extracted code-host URLs with context, dataset mentions
  repo_status.json             HTTP status of all 219 extracted artifact URLs
  code_release_core.json       own-artifact vs reference-link classification
  own_repo_liveness.json       liveness verdict for own-artifact links
  repo_substance.json          GitHub API metadata for live own repos
  coded_by_fable5.json         which papers were coded before a mid-run model change
scripts/
  arxiv_search.py            the API sweep (arxiv_search_year.py covers the full window)
  fetch_fulltext.py          arXiv HTML full-text fetcher (resumable)
  strip_fulltext.py          HTML -> compact text with tables preserved; builds the
                             coding roster
  extract_links.py           URL/dataset/availability extraction from full texts
  verify_repos.py            HTTP verification of extracted URLs
  audit_repos_clone.py       blobless clone + local inspection of every live repository
  audit_extra_artifacts.py   the same for artifacts on non-standard hosts
  parse_affiliations.py      mechanical affiliation parse (cross-check on the coders)
  keyword_profile.py         model/metric/protocol keyword profiling
  select_dual_sample.py      stratified reliability-sample selection (deterministic)
  compute_kappa.py           per-field Cohen's kappa, pre-adjudication
  derive_codes.py            merges the coding waves with the mechanical evidence,
                             derives analysis fields, applies adjudications, verifies
                             every extracted score against the source, emits flags
  run_stats.py               all inferential statistics -> stats_results.json
  gen_numbers.py             stats_results.json -> paper/numbers.tex (398 macros)
  gen_figures.py             first-pass figures (trend, evaluation, datasets)
  gen_figures2.py            second-pass figures (methods, realism, deltas, ladder,
                             industry, method-by-domain heatmap, attention vs
                             deployment)
  derive_deltas_v2.py        merges the corpus-wide extraction wave with the first one,
                             verifies every new score verbatim, scores dual agreement
  derive_practitioner.py     merges the production, LLM-role and domain-recode waves,
                             resolves double codings toward the weaker claim, computes
                             per-field kappa, emits the human-review queue
  gen_paper_assets.py        references.bib
  gen_paper_assets2.py       hypothesis, industry, delta, artifact, production and
                             LLM-role tables
paper/
  main.tex, numbers.tex, references.bib, table_*.tex, arxiv.sty, figures/, main.pdf
slides/
  slides.tex, slides.pdf       the ten-slide summary deck
  gen_slide_figures.py         slide-sized variants of the same figures, read from the
                               same frozen stats_results.json so the deck cannot drift
                               from the paper
  figures/                     its generated figures
```

Scripts locate the data directory themselves: `data/` when they are run from a clone of
this repository, and the directory they sit in when they are run from the flat working
tree the study was written in. The acquisition scripts expect the full-text cache in
`data/.cache/{fulltext,fulltext_txt,pdf_fallback}`, or wherever `FULLTEXT_CACHE` points.
That cache is **not** part of this release: it is ~190 MB of third-party paper texts,
refetchable with `fetch_fulltext.py`.

## Reproducing the analysis

The pipeline, in order (each step's outputs are committed, so any step can run in
isolation):

1. `arxiv_search.py` — regenerates the sweep (results differ after 19 Aug 2026; the
   committed snapshot is the paper's corpus).
2. `fetch_fulltext.py`, `strip_fulltext.py` — full texts and the coding roster.
3. `extract_links.py`, `keyword_profile.py` — extraction and keyword profiling.
4. **Coding waves** — the use-level coding and effect-size extraction were performed by
   LLM instances, one paper each, under the rubrics quoted in the paper (Section 3 and
   Appendix C). Their outputs are committed as `wave_a_merged.json`,
   `deltas_verified.json`, `deltas_v2.json`, `production_dossier.json` and
   `llm_roles.json`; re-running them requires an LLM and will not reproduce
   bit-identical codes, which is why the reliability sample and kappa report are
   released alongside.
5. `audit_repos_clone.py`, `audit_extra_artifacts.py`, `verify_repos.py` — artifact
   audit (statuses drift; the committed snapshot is 19 Aug 2026).
6. `derive_codes.py` — merge, cross-check, verify every extracted score, apply
   adjudications. `derive_deltas_v2.py` and `derive_practitioner.py` do the same for
   the mentor-round waves (both take the workflow transcript directory as their one
   argument).
7. `compute_kappa.py`, `run_stats.py` — agreement and statistics.
8. `gen_numbers.py`, `gen_figures.py`, `gen_figures2.py`, `gen_paper_assets*.py` —
   macros, figures, tables.
9. `cd paper && latexmk -pdf main.tex` — the paper.
10. `python3 slides/gen_slide_figures.py && cd slides && latexmk -pdf slides.tex` — the deck.

Steps 7–10 are the ones a reader is most likely to run: they need nothing but the
committed data and reproduce every number, figure and table in the paper. Steps 1–6 touch
the network, the full-text cache or an LLM, and their outputs are committed for exactly
that reason.

Requirements: Python 3.10+, `matplotlib`, `scipy`, `statsmodels` (statistics and figures
only), `git` (artifact audit), TeX Live (paper only).

## Coding rubrics

Two passes. The first screens on title and abstract (relevance: core / adjacent /
off-topic; 11 fraud domains; 13 method families; 7 contribution types; 6 data types;
deployment evidence credited only on explicit abstract claims). The second reads the
full text and records what the paper *proposes* versus what it runs as a baseline versus
what it only mentions, eight evaluation-quality properties (each requiring a verbatim
evidence quote, with conservative defaults when none is found), affiliation type, and
benchmark use. Both rubrics are quoted in the paper; the second-pass prompt is
reproduced verbatim in Appendix C.

Coding was LLM-assisted. Reliability is measured, not asserted, and every disagreement is
released rather than summarized away:

- **use-level codes** — 40 papers re-coded by independent instances, per-field Cohen's
  kappa 0.88–1.00 (`kappa_report.json`, pre-adjudication, with each disagreement);
- **comparison extraction** — 15 papers re-extracted independently: the two passes agree
  on both scores in 100% of 36 matched (dataset, metric) pairs, and a separately prompted
  full-text pass agrees with the extraction on 82% of evaluating papers as to whether a
  conventional comparison exists at all (`deltas_v2_dual.json`);
- **production dossier** — all 21 papers coded twice per field with a verbatim quote
  required; kappa 0.87 on deployment status and 0.93 on evaluation mode, double codings
  merged toward the weaker claim;
- **LLM roles** — kappa 0.87 on the role label; the human-in-loop field reached only 0.50
  and is withheld from the paper rather than reported;
- **fraud domain** — kappa 0.86 against a 40-paper full-text re-code of the abstract-level
  label (`domain_recode_kappa.json`).

Disagreements that survived merging are listed for human review in
`practitioner_queue.json` and `delta_adjudications.json`. Artifact verification is fully
mechanical (HTTP, git clone, local file inspection).

## Caveats

- Full-text keyword rates count **mentions** and are upper bounds; the second-pass codes
  are point estimates with measured agreement. The paper reports both, because the gap
  between them is one of its findings.
- The artifact audit measures **readiness**, not reproducibility: no experiment was
  re-run. A fully specified repository may still fail to reproduce its paper.
- The audit is a **snapshot of 19 August 2026**; repositories may be populated or die
  later.
- The corpus is arXiv-only and query-conditioned; see the paper's Threats to Validity.

## What was edited out of the released data

Two redactions, neither of which touches a number. Re-running the acquisition scripts on
your own machine reproduces the unredacted intermediates.

- **Author e-mail addresses.** Affiliation blocks parsed out of paper front matter carry
  author e-mails; every address in `data/` has its local part replaced with `<redacted>`
  and its domain kept, because the domain is what the affiliation cross-check reads. No
  script reads the address itself.
- **Third-party README bodies.** `repo_audit_raw.json` stores the READMEs of the audited
  repositories as evidence for the readiness judgments; the 23 longest are truncated to
  their first 1,200 characters. `readme_len` still records the true length, and no
  statistic uses the text.

## License & citation

Code (`scripts/`): MIT. Data (`data/`), paper and slides: CC BY 4.0. See `LICENSE`,
including the carve-out for third-party material quoted as evidence, and `CITATION.cff`.
