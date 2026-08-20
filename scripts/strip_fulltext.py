#!/usr/bin/env python3
"""Convert arXiv LaTeXML HTML full texts to compact plain text for LLM coding.

Preserves: section headings (## prefix), paragraph prose, tables as one
`cell | cell | cell` line per row (with figure captions), list items.
Drops: <head>, scripts, styles, MathML <annotation> blocks (the LaTeX-source
duplicates of every rendered formula), nav/footer chrome, bibliography markup
collapsed to plain lines.

Also builds the Wave A roster: every core paper with its best read source.
Usage: python3 strip_fulltext.py <scratchpad_dir>
"""
import html
import json
import os
import re
import sys
from html.parser import HTMLParser

_SELF = os.path.dirname(os.path.abspath(__file__))
# Scripts and data sit in one directory in the working tree and in scripts/ and
# data/ in the released bundle; resolve the data directory either way.
HERE = _SELF if os.path.exists(os.path.join(_SELF, "classified_all.json")) \
    else os.path.normpath(os.path.join(_SELF, "..", "data"))
SCRATCH = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("FULLTEXT_CACHE", os.path.join(HERE, ".cache"))
FULLTEXT = os.path.join(SCRATCH, "fulltext")
PDF_FALLBACK = os.path.join(SCRATCH, "pdf_fallback")
OUT_TXT = os.path.join(SCRATCH, "fulltext_txt")
ROSTER_OUT = os.path.join(SCRATCH, "roster_waveA.json")

SKIP_TAGS = {"script", "style", "head", "nav", "footer", "annotation", "annotation-xml"}
BLOCK_TAGS = {"p", "div", "section", "figure", "li", "blockquote", "figcaption"}
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


class Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip_depth = 0
        self.in_table = 0
        self.row = []
        self.cell = []
        self.in_cell = False
        self.in_heading = False
        self.buf = []

    def flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if text:
            self.out.append(text)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "table":
            self.flush()
            self.in_table += 1
        elif self.in_table and tag == "tr":
            self.row = []
        elif self.in_table and tag in ("td", "th"):
            self.in_cell = True
            self.cell = []
        elif tag in HEADING_TAGS:
            self.flush()
            self.in_heading = True
        elif tag == "br":
            self.buf.append(" ")
        elif tag in BLOCK_TAGS and not self.in_table:
            self.flush()

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag == "table":
            self.in_table = max(0, self.in_table - 1)
        elif self.in_table and tag == "tr":
            cells = [c for c in self.row if c]
            if cells:
                self.out.append(" | ".join(cells))
            self.row = []
        elif self.in_table and tag in ("td", "th"):
            self.in_cell = False
            self.row.append(re.sub(r"\s+", " ", "".join(self.cell)).strip())
        elif tag in HEADING_TAGS:
            text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            if text:
                self.out.append("\n## " + text)
            self.buf = []
            self.in_heading = False
        elif tag in BLOCK_TAGS and not self.in_table:
            self.flush()

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.in_cell:
            self.cell.append(data)
        else:
            self.buf.append(data)

    def text(self):
        self.flush()
        return "\n".join(self.out)


def strip_file(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    ex = Extractor()
    ex.feed(raw)
    txt = ex.text()
    # drop everything before the title block if an obvious arXiv chrome prefix exists
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt


def main():
    classified = json.load(open(os.path.join(HERE, "classified_all.json")))
    sweep = json.load(open(next(p for p in (os.path.join(HERE, "arxiv-2025-2026-sweep.json"),
                                      os.path.join(HERE, "..", "arxiv-2025-2026-sweep.json"))
                            if os.path.exists(p))))
    sweep_by_id = {re.sub(r"v\d+$", "", r["id"]): r for r in sweep}
    core = [r for r in classified if r["relevance"] == "core"]

    os.makedirs(OUT_TXT, exist_ok=True)
    roster = []
    n_html = n_pdf = n_txt = n_abs = 0
    for rec in core:
        pid = rec["id"]
        sw = sweep_by_id.get(pid, {})
        entry = {
            "id": pid,
            "title": rec.get("title") or sw.get("title", ""),
            "published": rec.get("published", ""),
            "abstract": sw.get("abstract", ""),
            "contribution_type": rec.get("contribution_type"),
        }
        html_path = os.path.join(FULLTEXT, pid + ".html")
        pdf_path = os.path.join(PDF_FALLBACK, pid + ".pdf")
        txt_path = os.path.join(PDF_FALLBACK, pid + ".txt")
        if os.path.exists(html_path):
            out_path = os.path.join(OUT_TXT, pid + ".txt")
            if not os.path.exists(out_path):
                open(out_path, "w", encoding="utf-8").write(strip_file(html_path))
            entry["read_source"] = "html"
            entry["path"] = out_path
            n_html += 1
        elif os.path.exists(pdf_path):
            entry["read_source"] = "pdf"
            entry["path"] = pdf_path
            entry["fallback_txt"] = txt_path if os.path.exists(txt_path) else None
            n_pdf += 1
        elif os.path.exists(txt_path):
            entry["read_source"] = "fallback_txt"
            entry["path"] = txt_path
            n_txt += 1
        else:
            entry["read_source"] = "abstract_only"
            entry["path"] = None
            n_abs += 1
        roster.append(entry)

    json.dump(roster, open(ROSTER_OUT, "w"), indent=1)
    sizes = [os.path.getsize(os.path.join(OUT_TXT, f)) for f in os.listdir(OUT_TXT)]
    print(f"roster: {len(roster)} core papers -> html {n_html}, pdf {n_pdf}, "
          f"fallback_txt {n_txt}, abstract_only {n_abs}")
    if sizes:
        sizes.sort()
        print(f"stripped txt sizes: median {sizes[len(sizes)//2]//1024}KB, "
              f"max {sizes[-1]//1024}KB, total {sum(sizes)//1024//1024}MB")


if __name__ == "__main__":
    main()
