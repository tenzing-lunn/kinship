"""Read the raw Wikiquote dump once and save what library.parquet lost:

data/pages.parquet    title -> categories, templates
data/sources.parquet  quote id -> the "** ..." line under the quote (author or book), and the quote
                      itself where the library glued words together by deleting <br> tags

Row ids in library.parquet are "wikiquote:<title>:<line number>", so both join back exactly.
"""
import bz2
import html
import pathlib
import re
import xml.etree.ElementTree as ET

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parent
DUMP = ROOT.parent / "design-library/raw/wikiquote/enwikiquote-latest-pages-articles.xml.bz2"
CATEGORY = re.compile(r"\[\[\s*Category\s*:\s*([^\]|]+)", re.I)
TEMPLATE = re.compile(r"\{\{\s*([^{}|\n]+)")


def clean(s):
    """Wiki markup -> plain text. As in design-library/scripts/build_index.py, but <br> becomes a space."""
    s = re.sub(r"<br[^>]*>", " ", html.unescape(s), flags=re.I)
    s = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s).replace("'''", "").replace("''", "")
    return re.sub(r"\s+", " ", s).strip()


def pages():
    with bz2.open(DUMP) as fh:
        for _, el in ET.iterparse(fh):
            if not el.tag.endswith("}page"):
                continue
            if el.findtext("{*}ns") == "0" and el.find("{*}redirect") is None:
                yield el.findtext("{*}title"), el.findtext("{*}revision/{*}text") or ""
            el.clear()


def main():
    page_rows, line_rows = [], []
    for title, text in pages():
        page_rows.append({"title": title,
                          "categories": [c.strip() for c in CATEGORY.findall(text)],
                          "templates": sorted({t.strip() for t in TEMPLATE.findall(text)})})
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if not line.startswith("*") or line.startswith("**"):
                continue
            below = lines[i + 1] if i + 1 < len(lines) else ""
            source = re.sub(r"\{\{.*", "", clean(below.lstrip("*: "))) if below.startswith("**") else ""
            fixed = clean(line[1:]) if re.search(r"<br|&\w+;", line, re.I) else ""
            if source or fixed:
                line_rows.append((f"wikiquote:{title}:{i}", source[:600] or None, fixed or None))
    (ROOT / "data").mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(page_rows), ROOT / "data/pages.parquet")
    pq.write_table(pa.table(list(zip(*line_rows)), names=["id", "source_line", "fixed_text"]), ROOT / "data/sources.parquet")
    print(f"{len(page_rows):,} pages, {sum(r[1] is not None for r in line_rows):,} source lines, "
          f"{sum(r[2] is not None for r in line_rows):,} repaired quotes")


if __name__ == "__main__":
    main()
