"""Convert ``reports/report.md`` to ``reports/report.pdf``.

Pure-Python toolchain (no system dependencies): ``markdown`` renders the
Markdown to HTML and ``xhtml2pdf`` renders the HTML to PDF. Local images
(screenshots, output charts) referenced with relative paths are resolved against
the ``reports/`` directory.

Run from the project root:

    python -m scripts.build_report_pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import markdown
from xhtml2pdf import pisa

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
MD_PATH = REPORTS_DIR / "report.md"
PDF_PATH = REPORTS_DIR / "report.pdf"

# Light print styling. xhtml2pdf supports a conservative CSS subset.
CSS = """
@page { size: A4; margin: 1.8cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt;
       color: #1a1a1a; line-height: 1.4; }
h1 { font-size: 19pt; color: #1f3b66; }
h2 { font-size: 14pt; color: #1f3b66; border-bottom: 1px solid #ccc;
     padding-bottom: 3px; margin-top: 16px; }
h3 { font-size: 11.5pt; color: #2c4f80; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt; }
th, td { border: 1px solid #bbb; padding: 4px 6px; text-align: left; }
th { background-color: #eef2f8; }
/* Borderless title-page metadata table */
table.meta { width: auto; margin: 6px 0 14px 0; font-size: 11pt; }
table.meta td { border: none; padding: 3px 12px 3px 0; vertical-align: top; }
table.meta td.k { font-weight: bold; color: #1f3b66; }
code, pre { font-family: Courier, monospace; font-size: 9pt;
            background-color: #f4f4f4; }
pre { padding: 6px; border: 1px solid #e0e0e0; }
img { max-width: 100%; }
"""


def _link_callback(uri: str, rel: str) -> str:
    """Resolve relative image URIs (e.g. ``../outputs/x.png``) to absolute paths."""
    path = (REPORTS_DIR / uri).resolve()
    if path.exists():
        return str(path)
    alt = (ROOT / uri).resolve()
    return str(alt) if alt.exists() else uri


def main() -> int:
    if not MD_PATH.exists():
        print(f"ERROR: {MD_PATH} not found.", file=sys.stderr)
        return 1

    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    html = f"<html><head><style>{CSS}</style></head><body>{body_html}</body></html>"

    with PDF_PATH.open("wb") as fh:
        result = pisa.CreatePDF(html, dest=fh, link_callback=_link_callback)

    if result.err:
        print(f"PDF generation reported {result.err} error(s).", file=sys.stderr)
        return 1
    print(f"Wrote {PDF_PATH} ({PDF_PATH.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
