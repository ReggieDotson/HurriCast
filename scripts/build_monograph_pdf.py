#!/usr/bin/env python3
"""Compile reports/hurricast_monograph.md into a publication-grade PDF via headless Chrome."""
from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MD_PATH = REPO_ROOT / "reports" / "hurricast_monograph.md"
PDF_PATH = REPO_ROOT / "reports" / "hurricast_monograph.pdf"
REPORTS_DIR = REPO_ROOT / "reports"


def inline_fmt(text: str) -> str:
    s = html.escape(text, quote=False)
    # Links [label](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Bold
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    # Italic
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr/>")
            i += 1
            continue

        # Image ![alt](src)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            alt, src = m_img.group(1), m_img.group(2)
            img_path = (REPORTS_DIR / src).resolve()
            out.append(
                f'<figure><img src="file://{img_path}" alt="{html.escape(alt)}" />'
                f"<figcaption>{html.escape(alt)}</figcaption></figure>"
            )
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            level = len(m_h.group(1))
            out.append(f"<h{level}>{inline_fmt(m_h.group(2))}</h{level}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith("> "):
            bq_lines = []
            while i < n and lines[i].strip().startswith("> "):
                bq_lines.append(inline_fmt(lines[i].strip()[2:]))
                i += 1
            out.append("<blockquote>" + "<br/>".join(bq_lines) + "</blockquote>")
            continue

        # Markdown Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:\-|]+\|?$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            align_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in align_cells:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hc in enumerate(header_cells):
                al = aligns[idx] if idx < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{inline_fmt(hc)}</th>')
            tbl.append("</tr></thead><tbody>")
            for row in rows:
                tbl.append("<tr>")
                for idx, rc in enumerate(row):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{inline_fmt(rc)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*]\s+", "", lines[i])
                items.append(f"<li>{inline_fmt(item_text)}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                items.append(f"<li>{inline_fmt(item_text)}</li>")
                i += 1
            out.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Paragraph
        p_lines = []
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "---", "> ", "![", "|")) and not re.match(r"^([-*]|\d+\.)\s+", lines[i].strip()):
            p_lines.append(inline_fmt(lines[i].strip()))
            i += 1
        out.append("<p>" + "<br/>".join(p_lines) + "</p>")

    return "\n".join(out)


CSS = """
@page {
  size: letter;
  margin: 0.72in 0.72in 0.78in 0.72in;
  @bottom-right {
    content: "HurriCast Scientific Monograph — Reggie Dotson (ORCID 0009-0009-9363-8698)   |   Page " counter(page) " of " counter(pages);
    font-family: "Liberation Sans", Arial, sans-serif;
    font-size: 7.5pt;
    color: #555;
  }
}
body {
  font-family: "Liberation Serif", Georgia, "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.44;
  color: #1a1f26;
  max-width: 100%;
}
h1 {
  font-family: "Liberation Sans", Arial, sans-serif;
  font-size: 16.5pt;
  line-height: 1.22;
  color: #0b2545;
  border-bottom: 2px solid #0b2545;
  padding-bottom: 6pt;
  margin-top: 0;
  margin-bottom: 8pt;
}
h2 {
  font-family: "Liberation Sans", Arial, sans-serif;
  font-size: 12.2pt;
  color: #0b2545;
  border-bottom: 0.8pt solid #cbd5e1;
  padding-bottom: 3pt;
  margin-top: 15pt;
  margin-bottom: 6pt;
  page-break-after: avoid;
}
h3 {
  font-family: "Liberation Sans", Arial, sans-serif;
  font-size: 10.4pt;
  color: #1e3a5f;
  margin-top: 11pt;
  margin-bottom: 4pt;
  page-break-after: avoid;
}
p { margin: 0 0 6.5pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 7pt 0; padding-left: 18pt; }
li { margin-bottom: 3pt; }
code {
  font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
  font-size: 8.3pt;
  background: #f1f5f9;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
  color: #0f172a;
}
blockquote {
  margin: 6pt 0 8pt 0;
  padding: 6pt 10pt;
  background: #f8fafc;
  border-left: 3pt solid #1e40af;
  font-size: 9.2pt;
}
hr { border: none; border-top: 0.6pt solid #cbd5e1; margin: 10pt 0; }
.table-wrap { margin: 7pt 0 9pt 0; page-break-inside: avoid; }
table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Liberation Sans", Arial, sans-serif;
  font-size: 7.4pt;
  line-height: 1.25;
}
th {
  background: #0b2545;
  color: #ffffff;
  font-weight: 600;
  padding: 4pt 4pt;
  border: 0.5pt solid #0b2545;
}
td {
  padding: 3.5pt 4pt;
  border: 0.5pt solid #cbd5e1;
  vertical-align: top;
}
tbody tr:nth-child(even) { background: #f8fafc; }
figure {
  margin: 10pt 0 12pt 0;
  text-align: center;
  page-break-inside: avoid;
}
figure img {
  max-width: 100%;
  max-height: 4.1in;
  border: 0.6pt solid #cbd5e1;
  border-radius: 2pt;
}
figcaption {
  font-family: "Liberation Sans", Arial, sans-serif;
  font-size: 8pt;
  color: #475569;
  margin-top: 3pt;
  font-style: italic;
}
a { color: #1d4ed8; text-decoration: none; }
"""


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html(md_text)
    full_html = f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/><title>HurriCast Scientific Monograph</title><style>{CSS}</style></head><body>{body}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_html)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                "/usr/bin/google-chrome",
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={PDF_PATH}",
                f"file://{tmp_path}",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Built {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
