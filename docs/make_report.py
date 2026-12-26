"""Fabrique le rapport en Word (.docx) et en PDF à partir de docs/RAPPORT.md.

Usage, depuis la racine du dépôt (Windows, Microsoft Word installé) :

    python docs/make_report.py

Étapes :

1. ``RAPPORT.md`` est converti en HTML (paquet ``markdown``), avec une page de
   titre (auteurs, année) et une feuille de style sobre pour l'impression ;
2. Word ouvre ce HTML, **intègre les images** dans le document (sinon elles
   resteraient de simples liens vers des fichiers), puis l'enregistre en
   ``docs/Rapport_projet_vision.docx`` et l'exporte en
   ``docs/Rapport_projet_vision.pdf``.

Le Markdown reste la source : après une modification du rapport, relancer ce
script régénère les deux fichiers.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import zipfile
from html import escape
from pathlib import Path

import markdown
from PIL import Image

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "RAPPORT.md"
DOCX = DOCS / "Rapport_projet_vision.docx"
PDF = DOCS / "Rapport_projet_vision.pdf"
AUTHORS = "Yahya Baid · Wenn Bouka · Ahmed Raoui"
SUPERVISOR = "Houda Orchi"
REPOSITORY = "https://github.com/yahyaLago/projet-vision/blob/main"

STYLE = """
body { font-family: Calibri, Arial, sans-serif; font-size: 11pt; color: #1F2937; line-height: 1.35; }
h1 { font-size: 22pt; color: #312E81; }
h2 { font-size: 16pt; color: #4338CA; margin-top: 18pt; border-bottom: 1px solid #C7D2FE; }
h3 { font-size: 13pt; color: #4F46E5; margin-top: 12pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt 0; }
th { background: #EEF2FF; color: #312E81; }
th, td { border: 1px solid #C7D2FE; padding: 3pt 6pt; font-size: 10pt; vertical-align: top; }
code { font-family: Consolas, monospace; font-size: 9.5pt; color: #3730A3; }
pre { background: #F5F7FF; border: 1px solid #E0E7FF; padding: 6pt; font-size: 9pt; }
em { color: #4B5563; }
.cover { text-align: center; margin-top: 0; }
.logos td { border: none; padding: 0; }
.cover .kicker { color: #0891B2; font-size: 12pt; letter-spacing: 2pt; font-weight: bold; }
.cover .title { color: #312E81; font-size: 28pt; font-weight: bold; margin: 18pt 0; }
.cover .sub { color: #374151; font-size: 13pt; }
.cover .authors { color: #111827; font-size: 15pt; font-weight: bold; margin-top: 110pt; }
"""


def logo_tag(path: Path, height: int) -> str:
    """Balise d'image à hauteur fixe, largeur proportionnelle (Word ne la calcule pas)."""
    with Image.open(path) as image:
        width = round(image.width * height / image.height)
    return f'<img width="{width}" height="{height}" src="{path.as_uri()}">'


def build_html() -> str:
    """Rapport en HTML, avec page de titre et images à largeur de page."""
    text = SOURCE.read_text(encoding="utf-8")
    text = re.sub(r"^<p align=\"center\">.*?</p>\n+", "", text, flags=re.DOTALL)  # logos : sur la couverture
    text = text.split("\n", 1)[1]  # le titre principal passe sur la page de titre
    text = re.sub(r"\*\*Versions du rapport :\*\*[^\n]*\n", "", text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    # Images : chemin absolu (Word ouvre le HTML depuis un dossier temporaire) et
    # largeur de page.
    body = re.sub(
        r'<img alt="([^"]*)" src="([^"]+)"',
        lambda m: f'<img alt="{m.group(1)}" width="620" src="{(DOCS / m.group(2)).resolve().as_uri()}"',
        body,
    )
    # Liens relatifs (guide, diaporama…) : vers le dépôt GitHub, lisibles partout.
    body = re.sub(
        r'href="(?!https?:|#)([^"]+)"',
        lambda m: f'href="{REPOSITORY}/{(Path("docs") / m.group(1)).as_posix()}"',
        body,
    )
    logos = DOCS / "images" / "logos"
    cover = (
        '<div class="cover">'
        '<table class="logos" width="100%"><tr>'
        f'<td align="left">{logo_tag(logos / "emsi.png", 62)}</td>'
        f'<td align="right">{logo_tag(logos / "logo_clair.png", 62)}</td></tr></table>'
        '<p>&nbsp;</p><p>&nbsp;</p>'
        '<div class="kicker">VISION PAR ORDINATEUR · POINT DE VENTE</div>'
        '<div class="title">Analyser un magasin avec une simple caméra</div>'
        '<div class="sub">Rapport de projet : comptage et suivi des clients, '
        "lecture automatique des tickets de caisse</div>"
        f'<div class="authors">{AUTHORS}</div>'
        f'<div class="sub">Encadrement : {SUPERVISOR}</div>'
        '<div class="sub">École Marocaine des Sciences de l\'Ingénieur (EMSI) · 2026</div></div>'
        '<br style="page-break-before: always" clear="all">'
    )
    return (
        '<html><head><meta charset="utf-8"><title>Rapport de projet</title>'
        f"<style>{STYLE}</style></head><body>{cover}{body}</body></html>"
    )


WORD_DOCX = r"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $null
try {
    $doc = $word.Documents.Open('{html}')
    foreach ($shape in @($doc.InlineShapes)) {
        if ($shape.LinkFormat) { $shape.LinkFormat.SavePictureWithDocument = $true; $shape.LinkFormat.BreakLink() }
    }
    $doc.SaveAs2('{docx}', 16)
} finally {
    if ($doc) { $doc.Close($false) }
    $word.Quit()
}
"""

WORD_PDF = r"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $null
try {
    $doc = $word.Documents.Open('{docx}')
    $doc.ExportAsFixedFormat('{pdf}', 17)
} finally {
    if ($doc) { $doc.Close($false) }
    $word.Quit()
}
"""


def powershell(script: str) -> None:
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True)


def set_authors(docx: Path) -> None:
    """Auteurs et titre dans les propriétés du .docx (repris par le PDF)."""
    core = "docProps/core.xml"
    temporary = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as source, zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            data = source.read(item)
            if item.filename == core:
                xml = data.decode("utf-8")
                authors = escape(AUTHORS.replace(" · ", ", "))
                xml = re.sub(r"<dc:creator>.*?</dc:creator>|<dc:creator/>", "", xml)
                xml = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>|<cp:lastModifiedBy/>", "", xml)
                xml = re.sub(r"<dc:title>.*?</dc:title>|<dc:title/>", "", xml)
                xml = xml.replace(
                    "</cp:coreProperties>",
                    f"<dc:title>Rapport de projet vision</dc:title><dc:creator>{authors}</dc:creator>"
                    f"<cp:lastModifiedBy>{authors}</cp:lastModifiedBy></cp:coreProperties>",
                )
                data = xml.encode("utf-8")
            target.writestr(item, data)
    temporary.replace(docx)


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        html = Path(folder) / "rapport.html"
        html.write_text(build_html(), encoding="utf-8")
        powershell(WORD_DOCX.replace("{html}", str(html)).replace("{docx}", str(DOCX)))
    set_authors(DOCX)
    powershell(WORD_PDF.replace("{docx}", str(DOCX)).replace("{pdf}", str(PDF)))
    for path in (DOCX, PDF):
        print(f"Écrit : {path} ({path.stat().st_size / 1e6:.1f} Mo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
