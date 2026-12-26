"""Interface web du projet vision : suivi de visages et lecture de tickets.

Lancement, depuis la racine du dépôt :

    streamlit run frontend/streamlit_app.py

Le navigateur s'ouvre sur http://localhost:8501. Cinq pages, en haut :

- **Accueil** : présentation, chiffres clés, schéma des deux chaînes de traitement.
- **Accueil** propose aussi une **démo en un clic** (vidéo + 12 tickets +
  semaine d'historique d'exemple, puis ouverture du bilan).
- **Clients** : webcam en direct, vidéo, photo ou démonstration. Tableau de
  bord : personnes distinctes, entrées/sorties à une ligne virtuelle, temps de
  présence, courbe, zones chaudes, vidéo annotée (visages floutables).
- **Tickets** : image ou PDF d'un reçu (français, anglais ou arabe). Fiche
  extraite (société, date, total, TVA, paiement, articles) avec une barre de
  confiance par champ. Utilisable depuis un téléphone sur le même Wi-Fi.
- **Bilan** : clients comptés et tickets lus réunis — taux de conversion,
  panier moyen, chiffre d'affaires — et **historique** SQLite (``history.py``) :
  bilan par jour, affluence par heure, export Excel.
- **Résultats** : mesures sur données réelles annotées et limites.

Les deux thèmes (sombre par défaut, clair au choix dans ⋮ > Settings) sont
dans ``.streamlit/config.toml`` (racine du dépôt), le reste du style dans les
constantes ``CSS`` et ``LIGHT_CSS``.

Pourquoi des sous-processus ? Les deux applications ont chacune un paquet
nommé ``src`` ; les importer dans le même processus Python les ferait
entrer en collision. L'interface appelle donc leur ``main.py`` comme on le
ferait dans un terminal, dans un dossier temporaire, puis lit les fichiers
produits. Chaque application reste ainsi utilisable seule.
"""

from __future__ import annotations

import csv
import io
import json
import socket
import subprocess
import sys
import tempfile
from contextlib import closing
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import history
from store_metrics import Ticket, summarize, ticket_from_result

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
FACE_DIR = ROOT / "backend" / "face_tracking"
OCR_DIR = ROOT / "backend" / "ocr_extraction"
FIELD_LABELS = {
    "company": "Société",
    "date": "Date",
    "address": "Adresse",
    "total": "Total",
    "invoice_number": "N° de facture",
    "vat": "TVA / taxe",
    "payment_method": "Moyen de paiement",
    "currency": "Devise",
}
PAYMENT_LABELS = {"card": "Carte", "cash": "Espèces", "cheque": "Chèque", "mobile": "Mobile"}
LANGUAGES = {"eng+fra": "Français / anglais", "ara+fra+eng": "Arabe + français (Maroc)"}


# ---------------------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------------------


def run_cli(project: Path, args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    """Lance ``main.py`` d'une application avec le Python courant."""
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def config_with_outputs(project: Path, outputs: Path, overrides: dict | None = None) -> Path:
    """Copie la configuration d'une application en redirigeant ses sorties.

    Args:
        project: Dossier de l'application.
        outputs: Dossier temporaire où écrire les résultats.
        overrides: Valeurs à remplacer, par section (``{"tracking": {...}}``).

    Returns:
        Chemin du YAML temporaire à passer avec ``--config``.
    """
    config = yaml.safe_load((project / "config" / "config.yaml").read_text(encoding="utf-8"))
    config["paths"]["outputs_dir"] = str(outputs)
    for section, values in (overrides or {}).items():
        config.setdefault(section, {}).update(values)
    path = outputs / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def lan_url(port: int = 8501) -> str:
    """Adresse de l'interface sur le réseau local (pour un téléphone)."""
    try:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as probe:
            probe.connect(("10.255.255.255", 1))  # aucun paquet envoyé : choisit l'interface
            address = probe.getsockname()[0]
    except OSError:
        address = "adresse-du-pc"
    return f"http://{address}:{port}"


def video_to_gif(video: Path, gif: Path, max_frames: int = 150, width: int = 480) -> Path | None:
    """Convertit la vidéo annotée en GIF, lisible directement par le navigateur.

    Le MP4 produit par OpenCV (codec mp4v) ne se lit pas dans tous les
    navigateurs ; un GIF, si.
    """
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    frames: list[Image.Image] = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        height, current_width = frame.shape[:2]
        if current_width > width:
            frame = cv2.resize(frame, (width, int(height * width / current_width)))
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    if not frames:
        return None
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return gif




# ---------------------------------------------------------------------------
# Style : thème sombre, cartes, bandeau (CSS injecté une fois par page)
# ---------------------------------------------------------------------------

CSS = """
<style>
:root {
  --accent: #7C5CFF; --accent2: #22D3EE; --card: #121A2E; --card2: #0F1627;
  --border: rgba(148, 163, 184, .16); --muted: #94A3B8; --ok: #34D399;
  --warn: #FBBF24; --bad: #F87171;
}
.block-container { padding-top: 3.2rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -.01em; }
.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 2.2rem 2.4rem;
  background: linear-gradient(135deg, #1E1B4B 0%, #312E81 48%, #0E7490 100%);
  border: 1px solid rgba(255,255,255,.10); margin-bottom: 1.4rem;
  box-shadow: 0 20px 50px -25px rgba(124, 92, 255, .55);
}
.hero::after {
  content: ""; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
  border-radius: 50%; background: radial-gradient(circle, rgba(34,211,238,.35), transparent 65%);
}
.hero .kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .78rem;
  color: #C7D2FE; font-weight: 700; }
.hero h1 { color: #fff; font-size: 2.35rem; font-weight: 800; margin: .3rem 0 .5rem; padding: 0; }
.hero p { color: #E0E7FF; font-size: 1.05rem; max-width: 760px; margin: 0; }
.hero.small { padding: 1.4rem 1.8rem; }
.hero.small h1 { font-size: 1.75rem; }
.chip { display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .8rem;
  background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #fff;
  margin: .9rem .45rem 0 0; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 18px;
  padding: 1.25rem 1.35rem; height: 100%; }
.card h3 { margin: .2rem 0 .4rem; font-size: 1.15rem; }
.card p, .card li { color: #CBD5E1; font-size: .95rem; }
.card .icon { font-size: 1.6rem; width: 46px; height: 46px; border-radius: 12px; display: flex;
  align-items: center; justify-content: center;
  background: linear-gradient(135deg, rgba(124,92,255,.35), rgba(34,211,238,.25)); }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 1rem 1.15rem; height: 100%; }
.kpi .l { color: var(--muted); font-size: .74rem; text-transform: uppercase;
  letter-spacing: .08em; font-weight: 700; }
.kpi .v { font-size: 2rem; font-weight: 800; line-height: 1.2; margin-top: .2rem;
  background: linear-gradient(90deg, #A78BFA, var(--accent2)); -webkit-background-clip: text;
  background-clip: text; color: transparent; }
.kpi .s { color: var(--muted); font-size: .82rem; margin-top: .15rem; }
.steps { display: flex; gap: .6rem; flex-wrap: wrap; margin: .3rem 0 .6rem; }
.step { flex: 1 1 140px; background: var(--card2); border: 1px solid var(--border);
  border-radius: 14px; padding: .75rem .85rem; }
.step b { display: inline-flex; width: 24px; height: 24px; border-radius: 50%;
  align-items: center; justify-content: center; font-size: .8rem; margin-right: .35rem;
  background: var(--accent); color: #fff; }
.step span { color: #CBD5E1; font-size: .86rem; display: block; margin-top: .35rem; }
.section { font-size: 1.15rem; font-weight: 700; margin: 1.3rem 0 .6rem; display: flex;
  align-items: center; gap: .5rem; }
.section::before { content: ""; width: 6px; height: 20px; border-radius: 3px;
  background: linear-gradient(180deg, var(--accent), var(--accent2)); }
.field { background: var(--card); border: 1px solid var(--border); border-radius: 14px;
  padding: .75rem .9rem; margin-bottom: .6rem; }
.field .l { color: var(--muted); font-size: .72rem; text-transform: uppercase;
  letter-spacing: .08em; font-weight: 700; }
.field .v { font-size: 1.15rem; font-weight: 700; margin: .15rem 0 .35rem; word-break: break-word; }
.field .v.empty { color: #64748B; font-weight: 500; }
.field .e { color: #64748B; font-size: .75rem; font-family: ui-monospace, monospace;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.bar { height: 6px; border-radius: 3px; background: rgba(148,163,184,.18); overflow: hidden; }
.bar > div { height: 100%; border-radius: 3px; }
.total { background: linear-gradient(135deg, rgba(124,92,255,.25), rgba(34,211,238,.18));
  border: 1px solid rgba(124,92,255,.45); border-radius: 18px; padding: 1rem 1.2rem;
  margin-bottom: .8rem; }
.total .l { color: #C7D2FE; font-size: .78rem; text-transform: uppercase; letter-spacing: .1em;
  font-weight: 700; }
.total .v { font-size: 2.4rem; font-weight: 800; color: #fff; }
.badge { display: inline-block; padding: .3rem .7rem; border-radius: 999px; font-size: .82rem;
  font-weight: 700; margin: .2rem 0 .8rem; }
.badge.ok { background: rgba(52,211,153,.15); color: var(--ok); border: 1px solid rgba(52,211,153,.4); }
.badge.warn { background: rgba(251,191,36,.12); color: var(--warn); border: 1px solid rgba(251,191,36,.4); }
.badge.none { background: rgba(148,163,184,.12); color: var(--muted); border: 1px solid var(--border); }
button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #7C5CFF, #06B6D4); border: 0; font-weight: 700;
  box-shadow: 0 8px 24px -10px rgba(124,92,255,.8);
}
button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.1); }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 18px; }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed rgba(124,92,255,.55);
  background: rgba(124,92,255,.06); }
.hbar { display: grid; grid-template-columns: 260px 1fr 70px; gap: .9rem; align-items: center;
  padding: .45rem 0; }
.hbar .n { font-weight: 600; } .hbar .n small { display: block; color: var(--muted);
  font-weight: 400; font-size: .78rem; }
.hbar .t { height: 12px; border-radius: 6px; background: rgba(148,163,184,.15); overflow: hidden; }
.hbar .t > div { height: 100%; border-radius: 6px;
  background: linear-gradient(90deg, var(--accent), var(--accent2)); }
.hbar .x { font-weight: 800; text-align: right; font-size: 1.05rem; }
.foot { color: #64748B; font-size: .8rem; text-align: center; margin-top: 2.5rem; }
.credits .l { color: #22D3EE; font-size: .78rem; font-weight: 700; letter-spacing: .12em;
  text-transform: uppercase; margin-bottom: .5rem; }
.credits p { color: #E2E8F0; margin: .2rem 0; font-size: 1rem; }
.credits b { color: #C7D2FE; }

/* ---- Mouvement : apparition en cascade, dégradé vivant, survols ---- */
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes shift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; } }
@keyframes float { 0%, 100% { transform: translate(0, 0); } 50% { transform: translate(-30px, 20px); } }
@keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(52,211,153,.7); }
  70% { box-shadow: 0 0 0 9px rgba(52,211,153,0); } 100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); } }
@keyframes shine { from { background-position: -200% 0; } to { background-position: 200% 0; } }
.hero { background-size: 220% 220%; animation: shift 14s ease infinite, fadeUp .6s ease both;
  background-image: linear-gradient(120deg, #1E1B4B, #312E81 30%, #4C1D95 55%, #0E7490 85%, #1E1B4B); }
.hero::after { animation: float 9s ease-in-out infinite; }
.hero::before { content: ""; position: absolute; left: -60px; bottom: -120px; width: 260px; height: 260px;
  border-radius: 50%; background: radial-gradient(circle, rgba(167,139,250,.35), transparent 65%);
  animation: float 11s ease-in-out infinite reverse; }
.hero h1 { background: linear-gradient(90deg, #fff 0%, #E0E7FF 40%, #fff 60%, #C7D2FE 100%);
  background-size: 200% 100%; -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: shine 6s linear infinite; }
.live { display: inline-flex; align-items: center; gap: .45rem; font-size: .8rem; color: #A7F3D0;
  background: rgba(16,185,129,.12); border: 1px solid rgba(52,211,153,.35); padding: .28rem .7rem;
  border-radius: 999px; margin: .9rem .45rem 0 0; }
.live i { width: 8px; height: 8px; border-radius: 50%; background: #34D399; animation: pulse 2s infinite; }
.kpi, .card, .step, .field, .hbar, .total, .badge { animation: fadeUp .55s ease both; }
[data-testid="stHorizontalBlock"] > div:nth-child(2) .kpi,
[data-testid="stHorizontalBlock"] > div:nth-child(2) .card { animation-delay: .08s; }
[data-testid="stHorizontalBlock"] > div:nth-child(3) .kpi { animation-delay: .16s; }
[data-testid="stHorizontalBlock"] > div:nth-child(4) .kpi { animation-delay: .24s; }
.steps .step:nth-child(2) { animation-delay: .06s; } .steps .step:nth-child(3) { animation-delay: .12s; }
.steps .step:nth-child(4) { animation-delay: .18s; } .steps .step:nth-child(5) { animation-delay: .24s; }
.kpi, .card, .step, .field { transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease; }
.kpi:hover, .card:hover, .step:hover, .field:hover { transform: translateY(-3px);
  border-color: rgba(124,92,255,.55); box-shadow: 0 14px 34px -18px rgba(124,92,255,.75); }
.kpi { position: relative; overflow: hidden; }
.kpi::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px;
  background: linear-gradient(90deg, var(--accent), var(--accent2)); opacity: .85; }
.hbar .t > div, .bar > div { transform-origin: left; animation: grow 1.1s cubic-bezier(.2,.8,.2,1) both; }
.total { position: relative; overflow: hidden; }
.total::after { content: ""; position: absolute; inset: 0;
  background: linear-gradient(110deg, transparent 35%, rgba(255,255,255,.10) 50%, transparent 65%);
  background-size: 200% 100%; animation: shine 3.5s linear infinite; }
header[data-testid="stHeader"] { background: rgba(11,16,32,.72); backdrop-filter: blur(12px);
  border-bottom: 1px solid rgba(148,163,184,.10); }
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display: none !important; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: rgba(148,163,184,.18); }
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
  background: linear-gradient(90deg, rgba(124,92,255,.35), rgba(6,182,212,.25)); }
[data-testid="stPageLink"] a { border: 1px solid rgba(124,92,255,.45); border-radius: 12px;
  padding: .55rem 1rem; background: rgba(124,92,255,.10); transition: all .2s ease; }
[data-testid="stPageLink"] a:hover { background: linear-gradient(90deg, rgba(124,92,255,.35),
  rgba(6,182,212,.25)); transform: translateX(3px); }
[data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid rgba(148,163,184,.15); }
[data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: .55rem 1rem; transition: background .2s; }
[data-baseweb="tab"]:hover { background: rgba(124,92,255,.12); }
[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(180deg, rgba(124,92,255,.28),
  rgba(124,92,255,.05)); }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--accent), var(--accent2)); height: 3px; }
[data-testid="stTabs"] [role="tabpanel"] { animation: fadeUp .45s ease both; padding-top: 1rem; }
[data-testid="stVideo"] video, [data-testid="stImage"] img { border-radius: 14px;
  box-shadow: 0 18px 40px -22px rgba(0,0,0,.9); }
::-webkit-scrollbar { width: 10px; } ::-webkit-scrollbar-thumb { background: #27304A; border-radius: 6px; }
/* ---- Petits écrans (téléphone) : une colonne, textes resserrés ---- */
@media (max-width: 640px) {
  .block-container { padding: 2.6rem .7rem 1rem; }
  .hero, .hero.small { padding: 1.2rem 1.1rem; border-radius: 16px; }
  .hero h1 { font-size: 1.55rem; } .hero.small h1 { font-size: 1.3rem; } .hero p { font-size: .95rem; }
  .chip, .live { font-size: .72rem; margin-top: .6rem; }
  .kpi .v { font-size: 1.55rem; } .total .v { font-size: 1.9rem; }
  .hbar { grid-template-columns: 1fr 56px; gap: .3rem .6rem; }
  .hbar .t { grid-column: 1 / -1; grid-row: 2; }
  .step { flex-basis: 100%; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important;
  transition: none !important; } }
</style>
"""


CURRENCY_SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£", "MAD": "DH", "MYR": "RM"}


def format_money(amount: object, currency: str | None = None) -> str:
    """Montant à la française : ``35,69 €``, ``1 234,50 DH``."""
    try:
        value = float(amount)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(amount)
    text = f"{value:,.2f}".replace(",", " ").replace(".", ",")
    symbol = CURRENCY_SYMBOLS.get((currency or "").upper(), currency or "")
    if symbol in {"$", "£", "RM"}:
        return f"{symbol} {text}"
    return f"{text} {symbol}".strip()


# Thème clair : mêmes formes, couleurs inversées. Choisi par l'utilisateur dans
# le menu ⋮ > Settings > Theme (les deux palettes sont dans .streamlit/config.toml).
LIGHT_CSS = """
<style>
:root { --card: #FFFFFF; --card2: #F5F7FC; --border: rgba(15, 23, 42, .10); --muted: #64748B; }
.card p, .card li, .step span { color: #334155; }
.card, .kpi, .field, .step { box-shadow: 0 6px 20px -14px rgba(15, 23, 42, .35); }
.kpi .v { background: linear-gradient(90deg, #6D28D9, #0891B2); -webkit-background-clip: text;
  background-clip: text; }
.field .v.empty, .field .e, .foot { color: #94A3B8; }
.bar, .hbar .t { background: rgba(15, 23, 42, .08); }
.total { background: linear-gradient(135deg, rgba(124,92,255,.14), rgba(34,211,238,.12)); }
.total .l { color: #4338CA; } .total .v { color: #1E1B4B; } .total .e { color: #475569 !important; }
.credits p { color: #1E293B; } .credits b { color: #4338CA; } .credits .l { color: #0891B2; }
header[data-testid="stHeader"] { background: rgba(255,255,255,.75); border-bottom-color: rgba(15,23,42,.08); }
[data-testid="stVideo"] video, [data-testid="stImage"] img { box-shadow: 0 18px 40px -24px rgba(15,23,42,.45); }
::-webkit-scrollbar-thumb { background: #CBD5E1; }
</style>
"""


def light_theme() -> bool:
    """Vrai si le navigateur affiche le thème clair (choix de l'utilisateur)."""
    try:
        return getattr(st.context.theme, "type", None) == "light"
    except AttributeError:  # Streamlit trop ancien
        return False


def inject_css() -> None:
    """Applique la feuille de style de l'interface (et sa variante claire)."""
    st.markdown(CSS, unsafe_allow_html=True)
    if light_theme():
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)


def hero(kicker: str, title: str, text: str, chips: list[str] | None = None, small: bool = False) -> None:
    """Bandeau dégradé en haut de page."""
    chips_html = "".join(f'<span class="chip">{escape(chip)}</span>' for chip in chips or [])
    if chips:
        chips_html = '<span class="live"><i></i>Prêt · calcul local</span>' + chips_html
    st.markdown(
        f'<div class="hero{" small" if small else ""}"><div class="kicker">{escape(kicker)}</div>'
        f"<h1>{escape(title)}</h1><p>{text}</p>{chips_html}</div>",
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Titre de section avec liseré coloré."""
    st.markdown(f'<div class="section">{escape(title)}</div>', unsafe_allow_html=True)


def kpi(column, label: str, value: object, sub: str = "") -> None:
    """Carte de chiffre clé."""
    column.markdown(
        f'<div class="kpi"><div class="l">{escape(label)}</div>'
        f'<div class="v">{escape(str(value))}</div><div class="s">{escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def card(column, icon: str, title: str, body: str) -> None:
    """Carte de présentation (le corps peut contenir du HTML simple)."""
    column.markdown(
        f'<div class="card"><div class="icon">{icon}</div><h3>{escape(title)}</h3>{body}</div>',
        unsafe_allow_html=True,
    )


def steps(items: list[tuple[str, str]]) -> None:
    """Chaîne de traitement en étapes numérotées."""
    html = "".join(
        f'<div class="step"><b>{index}</b>{escape(name)}<span>{escape(detail)}</span></div>'
        for index, (name, detail) in enumerate(items, start=1)
    )
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def bars(rows: list[tuple[str, float, str]], fmt: str) -> None:
    """Barres horizontales (valeurs entre 0 et 1), en HTML : légères et nettes."""
    html = "".join(
        f'<div class="hbar"><div class="n">{escape(name)}<small>{escape(note)}</small></div>'
        f'<div class="t"><div style="width:{value * 100:.0f}%"></div></div>'
        f'<div class="x">{escape(fmt.format(value))}</div></div>'
        for name, value, note in rows
    )
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


def footer() -> None:
    """Pied de page."""
    st.markdown(
        '<div class="foot">Projet vision · EMSI · encadrement : Houda Orchi · '
        "réalisé par Yahya Baid, Wenn Bouka et Ahmed Raoui<br>"
        "OpenCV · Tesseract · Streamlit · tout le calcul reste sur cet ordinateur</div>",
        unsafe_allow_html=True,
    )


def show_log(process: subprocess.CompletedProcess) -> None:
    """Affiche le journal du programme dans un bloc repliable."""
    with st.expander("Journal du programme"):
        st.code((process.stdout + process.stderr)[-6000:] or "(vide)", language="text")


# ---------------------------------------------------------------------------
# Page d'accueil
# ---------------------------------------------------------------------------


def home_page() -> None:
    """Présentation du projet, résultats mesurés et accès aux deux outils."""
    inject_css()
    hero(
        "Vision par ordinateur · point de vente",
        "Analyser un magasin avec une simple caméra",
        "Compter les clients, mesurer leur temps de présence et reconnaître ceux "
        "qui reviennent ; lire automatiquement les tickets de caisse. Le tout sur "
        "un PC ordinaire, sans carte graphique ni service en ligne.",
        ["100 % local", "Sans GPU", "OpenCV · YuNet · SFace", "Tesseract OCR", "178 tests"],
    )
    demo, demo_text = st.columns([1, 3], vertical_alignment="center")
    if demo.button("Démo en un clic", type="primary", icon=":material/rocket_launch:", width="stretch"):
        run_demo()
    demo_text.caption(
        "Analyse une vidéo de démonstration (entrées, sorties, temps de présence), lit 12 tickets "
        "puis ouvre le bilan complet avec une semaine d'historique d'exemple. Environ une minute."
    )
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Suivi · IDF1", "0,74", "vidéo réelle annotée (MOTA 0,87)")
    kpi(k2, "Doublons évités", "14 → 3", "personnes comptées, sans → avec ré-id.")
    kpi(k3, "OCR · total juste", "89 %", "200 tickets réels SROIE")
    kpi(k4, "OCR · date juste", "95 %", "200 tickets réels SROIE")

    st.write("")
    left, right = st.columns(2)
    card(
        left,
        "👥",
        "Clients : comptage et suivi",
        "<p>Chaque visage reçoit un numéro qui le suit d'image en image. Une personne qui "
        "sort puis revient retrouve <b>son</b> numéro grâce à l'empreinte de son visage."
        "</p><ul><li>Personnes distinctes et maximum simultané</li><li>Temps de présence "
        "par personne</li><li>Webcam en direct, vidéo ou démonstration</li></ul>",
    )
    card(
        right,
        "🧾",
        "Tickets : lecture automatique",
        "<p>Une photo ou un PDF de ticket devient une fiche structurée, contrôlée par "
        "le calcul.</p><ul><li>Société, date, adresse, total, TVA, paiement</li>"
        "<li>Liste des articles et contrôle « articles = total »</li><li>Total vérifié "
        "par « espèces − monnaie rendue »</li></ul>",
    )
    b1, b2 = st.columns(2)
    b1.page_link(PAGES["clients"], label="Ouvrir le comptage des clients", icon=":material/arrow_forward:")
    b2.page_link(PAGES["tickets"], label="Ouvrir la lecture de tickets", icon=":material/arrow_forward:")

    section("Comment ça marche")
    st.caption("Suivi des clients")
    steps(
        [
            ("Détection", "YuNet trouve les visages et 5 points clés"),
            ("Suivi", "KCF + filtre de Kalman entre deux détections"),
            ("Association", "algorithme hongrois (IoU + apparence)"),
            ("Empreinte", "SFace : 128 nombres par visage"),
            ("Identité", "même empreinte = même numéro au retour"),
        ]
    )
    st.caption("Lecture des tickets")
    steps(
        [
            ("Prétraitement", "agrandissement, débruitage, redressement"),
            ("OCR", "Tesseract lit le texte ligne par ligne"),
            ("Règles", "mots-clés, formats de date et de montant"),
            ("Classifieur", "filet de sécurité appris sur SROIE"),
            ("Contrôle", "articles = total, espèces − rendu = total"),
        ]
    )

    section("Aperçu")
    images = ROOT / "docs" / "images"
    video = ROOT / "docs" / "videos" / "demo_suivi.mp4"
    tracking, receipts, paths = st.tabs(
        [":material/videocam: Suivi des clients", ":material/receipt_long: Lecture de tickets",
         ":material/timeline: Trajectoires"]
    )
    with tracking:
        left, right = st.columns([3, 2], gap="large")
        if video.is_file():
            left.video(str(video), autoplay=True, muted=True, loop=True)
        elif (images / "demo_suivi.gif").is_file():
            left.image(str(images / "demo_suivi.gif"), width="stretch")
        card(
            right,
            "🎥",
            "Ce qu'on voit",
            "<ul><li><b style='color:#FBBF24'>Nouveau…</b> (orange) : visage à l'essai "
            "pendant une seconde, le temps d'être sûr que c'est une vraie personne</li>"
            "<li><b style='color:#34D399'>ID 1, ID 2</b> (vert) : numéros définitifs, sans trou</li>"
            "<li>La personne n° 2 <b>sort de l'image</b> puis revient : elle retrouve le "
            "n° 2 (empreinte SFace 0,95)</li>"
            "<li>En haut : images par seconde, personnes à l'écran, personnes vues</li></ul>",
        )
    with receipts:
        left, right = st.columns([3, 2], gap="large")
        if (images / "exemple_ocr.png").is_file():
            left.image(str(images / "exemple_ocr.png"), width="stretch")
        card(
            right,
            "🧾",
            "Du ticket à la fiche",
            "<ul><li><b>Cadres cyan</b> : chaque ligne lue par Tesseract</li>"
            "<li><b>Total</b> en grand, au format français</li>"
            "<li>Société, date, adresse, TVA, paiement, devise rangés automatiquement</li>"
            "<li><b style='color:#34D399'>Ticket cohérent</b> : la somme des articles "
            "redonne le total imprimé</li></ul>",
        )
    with paths:
        left, right = st.columns([3, 2], gap="large")
        if (images / "trajectoires.png").is_file():
            left.image(str(images / "trajectoires.png"), width="stretch")
        card(
            right,
            "📈",
            "Trajectoires",
            "<p>Le chemin du centre de chaque visage, une couleur par personne. Exporté "
            "aussi en CSV (une ligne par image et par personne) avec l'instant en "
            "secondes, pour mesurer les zones fréquentées et le temps de présence.</p>",
        )
    credits()
    footer()


def credits() -> None:
    """Projet académique : école, encadrement, auteurs."""
    section("Projet académique")
    with st.container(border=True):
        logo, text = st.columns([1, 2], gap="large", vertical_alignment="center")
        emsi = ROOT / "docs" / "images" / "logos" / "emsi_blanc.png"
        if emsi.is_file():
            logo.image(str(emsi), width="stretch")
        text.markdown(
            '<div class="credits"><div class="l">Projet de vision par ordinateur</div>'
            "<p><b>Encadrement :</b> Houda Orchi</p>"
            "<p><b>Réalisé par :</b> Yahya Baid · Wenn Bouka · Ahmed Raoui</p>"
            "<p><b>Année :</b> 2026</p></div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 1 : suivi de visages
# ---------------------------------------------------------------------------

SOURCES = {
    "Webcam en direct": ":material/videocam:",
    "Vidéo": ":material/movie:",
    "Démonstration": ":material/play_circle:",
    "Photo": ":material/photo_camera:",
}


def face_page() -> None:
    """Détection et suivi de visages, avec tableau de bord."""
    inject_css()
    hero(
        "Outil 1",
        "Clients : comptage et suivi",
        "Chaque visage reçoit un numéro de personne. Une personne qui sort puis revient "
        "retrouve son numéro grâce à l'empreinte de son visage (SFace). Rien ne quitte "
        "cet ordinateur.",
        small=True,
    )
    with st.container(border=True):
        source_kind = st.segmented_control(
            "Source",
            list(SOURCES),
            default="Démonstration",
            format_func=lambda name: f"{SOURCES[name]} {name}",
        ) or "Démonstration"
        live = source_kind == "Webcam en direct"
        if live:
            st.info(
                "Une fenêtre **Face Tracking** s'ouvre sur cet ordinateur (regardez "
                "derrière le navigateur). Appuyez sur **q** dans cette fenêtre pour "
                "arrêter : le tableau de bord s'affiche ensuite ici.",
                icon=":material/info:",
            )
        upload = None
        photo = None
        if source_kind == "Vidéo":
            upload = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv"])
        elif source_kind == "Photo":
            photo = st.camera_input("Prenez une photo")

        with st.expander("Réglages avancés", icon=":material/tune:"):
            col1, col2, col3, col4 = st.columns(4)
            detector = col1.selectbox(
                "Détecteur",
                ["yunet", "haar", "dnn"],
                help="YuNet (conseillé) : récent, robuste, donne les points du visage "
                "nécessaires à l'empreinte. Haar : très rapide. DNN : SSD ResNet-10.",
            )
            tracker = col2.selectbox(
                "Tracker", ["kcf", "csrt"], help="KCF : rapide. CSRT : plus précis, plus lent."
            )
            redetect = col3.slider("Détection toutes les N images", 1, 30, 15)
            min_face = col4.slider(
                "Taille minimale d'un visage (px)",
                0,
                150,
                0,
                10,
                help="Ignore les visages plus petits, c'est-à-dire loin de la caméra "
                "(fond d'une salle). 60 : seules les personnes proches sont comptées.",
            )
            max_frames = 0
            if not live:
                max_frames = st.slider(
                    "Nombre maximal d'images à traiter (0 = toute la vidéo)", 0, 600, 0, 50
                )
        with st.expander("Ligne de comptage et vie privée", icon=":material/shield_person:"):
            col1, col2, col3, col4 = st.columns(4)
            line_on = col1.toggle(
                "Compter entrées et sorties", value=True,
                help="Une ligne virtuelle (pointillés cyan) : chaque personne qui la "
                "franchit compte une entrée ou une sortie selon le sens.",
            )
            orientation = col2.selectbox(
                "Ligne", ["vertical", "horizontal"], disabled=not line_on,
                format_func=lambda name: {"vertical": "Verticale", "horizontal": "Horizontale"}[name],
            )
            position = col3.slider(
                "Position de la ligne (%)", 10, 90, 50, 5, disabled=not line_on,
                help="Depuis la gauche (ligne verticale) ou le haut (ligne horizontale).",
            )
            directions = (
                {"left_to_right": "Gauche → droite", "right_to_left": "Droite → gauche"}
                if orientation == "vertical"
                else {"top_to_bottom": "Haut → bas", "bottom_to_top": "Bas → haut"}
            )
            direction = col4.selectbox(
                "Sens d'une entrée", list(directions), format_func=directions.get, disabled=not line_on
            )
            blur = st.toggle(
                "Flouter les visages dans la vidéo exportée", value=False,
                help="Pixellise chaque visage suivi dans la vidéo, le GIF et l'aperçu. "
                "Le comptage ne change pas.",
            )
        label = "Ouvrir la webcam" if live else "Lancer l'analyse"
        start = st.button(label, type="primary", icon=":material/play_arrow:", width="stretch")
    if not start:
        footer()
        return
    if source_kind == "Vidéo" and upload is None:
        st.warning("Choisissez d'abord une vidéo.")
        return
    if source_kind == "Photo" and photo is None:
        st.warning("Prenez d'abord une photo.")
        return

    work = Path(tempfile.mkdtemp(prefix="face_"))
    started = datetime.now()
    if source_kind == "Vidéo":
        source = work / f"input{Path(upload.name).suffix.lower()}"
        source.write_bytes(upload.getvalue())
    elif source_kind == "Photo":
        folder = work / "photo"
        folder.mkdir()
        (folder / "photo.jpg").write_bytes(photo.getvalue())
        source = folder
    elif live:
        source = "0"
    else:
        source = "scene"
    line = {
        "enabled": line_on and source_kind != "Photo",
        "orientation": orientation,
        "position": position / 100,
        "entry_direction": direction,
    }
    message = "Webcam ouverte : appuyez sur q dans sa fenêtre pour arrêter…" if live else (
        "Analyse en cours…"
    )
    with st.spinner(message):
        outputs, process = analyze(
            work, str(source), detector, tracker, redetect, min_face, max_frames, live, line, blur
        )
    stem = f"{detector}_{tracker}"
    if process.returncode != 0:
        st.error("Le traitement a échoué.")
        show_log(process)
        return
    if source_kind == "Photo":
        photo_dashboard(outputs, stem, process)
    else:
        face_dashboard(outputs, stem, process, started=started, source=source_kind)
    footer()


def analyze(
    work: Path,
    source: str,
    detector: str = "yunet",
    tracker: str = "kcf",
    redetect: int = 15,
    min_face: int = 0,
    max_frames: int = 0,
    live: bool = False,
    line: dict | None = None,
    blur: bool = False,
) -> tuple[Path, subprocess.CompletedProcess]:
    """Lance le moteur de suivi sur une source ; renvoie le dossier des résultats."""
    outputs = work / "outputs"
    outputs.mkdir(exist_ok=True)
    config = config_with_outputs(
        FACE_DIR,
        outputs,
        {
            "detection": {"min_face_width": min_face},
            "inference": {"record_raw": False, "blur_faces": blur},
            "counting_line": line or {"enabled": False},
        },
    )
    args = [
        "--config", str(config),
        "--source", source,
        "--detector", detector,
        "--tracker", tracker,
        "--redetect-every", str(redetect),
        "--max-frames", str(max_frames),
        "--save",
        "--display" if live else "--no-display",
    ]
    return outputs, run_cli(FACE_DIR, args, timeout=3600 if live else 900)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Lignes d'un CSV, ou liste vide s'il n'existe pas."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def person_summary(people: list[dict[str, str]]) -> list[dict[str, object]]:
    """Une ligne par personne comptée : arrivée, départ, temps de présence.

    Une personne qui sort et revient a plusieurs morceaux (lignes) : leurs
    durées sont additionnées.
    """
    summary: dict[str, dict[str, object]] = {}
    for row in people:
        if row.get("counted") != "1" or not row.get("person_id"):
            continue
        first = float(row.get("first_s") or 0.0)
        last = float(row.get("last_s") or 0.0)
        entry = summary.setdefault(
            row["person_id"],
            {"Personne": int(row["person_id"]), "Arrivée (s)": first, "Départ (s)": last,
             "Présence (s)": 0.0, "Passages": 0},
        )
        entry["Arrivée (s)"] = min(entry["Arrivée (s)"], first)
        entry["Départ (s)"] = max(entry["Départ (s)"], last)
        entry["Présence (s)"] = round(entry["Présence (s)"] + max(0.0, last - first), 1)
        entry["Passages"] = int(entry["Passages"]) + 1
    return sorted(summary.values(), key=lambda item: item["Personne"])


def on_screen_curve(trajectories: list[dict[str, str]]) -> dict[str, list[float]]:
    """Personnes à l'écran, seconde par seconde (maximum de la seconde).

    Seules les personnes numérotées comptent (pas les fragments « ID ? »), et
    chacune une seule fois par image.
    """
    per_frame: dict[int, tuple[float, set[str]]] = {}
    for row in trajectories:
        if not row.get("time_s") or not row.get("person_id"):
            continue
        frame = int(row["frame"])
        time_s, persons = per_frame.setdefault(frame, (float(row["time_s"]), set()))
        persons.add(row["person_id"])
    per_second: dict[int, int] = {}
    for time_s, persons in per_frame.values():
        second = int(time_s)
        per_second[second] = max(per_second.get(second, 0), len(persons))
    seconds = sorted(per_second)
    return {
        "Seconde": [float(s) for s in seconds],
        "Personnes à l'écran": [float(per_second[s]) for s in seconds],
    }



def photo_dashboard(outputs: Path, stem: str, process: subprocess.CompletedProcess) -> None:
    """Résultat d'une photo : personnes détectées et image annotée.

    Sur une seule image, temps de présence, courbe et retours n'ont pas de
    sens : seuls le nombre de personnes et l'image annotée sont montrés.
    """
    people = [row for row in read_csv_rows(outputs / f"{stem}_people.csv") if row.get("counted") == "1"]
    st.session_state["clients"] = len(people)
    section("Résultat de la photo")
    m1, m2, _spacer = st.columns([1, 1, 2])
    kpi(m1, "Personnes sur la photo", len(people), "un numéro par visage")
    timing = next(
        (line for line in (process.stdout + process.stderr).splitlines() if "Temps moyen" in line), ""
    )
    kpi(m2, "Détecteur", stem.split("_")[0].upper(), "YuNet conseillé")
    st.write("")
    overlay = outputs / f"{stem}_overlay.png"
    with st.container(border=True):
        if overlay.is_file():
            st.image(str(overlay), caption="Chaque cadre = une personne détectée", width="stretch")
        if not people:
            st.warning(
                "Aucun visage trouvé. Visages de face, bien éclairés, pas trop loin ; "
                "essayez le détecteur YuNet et une taille minimale de 0."
            )
    if timing:
        st.caption(timing.split(" | ")[-1])
    show_log(process)


def heat_zones(outputs: Path, stem: str) -> None:
    """Carte des zones chaudes et classement des 9 zones de l'image."""
    image = outputs / f"{stem}_heatmap.png"
    zones = [row for row in read_csv_rows(outputs / f"{stem}_zones.csv") if float(row["part_du_temps"]) > 0]
    if not image.is_file() or not zones:
        return
    section("Zones chaudes")
    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.image(str(image), caption="Plus c'est jaune, plus les clients y restent longtemps", width="stretch")
    with right:
        top = zones[0]
        st.markdown(
            f'<div class="card"><div class="icon">🔥</div><h3>Zone la plus fréquentée : {escape(top["zone"])}</h3>'
            f'<p>{float(top["part_du_temps"]) * 100:.0f} % du temps de présence, '
            f'{escape(top["personnes"])} personne(s). C\'est là qu\'il faut placer '
            "les produits mis en avant ou les promotions.</p></div>",
            unsafe_allow_html=True,
        )
        bars(
            [(row["zone"].capitalize(), float(row["part_du_temps"]), f'{row["personnes"]} pers.') for row in zones[:5]],
            "{:.0%}",
        )


def face_dashboard(
    outputs: Path,
    stem: str,
    process: subprocess.CompletedProcess,
    started: datetime | None = None,
    source: str = "",
    record: bool = True,
) -> None:
    """Tableau de bord : compteurs, entrées/sorties, présence, courbe, aperçu.

    L'analyse est aussi ajoutée à l'historique (page Bilan) si ``record``.
    """
    people = read_csv_rows(outputs / f"{stem}_people.csv")
    trajectories = read_csv_rows(outputs / f"{stem}_trajectories.csv")
    log = process.stdout + process.stderr
    summary = person_summary(people)
    curve = on_screen_curve(trajectories)
    presences = [float(row["Présence (s)"]) for row in summary]
    returns = log.count("re-identifiee") + log.count("rattachee") + log.count("reconnue :")
    st.session_state["clients"] = len(summary)
    passages_path = outputs / f"{stem}_passages.csv"
    passages = read_csv_rows(passages_path)
    entries = sum(row["sens"] == "entree" for row in passages)
    exits = sum(row["sens"] == "sortie" for row in passages)
    counting = passages_path.is_file()
    st.session_state["passages"] = (entries, exits) if counting else None
    if record:
        with closing(history.connect(history_path())) as connection:
            history.record_analysis(
                connection, started or datetime.now(), source or "vidéo", summary,
                entries if counting else None, exits if counting else None,
            )

    section("Tableau de bord")
    m1, m2, m3, m4 = st.columns(4)
    kpi(m1, "Personnes distinctes", len(summary), "une personne = un numéro")
    kpi(
        m2,
        "Présence moyenne",
        f"{sum(presences) / len(presences):.1f} s" if presences else "—",
        "devant la caméra",
    )
    kpi(
        m3,
        "Maximum en même temps",
        int(max(curve["Personnes à l'écran"])) if curve["Personnes à l'écran"] else 0,
        "personnes à l'écran",
    )
    kpi(m4, "Retours reconnus", returns, "numéro retrouvé au retour")
    if counting:
        st.write("")
        e1, e2, e3, _spacer = st.columns(4)
        kpi(e1, "Entrées", entries, "franchissements de la ligne")
        kpi(e2, "Sorties", exits, "franchissements en sens inverse")
        kpi(e3, "Solde", entries - exits, "entrées − sorties")

    st.write("")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Présence par personne**")
        if summary:
            st.dataframe(
                summary,
                width="stretch",
                hide_index=True,
                column_config={
                    "Présence (s)": st.column_config.ProgressColumn(
                        "Présence (s)",
                        format="%.1f s",
                        min_value=0.0,
                        max_value=max(presences) if presences else 1.0,
                    )
                },
            )
        else:
            st.caption("Aucune personne comptée.")
    with right.container(border=True):
        st.markdown("**Personnes à l'écran au cours du temps**")
        if len(curve["Seconde"]) > 1:
            st.area_chart(curve, x="Seconde", y="Personnes à l'écran", color="#7C5CFF", height=260)
        else:
            st.caption("Séquence trop courte pour une courbe.")

    left, right = st.columns(2)
    gif = video_to_gif(outputs / f"{stem}.mp4", outputs / f"{stem}.gif")
    with left.container(border=True):
        st.markdown("**Vidéo annotée**")
        if gif is not None:
            st.image(str(gif), caption="Pointillés = position estimée entre deux détections")
        elif (outputs / f"{stem}_overlay.png").is_file():
            st.image(str(outputs / f"{stem}_overlay.png"), caption="Résultat")
    with right.container(border=True):
        st.markdown("**Trajectoires**")
        if (outputs / f"{stem}_trajectories.png").is_file():
            st.image(str(outputs / f"{stem}_trajectories.png"), caption="Chemin du centre de chaque visage")

    heat_zones(outputs, stem)

    for line in log.splitlines():
        if "Aucun visage depuis" in line:
            st.warning(line.split(" | ")[-1])
        elif "Detections sans visage" in line:
            st.info(line.split(" | ")[-1])
    timing = next((line for line in log.splitlines() if "Temps moyen par frame" in line), "")
    if timing:
        st.caption(timing.split("INFO | src.inference | ")[-1])

    files = [
        ("Vidéo annotée (MP4)", f"{stem}.mp4"),
        ("Trajectoires (CSV)", f"{stem}_trajectories.csv"),
        ("Personnes (CSV)", f"{stem}_people.csv"),
        ("Zones chaudes (CSV)", f"{stem}_zones.csv"),
        ("Passages (CSV)", f"{stem}_passages.csv"),
    ]
    files = [item for item in files if (outputs / item[1]).is_file()]
    downloads = st.columns(max(1, len(files)))
    for column, (label, name) in zip(downloads, files, strict=False):
        path = outputs / name
        if path.is_file():
            column.download_button(
                label, path.read_bytes(), file_name=name, icon=":material/download:", width="stretch"
            )
    with st.expander("Détail par morceau de piste (diagnostic)"):
        st.dataframe(people, width="stretch")
    show_log(process)


# ---------------------------------------------------------------------------
# Page 2 : OCR
# ---------------------------------------------------------------------------

FIELD_ICONS = {
    "company": "🏪",
    "date": "📅",
    "address": "📍",
    "invoice_number": "#️⃣",
    "vat": "🧮",
    "payment_method": "💳",
    "currency": "💱",
}


def confidence_color(value: float) -> str:
    """Vert, orange ou rouge selon la confiance."""
    if value >= 0.75:
        return "#34D399"
    if value >= 0.5:
        return "#FBBF24"
    return "#F87171"


def field_tile(column, name: str, field: dict | None) -> None:
    """Tuile d'un champ extrait : valeur, barre de confiance, ligne source."""
    value = None if field is None else field["value"]
    if name == "payment_method" and value:
        value = PAYMENT_LABELS.get(value, value)
    elif name == "vat" and value:
        value = format_money(value)
    elif name == "date" and value and len(str(value)) == 10:
        year, month, day = str(value).split("-")
        value = f"{day}/{month}/{year}"
    confidence = 0.0 if field is None or value in (None, "") else float(field["confidence"])
    shown = escape(str(value)) if value not in (None, "") else "non trouvé"
    evidence = escape((field or {}).get("evidence") or "")
    column.markdown(
        f'<div class="field"><div class="l">{FIELD_ICONS.get(name, "")} '
        f"{escape(FIELD_LABELS[name])}</div>"
        f'<div class="v{" empty" if value in (None, "") else ""}">{shown}</div>'
        f'<div class="bar"><div style="width:{confidence * 100:.0f}%;'
        f'background:{confidence_color(confidence)}"></div></div>'
        f'<div class="e" title="{evidence}">{evidence or "&nbsp;"}</div></div>',
        unsafe_allow_html=True,
    )


def ocr_page() -> None:
    """Lecture de reçus et factures."""
    inject_css()
    hero(
        "Outil 2",
        "Tickets : lecture automatique (OCR)",
        "Déposez la photo ou le PDF d'un ticket : le texte est lu, puis les informations "
        "utiles sont rangées dans une fiche et vérifiées par le calcul.",
        small=True,
    )
    with st.container(border=True):
        upload = st.file_uploader(
            "Ticket ou facture",
            type=[
                "jpg", "jpeg", "jfif", "jpe", "png", "bmp", "tif", "tiff", "webp", "pdf", "txt",
            ],
            help="Photo nette, ticket à plat, bien éclairé. Envoyez de préférence "
            "l'original plutôt qu'une image compressée par une messagerie.",
        )
        st.caption(
            f"📱 Depuis un téléphone sur le même Wi-Fi : ouvrez **{escape(lan_url())}/tickets** ; "
            "le bouton d'envoi propose alors d'ouvrir l'appareil photo."
        )
        with st.expander("Réglages avancés", icon=":material/tune:"):
            col1, col2, col3 = st.columns(3)
            language = col3.selectbox(
                "Langue du ticket",
                list(LANGUAGES),
                format_func=LANGUAGES.get,
                help="Arabe : tickets marocains (المجموع, درهم). Le modèle arabe de "
                "Tesseract est téléchargé automatiquement la première fois.",
            )
            mode = col1.selectbox(
                "Méthode d'extraction",
                ["hybrid", "rules", "ml"],
                help="hybrid (conseillé) : la règle d'abord, le classifieur en secours "
                "quand la règle ne trouve rien.",
            )
            engine = col2.selectbox(
                "Moteur OCR",
                ["tesseract", "easyocr"],
                help="Tesseract (conseillé) : le meilleur sur les tickets scannés. "
                "EasyOCR : alternative pour les photos de téléphone, 4 fois plus lente "
                "et à installer à part (voir le README).",
            )
        start = st.button(
            "Lire le ticket",
            type="primary",
            icon=":material/document_scanner:",
            width="stretch",
            disabled=upload is None,
        )
    if upload is None or not start:
        footer()
        return

    work = Path(tempfile.mkdtemp(prefix="ocr_"))
    document = work / upload.name
    document.write_bytes(upload.getvalue())
    outputs = work / "outputs"
    outputs.mkdir()
    config = config_with_outputs(OCR_DIR, outputs, {"ocr": {"languages": language}})
    args = [
        "--config", str(config),
        "--input", str(document),
        "--mode", mode,
        "--engine", engine,
        "--output", str(outputs),
    ]
    with st.spinner("Lecture en cours…"):
        process = run_cli(OCR_DIR, args)
    result_path = outputs / "document_0000.json"
    if process.returncode != 0 or not result_path.is_file():
        st.error("La lecture a échoué (Tesseract, Poppler ou EasyOCR installé ?).")
        show_log(process)
        return
    result = json.loads(result_path.read_text(encoding="utf-8"))
    remember_ticket(ticket_from_result(upload.name, result))
    ocr_result(result, document, result_path, upload.name)
    st.caption("Ticket ajouté au bilan du point de vente (page Bilan).")
    show_log(process)
    footer()


def ocr_result(result: dict, document: Path, result_path: Path, name: str) -> None:
    """Affiche la fiche extraite d'un ticket."""
    fields = result["fields"]
    section("Fiche extraite")
    left, right = st.columns([2, 3])
    with left.container(border=True):
        if document.suffix.lower() in {".jpg", ".jpeg", ".jfif", ".jpe", ".png", ".bmp", ".webp"}:
            st.image(str(document), caption="Document envoyé", width="stretch")
        else:
            st.caption(f"Document : {document.name}")
    with right:
        total = fields.get("total") or {}
        currency = (fields.get("currency") or {}).get("value") or ""
        amount = total.get("value")
        st.markdown(
            f'<div class="total"><div class="l">Total payé</div><div class="v">'
            f'{escape(format_money(amount, currency)) if amount else "non trouvé"}</div>'
            f'<div class="e" style="color:#C7D2FE;font-size:.8rem">'
            f'{escape(total.get("evidence") or "")}</div></div>',
            unsafe_allow_html=True,
        )
        checks = result.get("checks") or {}
        if checks.get("status") == "ok":
            label = "Total prouvé" if checks.get("source") == "paiement" else "Ticket cohérent"
            badge = ("ok", f"✓ {label} : {checks['message']}")
        elif checks.get("status") == "ecart":
            badge = ("warn", f"⚠ À vérifier : {checks['message']}")
        else:
            badge = ("none", checks.get("message") or "Contrôle impossible")
        st.markdown(f'<span class="badge {badge[0]}">{escape(badge[1])}</span>', unsafe_allow_html=True)
        names = [name for name in FIELD_LABELS if name != "total"]
        columns = st.columns(2)
        for index, field_name in enumerate(names):
            field_tile(columns[index % 2], field_name, fields.get(field_name))
        if result.get("date_order"):
            st.caption(f"Ordre jour/mois : {result['date_order']}")
    if result.get("items"):
        section("Articles")
        st.dataframe(
            result["items"],
            width="stretch",
            hide_index=True,
            column_config={"price": st.column_config.NumberColumn("Prix", format="%.2f")},
        )
    with st.expander("Texte lu par l'OCR", icon=":material/text_snippet:"):
        st.text(result.get("raw_text", ""))
    st.download_button(
        "Télécharger la fiche (JSON)",
        result_path.read_bytes(),
        file_name=f"{Path(name).stem}.json",
        icon=":material/download:",
    )



# ---------------------------------------------------------------------------
# Page 3 : bilan du point de vente (clients + tickets)
# ---------------------------------------------------------------------------

TEST_RECEIPTS = OCR_DIR / "data" / "test_receipts"


def remember_ticket(ticket: Ticket, record: bool = True) -> None:
    """Garde le ticket pour le bilan (un même fichier n'est compté qu'une fois).

    Il est aussi ajouté à l'historique SQLite si ``record``.
    """
    tickets: dict[str, Ticket] = st.session_state.setdefault("tickets", {})
    tickets[ticket.name] = ticket
    if record:
        with closing(history.connect(history_path())) as connection:
            history.record_ticket(connection, ticket, datetime.now())


def history_path() -> Path:
    """Base d'historique en cours : la vraie, ou celle de la démonstration."""
    return history.DEMO_PATH if st.session_state.get("demo") else history.database_path()


def read_tickets(files: list[tuple[str, bytes]]) -> list[Ticket]:
    """Lit plusieurs tickets d'un coup : un seul appel à l'OCR sur un dossier."""
    work = Path(tempfile.mkdtemp(prefix="bilan_"))
    folder = work / "tickets"
    folder.mkdir()
    for name, data in files:
        (folder / Path(name).name).write_bytes(data)
    outputs = work / "outputs"
    outputs.mkdir()
    config = config_with_outputs(OCR_DIR, outputs)
    args = ["--config", str(config), "--input", str(folder), "--mode", "hybrid", "--output", str(outputs)]
    process = run_cli(OCR_DIR, args, timeout=1800)
    tickets = []
    for path in sorted(outputs.glob("document_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        tickets.append(ticket_from_result(Path(str(result.get("source") or path.name)).name, result))
    if process.returncode != 0 and not tickets:
        st.error("La lecture des tickets a échoué (Tesseract installé ?).")
        show_log(process)
    return tickets


def store_page() -> None:
    """Bilan : taux de conversion, panier moyen, chiffre d'affaires."""
    inject_css()
    hero(
        "Les deux outils réunis",
        "Bilan du point de vente",
        "Combien de visiteurs achètent, et pour combien ? Le nombre de clients vient de la "
        "page <b>Clients</b>, les montants des tickets lus dans la page <b>Tickets</b> "
        "ou déposés ici.",
        small=True,
    )
    tickets: dict[str, Ticket] = st.session_state.setdefault("tickets", {})
    if st.session_state.get("demo"):
        with st.container(border=True):
            info, leave = st.columns([4, 1], vertical_alignment="center")
            info.markdown(
                "**Mode démonstration.** La vidéo de démo (deux visages publics d'OpenCV) a été "
                "analysée pour de vrai et les 12 tickets de test lus par l'OCR. L'historique "
                "montre une **semaine simulée** (affluence, ventes), dans une base à part ; les clients "
                "du jour = les personnes suivies dans la vidéo + 28 visiteurs simulés."
            )
            if leave.button("Quitter la démo", icon=":material/logout:", width="stretch"):
                st.session_state["demo"] = False
                st.session_state["tickets"] = tickets = {}
                st.session_state["clients"] = 0
                st.session_state.pop("demo_gif", None)
                st.rerun()
    with st.container(border=True):
        col1, col2 = st.columns([1, 2])
        clients = col1.number_input(
            "Clients comptés",
            min_value=0,
            value=int(st.session_state.get("clients", 0)),
            step=1,
            help="Rempli automatiquement par la dernière analyse de la page Clients ; modifiable.",
        )
        uploads = col2.file_uploader(
            "Ajouter des tickets (plusieurs à la fois)",
            type=["jpg", "jpeg", "jfif", "png", "webp", "pdf", "txt"],
            accept_multiple_files=True,
        )
        b1, b2, b3 = st.columns(3)
        read = b1.button(
            "Lire les tickets déposés", type="primary", icon=":material/document_scanner:",
            width="stretch", disabled=not uploads,
        )
        example = b2.button(
            "Exemple : 12 tickets de test", icon=":material/science:", width="stretch",
            help="Les tickets français générés du dépôt (qualité scan), avec 30 clients.",
        )
        clear = b3.button("Vider le bilan", icon=":material/delete:", width="stretch", disabled=not tickets)
    if clear:
        tickets.clear()
    if read and uploads:
        with st.spinner(f"Lecture de {len(uploads)} ticket(s)…"):
            for ticket in read_tickets([(upload.name, upload.getvalue()) for upload in uploads]):
                remember_ticket(ticket)
    if example:
        files = sorted(TEST_RECEIPTS.glob("ticket_*_scan.jpg"))
        with st.spinner(f"Lecture de {len(files)} tickets de test…"):
            for ticket in read_tickets([(path.name, path.read_bytes()) for path in files]):
                remember_ticket(ticket, record=False)  # exemple : hors historique
        if not st.session_state.get("clients"):
            st.session_state["clients"] = clients = 30

    if not tickets:
        st.info(
            "Aucun ticket pour l'instant : lisez-en dans la page Tickets, déposez-en ci-dessus "
            "ou essayez l'exemple.",
            icon=":material/info:",
        )
        history_section()
        footer()
        return

    summary = summarize(int(clients), list(tickets.values()))
    money = lambda amount: format_money(amount, summary.currency)
    section("Indicateurs")
    m1, m2, m3, m4 = st.columns(4)
    kpi(m1, "Taux de conversion",
        f"{summary.conversion:.0%}" if summary.conversion is not None else "—",
        f"{summary.tickets} achat(s) pour {summary.clients} client(s)")
    kpi(m2, "Panier moyen", money(summary.basket) if summary.basket is not None else "—", "par ticket")
    kpi(m3, "Chiffre d'affaires", money(summary.revenue), f"TVA {money(summary.vat)}")
    kpi(m4, "Totaux vérifiés", f"{summary.proven_totals}/{summary.tickets}", "par les articles ou le paiement")
    if summary.conversion is not None and summary.conversion > 1:
        st.warning(
            "Plus de tickets que de clients comptés : des clients n'ont pas été vus par la "
            "caméra (de dos, hors champ), ou les tickets ne sont pas de la même période."
        )
    if summary.clients == 0:
        st.caption("Indiquez le nombre de clients pour obtenir le taux de conversion.")
    if summary.unread_totals:
        st.warning(f"{summary.unread_totals} ticket(s) sans total lisible : hors chiffre d'affaires.")

    st.write("")
    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown("**Tickets du bilan**")
        st.dataframe(
            [
                {
                    "Fichier": ticket.name,
                    "Société": ticket.company or "—",
                    "Date": ticket.date or "—",
                    "Total": ticket.total,
                    "Paiement": PAYMENT_LABELS.get(ticket.payment or "", ticket.payment or "—"),
                    "Vérifié": "✓" if ticket.proven else "",
                }
                for ticket in tickets.values()
            ],
            width="stretch",
            hide_index=True,
            column_config={"Total": st.column_config.NumberColumn("Total", format="%.2f")},
        )
    with right:
        st.markdown("**Moyens de paiement**")
        bars(
            [
                (PAYMENT_LABELS.get(name, name.capitalize()), count / summary.tickets, f"{count} ticket(s)")
                for name, count in summary.payments.items()
            ],
            "{:.0%}",
        )
    passages = st.session_state.get("passages")
    gif = st.session_state.get("demo_gif")
    if passages or (gif and Path(gif).is_file()):
        section("Dernière analyse vidéo")
        left, right = st.columns([3, 2])
        if gif and Path(gif).is_file():
            with left.container(border=True):
                st.image(gif, caption="Vidéo de démonstration analysée (ligne de comptage en cyan)")
        if passages:
            card(
                right, "🚪", "Entrées et sorties",
                f"<p><b>{passages[0]}</b> entrée(s) et <b>{passages[1]}</b> sortie(s) à la ligne "
                "de comptage. Le nombre de clients est le nombre de personnes distinctes : "
                "une personne qui ressort et revient n'est comptée qu'une fois.</p>",
            )
    history_section()
    footer()


def history_section() -> None:
    """Historique SQLite : bilan par jour, affluence par heure, export Excel."""
    with closing(history.connect(history_path())) as connection:
        if history.is_empty(connection):
            st.caption(
                "Historique vide : chaque analyse de la page Clients et chaque ticket lu y sont "
                "ajoutés, pour suivre le magasin jour après jour."
            )
            return
        days = history.daily_summary(connection)
        hourly = history.hourly_traffic(connection)
        try:
            export, export_name = history.to_excel(connection), "historique_point_de_vente.xlsx"
        except ImportError:  # openpyxl absent : export CSV du bilan par jour
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(days[0]))
            writer.writeheader()
            writer.writerows(days)
            export, export_name = buffer.getvalue().encode("utf-8-sig"), "historique_par_jour.csv"
    section("Historique du point de vente")
    busiest = max(hourly, key=hourly.get)
    total_visits = sum(hourly.values())
    m1, m2, m3, m4 = st.columns(4)
    kpi(m1, "Jours suivis", len(days), f"du {days[-1]['Jour']} au {days[0]['Jour']}")
    kpi(m2, "Clients", sum(row["Clients"] for row in days), "toutes analyses")
    kpi(m3, "Chiffre d'affaires", format_money(sum(row["Chiffre d'affaires"] for row in days)), "tous tickets")
    kpi(m4, "Heure de pointe", f"{busiest} h – {busiest + 1} h" if total_visits else "—",
        f"{hourly[busiest]} arrivée(s)" if total_visits else "")
    st.write("")
    left, right = st.columns([3, 2])
    with_entries = any(row["Entrées"] is not None for row in days)
    with left.container(border=True):
        st.markdown("**Bilan par jour**")
        st.dataframe(
            [
                {
                    **{key: value for key, value in row.items() if key != "Entrées" or with_entries},
                    "Conversion": None if row["Conversion"] is None else row["Conversion"] * 100,
                }
                for row in days
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "Chiffre d'affaires": st.column_config.NumberColumn(format="%.2f"),
                "Panier moyen": st.column_config.NumberColumn(format="%.2f"),
                "Conversion": st.column_config.NumberColumn(format="%.0f %%"),
            },
        )
    with right.container(border=True):
        st.markdown("**Affluence par heure** (arrivées de clients)")
        hours = [hour for hour, count in hourly.items() if count] or [12]
        span = range(max(0, min(hours) - 1), min(24, max(hours) + 2))
        st.bar_chart(
            {"Heure": [f"{hour:02d} h" for hour in span], "Arrivées": [hourly[hour] for hour in span]},
            x="Heure", y="Arrivées", color="#22D3EE", height=260,
        )
    b1, b2, _spacer = st.columns([1, 1, 2])
    b1.download_button(
        "Exporter l'historique", export, file_name=export_name, icon=":material/download:", width="stretch"
    )
    if not st.session_state.get("demo") and b2.button(
        "Effacer l'historique", icon=":material/delete_forever:", width="stretch"
    ):
        with closing(history.connect(history_path())) as connection:
            history.clear(connection)
        st.rerun()


# ---------------------------------------------------------------------------
# Démonstration en un clic
# ---------------------------------------------------------------------------


def run_demo() -> None:
    """Vidéo de démo + 12 tickets de test : tout le tableau de bord sans manipulation.

    1. Analyse réelle de la scène publique (deux visages d'OpenCV), avec la
       ligne de comptage ; 2. lecture réelle des 12 tickets de test par l'OCR ;
    3. une semaine simulée dans une base à part (``frontend/data/demo.sqlite``)
       pour montrer l'historique et l'affluence par heure.
    """
    work = Path(tempfile.mkdtemp(prefix="demo_"))
    line = {"enabled": True, "orientation": "vertical", "position": 0.8, "entry_direction": "right_to_left"}
    with st.status("Démonstration en cours…", expanded=True) as status:
        st.write("1/3 · Analyse de la vidéo de démonstration (suivi + ligne de comptage)…")
        outputs, process = analyze(work, "scene", line=line)
        if process.returncode != 0:
            status.update(label="La démonstration a échoué", state="error")
            show_log(process)
            return
        stem = "yunet_kcf"
        summary = person_summary(read_csv_rows(outputs / f"{stem}_people.csv"))
        passages = read_csv_rows(outputs / f"{stem}_passages.csv")
        gif = video_to_gif(outputs / f"{stem}.mp4", outputs / f"{stem}.gif", max_frames=300)
        st.write(f"2/3 · Lecture des tickets de test ({len(summary)} personne(s) suivie(s))…")
        files = sorted(TEST_RECEIPTS.glob("ticket_*_scan.jpg"))
        tickets = read_tickets([(path.name, path.read_bytes()) for path in files])
        st.write("3/3 · Historique d'exemple (une semaine simulée)…")
        with closing(history.connect(history.DEMO_PATH)) as connection:
            history.fill_demo(connection, tickets, summary, datetime.now())
        status.update(label="Démonstration prête", state="complete")
    st.session_state.update(
        demo=True,
        tickets={ticket.name: ticket for ticket in tickets},
        clients=len(summary) + 28,
        passages=(
            sum(row["sens"] == "entree" for row in passages),
            sum(row["sens"] == "sortie" for row in passages),
        ),
        demo_gif=str(gif) if gif else None,
    )
    st.switch_page(PAGES["bilan"])

# ---------------------------------------------------------------------------
# Page 4 : résultats et méthode
# ---------------------------------------------------------------------------


def results_page() -> None:
    """Mesures, comparaison des variantes et limites."""
    inject_css()
    hero(
        "Évaluation",
        "Résultats mesurés",
        "Chiffres obtenus sur des données réelles annotées, pas sur des exemples choisis. "
        "Chaque composant a été retiré un par un pour mesurer son apport.",
        small=True,
    )
    section("Suivi : vidéo réelle annotée image par image")
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "IDF1", "0,74", "identités justes (1 = parfait)")
    kpi(k2, "MOTA", "0,87", "précision globale du suivi")
    kpi(k3, "Vitesse", "15 i/s", "webcam, processeur seul")
    kpi(k4, "Personnes", "3 / 4", "comptées / réelles")
    st.write("")
    bars(
        [
            ("Système complet", 0.74, "3 personnes comptées"),
            ("Sans recollage des pistes", 0.675, "5 personnes comptées"),
            ("Sans ré-identification", 0.541, "14 personnes comptées"),
            ("Couleurs au lieu de SFace", 0.438, "5 personnes comptées"),
        ],
        "{:.2f}",
    )
    st.caption(
        "IDF1 sur une vidéo réelle de 4 personnes, vérité terrain annotée à la main. "
        "Sans ré-identification, une même personne reçoit un nouveau numéro à chaque "
        "retour (14 « personnes » au lieu de 4)."
    )
    section("Lecture de tickets : 200 tickets réels (SROIE)")
    bars(
        [
            ("Date", 0.95, ""),
            ("Total", 0.89, ""),
            ("Société", 0.76, ""),
            ("Adresse", 0.54, "adresse complète mot pour mot"),
        ],
        "{:.0%}",
    )
    section("Tickets français générés : 12 tickets × 3 qualités")
    bars(
        [
            ("Scan net", 1.0, "société, date, total, paiement : tous justes"),
            ("Photo de téléphone", 1.0, "inclinaison, flou, éclairage inégal"),
            ("Image WhatsApp : total", 0.92, "340 px de large, encre pâle, JPEG 25"),
            ("Image WhatsApp : date", 0.83, "date laissée vide plutôt que fausse"),
        ],
        "{:.0%}",
    )
    st.caption(
        "Tickets fabriqués avec leur vérité (scripts/make_test_receipts.py). Sur les "
        "images WhatsApp, la date passe de 17 % à 83 % grâce à la réparation des chiffres "
        "confondus avec 0, et le total est prouvé par « espèces − monnaie rendue »."
    )
    section("Limites connues")
    st.markdown(
        "- Une personne vue de profil ou de très loin peut recevoir un nouveau numéro.\n"
        "- L'OCR ne lit que le texte **imprimé** (français, anglais ; arabe en option, "
        "moins fiable) ; pas l'écriture manuscrite.\n"
        "- La ligne de comptage ne voit que les visages : une personne de dos qui la "
        "franchit n'est pas comptée.\n"
        "- Le floutage suit les visages détectés : un visage manqué (tête baissée) "
        "reste visible quelques images.\n"
        "- Une image très petite ou très compressée perd des chiffres : le total est "
        "alors retrouvé par le calcul quand c'est possible, sinon signalé."
    )
    section("Vie privée")
    st.markdown(
        "Les empreintes de visage restent en mémoire pendant l'analyse et ne sont jamais "
        "enregistrées ni envoyées. Une vraie installation dans un magasin demanderait "
        "une information des clients et le respect du RGPD (donnée biométrique)."
    )
    footer()


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

PAGES = {
    "accueil": st.Page(home_page, title="Accueil", icon=":material/home:", default=True),
    "clients": st.Page(face_page, title="Clients", icon=":material/groups:", url_path="clients"),
    "tickets": st.Page(ocr_page, title="Tickets", icon=":material/receipt_long:", url_path="tickets"),
    "bilan": st.Page(store_page, title="Bilan", icon=":material/storefront:", url_path="bilan"),
    "resultats": st.Page(
        results_page, title="Résultats", icon=":material/insights:", url_path="resultats"
    ),
}


def main() -> None:
    """Mise en page générale : navigation en haut de page."""
    st.set_page_config(
        page_title="Projet vision · point de vente",
        page_icon=str(ASSETS / "logo_icone.png"),
        layout="wide",
    )
    st.logo(str(ASSETS / "logo_sombre.png"), icon_image=str(ASSETS / "logo_icone.png"), size="large")
    st.navigation(list(PAGES.values()), position="top").run()


if __name__ == "__main__":
    main()
