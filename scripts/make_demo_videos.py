"""Fabrique les vidéos de démonstration pour la soutenance (MP4 H.264, 1280x720).

Vidéos produites dans le dossier ``--out`` :

1. ``1_suivi_demo.mp4`` : séquence de démonstration (visages publics d'OpenCV),
   chaque visage garde son numéro, y compris après être sorti de l'image.
2. ``2_suivi_webcam.mp4`` : une vraie vidéo (``--webcam``), si elle est donnée.
   Elle contient des visages réels : elle n'est jamais mise dans le dépôt.
3. ``3_ocr_tickets.mp4`` : lecture de tickets, ligne par ligne, puis la fiche
   extraite et le contrôle du total.
4. ``4_interface.mp4`` : les pages de l'interface (captures de
   http://localhost:8501, qui doit tourner).
5. ``0_presentation_complete.mp4`` : les vidéos précédentes à la suite.

Usage, depuis la racine du dépôt :

    python scripts/make_demo_videos.py --out ../Videos_soutenance
    python scripts/make_demo_videos.py --out ../Videos_soutenance --webcam session.avi \\
        --ticket mon_ticket.jpg

Les deux applications sont appelées par leur ``main.py`` (sous-processus),
comme dans l'interface : leurs paquets ``src`` ne peuvent pas cohabiter.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FACE_DIR = ROOT / "backend" / "face_tracking"
OCR_DIR = ROOT / "backend" / "ocr_extraction"
WIDTH, HEIGHT, FPS = 1280, 720, 25
BACKGROUND = (11, 16, 32)  # RGB, comme l'interface
ACCENT = (124, 92, 255)
CYAN = (34, 211, 238)
TEXT = (230, 233, 242)
MUTED = (148, 163, 184)
FONT_FILES = {
    "regular": ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    "bold": ("C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    "mono": ("C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
}
FIELD_LABELS = {
    "company": "Société",
    "date": "Date",
    "address": "Adresse",
    "vat": "TVA",
    "payment_method": "Paiement",
    "currency": "Devise",
}
PAYMENT = {"card": "Carte", "cash": "Espèces", "cheque": "Chèque", "mobile": "Mobile"}
SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£", "MAD": "DH", "MYR": "RM"}


def money(amount: object, currency: str = "") -> str:
    """Montant à la française : ``35,69 €``."""
    try:
        text = f"{float(amount):,.2f}".replace(",", " ").replace(".", ",")  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(amount)
    symbol = SYMBOLS.get(currency.upper(), currency)
    return f"{symbol} {text}" if symbol in {"$", "£", "RM"} else f"{text} {symbol}".strip()


# ---------------------------------------------------------------------------
# Dessin
# ---------------------------------------------------------------------------


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    """Police avec accents (cv2.putText ne sait pas écrire « é »)."""
    for path in FONT_FILES[kind]:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def gradient_background() -> Image.Image:
    """Fond sombre avec un halo violet et cyan."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow1 = np.exp(-(((x - 1050) / 420) ** 2 + ((y - 80) / 300) ** 2))[..., None]
    glow2 = np.exp(-(((x - 150) / 500) ** 2 + ((y - 700) / 300) ** 2))[..., None]
    base = np.array(BACKGROUND, np.float32)[None, None, :]
    image = base + glow1 * np.array([20, 60, 80]) + glow2 * np.array([50, 30, 110])
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))


BACKDROP = None


def backdrop() -> Image.Image:
    """Fond commun, calculé une fois."""
    global BACKDROP
    if BACKDROP is None:
        BACKDROP = gradient_background()
    return BACKDROP.copy()


def title_card(kicker: str, title: str, subtitle: str, seconds: float = 3.5) -> list[np.ndarray]:
    """Carton de titre, avec apparition en fondu."""
    image = backdrop()
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((90, 250, 98, 470), radius=4, fill=ACCENT)
    draw.text((125, 250), kicker.upper(), font=font("bold", 24), fill=CYAN)
    draw.text((122, 290), title, font=font("bold", 58), fill=(255, 255, 255))
    y = 385
    for line in wrap(subtitle, font("regular", 28), 1000):
        draw.text((125, y), line, font=font("regular", 28), fill=TEXT)
        y += 40
    return fade(to_bgr(image), seconds)


def wrap(text: str, face: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Coupe un texte en lignes qui tiennent dans ``width`` pixels."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if face.getlength(trial) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def to_bgr(image: Image.Image) -> np.ndarray:
    """PIL RGB -> tableau OpenCV BGR."""
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def fade(frame: np.ndarray, seconds: float, fade_s: float = 0.5) -> list[np.ndarray]:
    """Image fixe avec fondu d'entrée et de sortie."""
    total = int(seconds * FPS)
    ramp = max(1, int(fade_s * FPS))
    frames = []
    for index in range(total):
        alpha = min(1.0, (index + 1) / ramp, (total - index) / ramp)
        frames.append((frame.astype(np.float32) * alpha).astype(np.uint8))
    return frames


def fit(frame: np.ndarray, box: tuple[int, int]) -> np.ndarray:
    """Redimensionne en gardant les proportions pour tenir dans ``box``."""
    height, width = frame.shape[:2]
    scale = min(box[0] / width, box[1] / height)
    return cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def caption_frame(frame: np.ndarray, caption: str, kicker: str) -> np.ndarray:
    """Place une image de la vidéo au centre, avec un bandeau de légende."""
    canvas = backdrop()
    draw = ImageDraw.Draw(canvas)
    draw.text((40, 22), kicker.upper(), font=font("bold", 20), fill=CYAN)
    draw.text((40, 650), caption, font=font("regular", 26), fill=TEXT)
    video = fit(frame, (1200, 580))
    out = to_bgr(canvas)
    y = 58 + (580 - video.shape[0]) // 2
    x = (WIDTH - video.shape[1]) // 2
    out[y : y + video.shape[0], x : x + video.shape[1]] = video
    cv2.rectangle(out, (x - 2, y - 2), (x + video.shape[1] + 1, y + video.shape[0] + 1), (90, 70, 60), 2)
    return out


def ffmpeg() -> str | None:
    """FFmpeg portable (``pip install imageio-ffmpeg``) ou celui du système."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


def write_video(frames: Iterable[np.ndarray], path: Path) -> Path:
    """Encode en MP4 H.264 (lisible par PowerPoint, VLC, téléphones, navigateurs).

    Les images sont écrites au fil de l'eau (une longue vidéo ne tient pas en
    mémoire : 2,7 Mo par image) dans un MJPEG intermédiaire, puis FFmpeg le
    convertit en H.264 (x264, qualité CRF 23, ``faststart``). Sans FFmpeg, la
    vidéo reste en MPEG-4 (plus lourde, moins compatible).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder = ffmpeg()
    temporary = path.with_suffix(".tmp.avi") if encoder else path
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if encoder else "mp4v"))
    writer = cv2.VideoWriter(str(temporary), fourcc, FPS, (WIDTH, HEIGHT))
    count = 0
    for frame in frames:
        writer.write(frame)
        count += 1
    writer.release()
    if encoder:
        subprocess.run(
            [encoder, "-y", "-loglevel", "error", "-i", str(temporary), "-c:v", "libx264",
             "-preset", "medium", "-crf", "23",
             # Plage de couleurs « TV » : le MJPEG est en plage pleine (yuvj), que
             # PowerPoint et certains lecteurs affichent mal.
             "-vf", "scale=in_range=full:out_range=limited,format=yuv420p",
             "-color_range", "tv", "-movflags", "+faststart",
             str(path)],
            check=True,
        )
        temporary.unlink()
    size = path.stat().st_size / 1e6
    print(f"  {path.name} : {count / FPS:.0f} s, {size:.1f} Mo")
    return path


# ---------------------------------------------------------------------------
# Vidéos de suivi
# ---------------------------------------------------------------------------


def face_patch(path: Path, box: tuple[int, int, int, int], height: int) -> np.ndarray:
    """Recadre une tête (avec marge) et la met à la hauteur voulue."""
    x, y, w, h = box
    crop = cv2.imread(str(path))[y : y + h, x : x + w]
    return cv2.resize(crop, (int(w * height / h), height), interpolation=cv2.INTER_CUBIC)


def build_demo_clip(path: Path, seconds: float = 12.0) -> Path:
    """Scène de démonstration : A reste, B entre, sort de l'image puis revient.

    Deux visages publics des exemples d'OpenCV (lena, messi5). B doit
    retrouver son numéro à son retour : c'est la ré-identification (SFace).
    """
    samples = FACE_DIR / "data" / "samples"
    person_a = face_patch(samples / "lena.jpg", (180, 150, 200, 260), 200)
    person_b = face_patch(samples / "messi5.jpg", (205, 72, 72, 82), 200)
    width, height, fps = 960, 540, 25
    y, x = np.mgrid[0:height, 0:width]
    room = np.dstack([40 + 30 * y / height, 45 + 20 * x / width, 55 + 25 * y / height])
    room = room.astype(np.uint8)
    cv2.rectangle(room, (0, 430), (width, height), (60, 70, 80), -1)  # sol
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    total = int(seconds * fps)
    for index in range(total):
        t = index / fps
        frame = room.copy()
        # A : à gauche, avance très lentement, ne croise jamais B.
        ax = int(90 + 10 * t)
        frame[170 : 170 + person_a.shape[0], ax : ax + person_a.shape[1]] = person_a
        # B : entre par la droite (1-3 s), s'arrête, ressort à droite (4,5-5,6 s),
        # absent 2 s, revient par la droite (7,5-9 s) et reste.
        parked = 600
        if 1.0 <= t < 3.0:
            bx = int(width - (width - parked) * (t - 1.0) / 2.0)
        elif 3.0 <= t < 4.5 or t >= 9.0:
            bx = parked
        elif 4.5 <= t < 5.6:
            bx = int(parked + (width - parked) * (t - 4.5) / 1.1)
        elif 7.5 <= t < 9.0:
            bx = int(width - (width - parked) * (t - 7.5) / 1.5)
        else:
            bx = width  # hors de l'image
        right = min(bx + person_b.shape[1], width)
        if right - bx > 40:
            frame[150 : 150 + person_b.shape[0], bx:right] = person_b[:, : right - bx]
        writer.write(frame)
    writer.release()
    return path


def run_face(source: str, work: Path, extra: list[str] | None = None) -> Path:
    """Lance le suivi et rend le chemin de la vidéo annotée."""
    config = yaml.safe_load((FACE_DIR / "config" / "config.yaml").read_text(encoding="utf-8"))
    config["paths"]["outputs_dir"] = str(work)
    config["inference"]["record_raw"] = False
    config_path = work / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    command = [
        sys.executable, "main.py", "--config", str(config_path), "--source", source,
        "--detector", "yunet", "--save", "--no-display", *(extra or []),
    ]
    subprocess.run(command, cwd=FACE_DIR, check=True, capture_output=True)
    return work / "yunet_kcf.mp4"


def read_frames(path: Path, max_frames: int = 0) -> Iterator[np.ndarray]:
    """Images d'une vidéo, une à une."""
    capture = cv2.VideoCapture(str(path))
    count = 0
    while not max_frames or count < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        count += 1
        yield frame
    capture.release()


def tracking_video(source: str, out: Path, kicker: str, title: str, subtitle: str, caption: str,
                   extra: list[str] | None = None, max_frames: int = 0) -> Path:
    """Carton de titre + vidéo annotée légendée."""
    def body(annotated: Path) -> Iterator[np.ndarray]:
        last = None
        for frame in read_frames(annotated, max_frames):
            last = caption_frame(frame, caption, kicker)
            yield last
        if last is not None:
            yield from [last] * FPS  # dernière image tenue une seconde
        heat = annotated.with_name("yunet_kcf_heatmap.png")
        if heat.is_file():  # zones chaudes : où les clients sont restés
            frame = caption_frame(
                cv2.imread(str(heat)), "Zones chaudes : plus c'est jaune, plus on y reste", kicker
            )
            yield from fade(frame, 3.5)

    with tempfile.TemporaryDirectory() as folder:
        annotated = run_face(source, Path(folder), extra)
        return write_video(chain(title_card(kicker, title, subtitle), body(annotated)), out)


# ---------------------------------------------------------------------------
# Vidéo OCR
# ---------------------------------------------------------------------------

OCR_HELPER = r"""
import json, sys
import cv2
from src.data_loader import read_image
from src.extraction_rules import repair_lines
from src.extractor import InformationExtractor
from src.utils import load_config

extractor = InformationExtractor(load_config())
image = read_image(sys.argv[1])
prepared = extractor.preprocessor.apply(image)
cv2.imwrite(sys.argv[2], prepared)
_raw, lines = extractor._engine().extract(prepared)
result = extractor.extract_image(image, source=sys.argv[1])
print(json.dumps({
    "lines": [[line.x, line.y, line.w, line.h, line.text] for line in repair_lines(lines)],
    "fields": {name: {"value": field.value, "evidence": field.evidence}
               for name, field in result.fields.items()},
    "checks": result.checks,
}))
"""


def read_ticket(path: Path, work: Path) -> tuple[np.ndarray, dict]:
    """Lance l'OCR sur un ticket : image prétraitée, lignes et fiche."""
    prepared = work / f"{path.stem}_prepared.png"
    process = subprocess.run(
        [sys.executable, "-c", OCR_HELPER, str(path), str(prepared)],
        cwd=OCR_DIR, check=True, capture_output=True, text=True, encoding="utf-8",
    )
    data = json.loads(process.stdout.strip().splitlines()[-1])
    return cv2.cvtColor(cv2.imread(str(prepared), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR), data


def ticket_frames(image: np.ndarray, data: dict, label: str) -> list[np.ndarray]:
    """Lignes encadrées une à une, puis fiche extraite à droite."""
    scale = min(560 / image.shape[1], 640 / image.shape[0])
    shown = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ox, oy = 40 + (560 - shown.shape[1]) // 2, 60 + (640 - shown.shape[0]) // 2
    lines = data["lines"]
    fields = data["fields"]
    frames: list[np.ndarray] = []

    def panel(boxes: int, shown_fields: int) -> np.ndarray:
        canvas = backdrop()
        draw = ImageDraw.Draw(canvas)
        draw.text((40, 20), f"LECTURE DE TICKET · {label.upper()}", font=font("bold", 20), fill=CYAN)
        right = 660
        draw.text((right, 60), "Fiche extraite", font=font("bold", 34), fill=(255, 255, 255))
        if shown_fields >= 1:
            total = fields.get("total", {})
            currency = fields.get("currency", {}).get("value") or ""
            draw.rounded_rectangle((right, 115, 1240, 235), radius=18, fill=(40, 34, 90), outline=ACCENT, width=2)
            draw.text((right + 22, 128), "TOTAL PAYÉ", font=font("bold", 18), fill=(199, 210, 254))
            value = money(total.get("value"), currency) if total.get("value") else "non trouvé"
            draw.text((right + 22, 152), value, font=font("bold", 48), fill=(255, 255, 255))
        y = 255
        names = [name for name in FIELD_LABELS if name in fields]
        for index, name in enumerate(names[: max(0, shown_fields - 1)]):
            value = fields[name]["value"]
            if name == "payment_method" and value:
                value = PAYMENT.get(value, value)
            elif name == "vat" and value:
                value = money(value)
            elif name == "date" and value and len(str(value)) == 10:
                year, month, day = str(value).split("-")
                value = f"{day}/{month}/{year}"
            text = str(value) if value not in (None, "") else "—"
            draw.text((right, y), FIELD_LABELS[name], font=font("bold", 18), fill=MUTED)
            line = wrap(text, font("regular", 24), 560)[:1] or ["—"]
            draw.text((right + 150, y - 4), line[0], font=font("regular", 24), fill=TEXT)
            y += 44
            del index
        if shown_fields > len(names):
            checks = data.get("checks") or {}
            ok = checks.get("status") == "ok"
            message = checks.get("message") or ""
            colour = (52, 211, 153) if ok else (251, 191, 36)
            draw.rounded_rectangle((right, y + 10, 1240, y + 90), radius=14, outline=colour, width=2)
            if ok and checks.get("source") == "paiement":
                head = "Total prouvé par le paiement"
            else:
                head = "Ticket cohérent" if ok else "À vérifier"
            draw.text((right + 16, y + 18), head, font=font("bold", 22), fill=colour)
            for row, part in enumerate(wrap(message, font("regular", 17), 540)[:2]):
                draw.text((right + 16, y + 48 + row * 20), part, font=font("regular", 17), fill=TEXT)
        out = to_bgr(canvas)
        out[oy : oy + shown.shape[0], ox : ox + shown.shape[1]] = shown
        for x, y0, w, h, _text in lines[:boxes]:
            p1 = (int(ox + x * scale) - 3, int(oy + y0 * scale) - 2)
            p2 = (int(ox + (x + w) * scale) + 3, int(oy + (y0 + h) * scale) + 2)
            cv2.rectangle(out, p1, p2, (238, 211, 34), 2)
        return out

    step = max(1, int(0.12 * FPS))
    for count in range(1, len(lines) + 1):
        frames += [panel(count, 0)] * step
    field_count = len([name for name in FIELD_LABELS if name in fields]) + 2
    for shown_fields in range(1, field_count + 1):
        frames += [panel(len(lines), shown_fields)] * int(0.45 * FPS)
    frames += [panel(len(lines), field_count)] * (3 * FPS)
    return frames


def ocr_video(tickets: list[tuple[Path, str]], out: Path) -> Path:
    """Carton + un passage par ticket."""
    frames = title_card(
        "Démo 2",
        "Lecture automatique de tickets",
        "Le texte est lu ligne par ligne (Tesseract), puis rangé dans une fiche. "
        "Le total est contrôlé : articles = total, espèces − monnaie = total.",
    )
    with tempfile.TemporaryDirectory() as folder:
        for path, label in tickets:
            image, data = read_ticket(path, Path(folder))
            frames += ticket_frames(image, data, label)
    return write_video(frames, out)


# ---------------------------------------------------------------------------
# Vidéo de l'interface
# ---------------------------------------------------------------------------


def chrome() -> str | None:
    """Chemin de Chrome ou d'Edge, pour les captures de l'interface."""
    for path in (
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
        shutil.which("google-chrome") or "",
    ):
        if path and Path(path).is_file():
            return path
    return None


def interface_video(out: Path, url: str) -> Path | None:
    """Défilement lent de chaque page de l'interface."""
    browser = chrome()
    if browser is None:
        print("  Chrome/Edge introuvable : vidéo de l'interface ignorée.")
        return None
    pages = [("", "Accueil : le projet en un coup d'œil"),
             ("clients", "Clients : webcam, vidéo, photo ou démonstration"),
             ("tickets", "Tickets : déposer une photo ou un PDF"),
             ("bilan", "Bilan : taux de conversion, panier moyen, chiffre d'affaires"),
             ("resultats", "Résultats : mesures sur données réelles annotées")]
    frames = title_card("Démo 3", "L'interface", "Une application web locale : tout le calcul reste sur l'ordinateur.")
    with tempfile.TemporaryDirectory() as folder:
        for page, caption in pages:
            shot = Path(folder) / f"{page or 'accueil'}.png"
            image = None
            for attempt in range(8):
                subprocess.run(
                    [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                     "--window-size=1440,1800", f"--virtual-time-budget={30000 + 15000 * (attempt % 3)}",
                     f"--user-data-dir={folder}/profile{attempt}", f"--screenshot={shot}",
                     f"{url}/{page}"],
                    check=False, capture_output=True, timeout=240,
                )
                image = cv2.imread(str(shot))
                # Page chargée = thème sombre ET contenu. Une capture claire est le
                # squelette gris du chargement ; une capture sombre et unie, une
                # page pas encore dessinée : dans les deux cas, on recommence.
                text = None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 150
                if image is not None and float(image.mean()) < 90 and int(text.sum()) > 3000:
                    rows = np.where(text.sum(axis=1) > 0)[0]  # lignes contenant du texte
                    image = image[: min(image.shape[0], int(rows[-1]) + 60)]  # sans le vide du bas
                    break
                image = None
            if image is None:
                print(f"  page {page or 'accueil'} : capture impossible (interface lancée ?)")
                continue
            # Défilement vertical lent sur la page entière.
            view = int(image.shape[1] * 580 / 1200)
            steps = int(4.5 * FPS)
            travel = max(0, image.shape[0] - view)
            for index in range(steps):
                top = int(travel * index / max(steps - 1, 1))
                frames.append(caption_frame(image[top : top + view], caption, "Interface"))
    return write_video(frames, out)


# ---------------------------------------------------------------------------


def main() -> int:
    """Point d'entrée."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Dossier des vidéos (hors du dépôt).")
    parser.add_argument("--webcam", help="Vraie vidéo à annoter (reste locale).")
    parser.add_argument("--ticket", action="append", default=[], help="Ticket à lire (répétable).")
    parser.add_argument("--url", default="http://localhost:8501", help="Adresse de l'interface.")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Vidéos dans {out}")
    made: list[Path] = []
    with tempfile.TemporaryDirectory() as folder:
        clip = build_demo_clip(Path(folder) / "scene.avi")
        made.append(
            tracking_video(
                str(clip), out / "1_suivi_demo.mp4", "Démo 1",
                "Compter et suivre les clients",
                "Deux personnes. La seconde sort de l'image puis revient : elle "
                "retrouve son numéro grâce à l'empreinte de son visage (SFace).",
                "Cadre plein = visage détecté · ID ? = visage à l'essai · le n° 2 revient en n° 2",
            )
        )
    if args.webcam:
        made.append(
            tracking_video(
                str(Path(args.webcam).resolve()), out / "2_suivi_webcam.mp4", "Démo 1 bis",
                "Sur une vraie webcam",
                "Deux personnes devant un PC portable, sans carte graphique : chacune garde "
                "son numéro, même après être sortie de l'image.",
                "Vidéo réelle · YuNet + KCF + SFace · environ 15 images par seconde",
                extra=["--min-face", "60"],
            )
        )
    samples = OCR_DIR / "data" / "test_receipts"
    tickets = [(Path(path).resolve(), "votre ticket") for path in args.ticket]
    tickets += [(samples / "ticket_00_photo.jpg", "photo de téléphone"),
                (samples / "ticket_03_whatsapp.jpg", "image compressée")]
    made.append(ocr_video([item for item in tickets if item[0].is_file()], out / "3_ocr_tickets.mp4"))
    interface = interface_video(out / "4_interface.mp4", args.url)
    if interface is not None:
        made.append(interface)
    write_video(
        chain.from_iterable(read_frames(path) for path in made),
        out / "0_presentation_complete.mp4",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
