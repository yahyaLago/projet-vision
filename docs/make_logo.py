"""Dessine le logo du projet (icône et logo avec le nom), sans dépendance externe.

Usage, depuis la racine du dépôt :  python docs/make_logo.py

L'icône : un œil (la vision par ordinateur) dans les quatre coins d'un cadre de
détection, comme ceux qui entourent les visages suivis, sur le dégradé violet →
cyan de l'interface. Dessin 4 fois plus grand puis réduit, pour des bords lisses.

Fichiers écrits :
- frontend/assets/logo_icone.png         icône carrée (onglet du navigateur, menu)
- frontend/assets/logo_sombre.png        icône + nom, texte clair (interface, diaporama)
- docs/images/logos/logo_clair.png        icône + nom, texte foncé (rapport imprimé)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIOLET, CYAN, NAVY, WHITE = (124, 92, 255), (34, 211, 238), (11, 16, 32), (255, 255, 255)
BOLD = "C:/Windows/Fonts/segoeuib.ttf"
REGULAR = "C:/Windows/Fonts/segoeui.ttf"


def icon(size: int = 512) -> Image.Image:
    big = size * 4
    # Dégradé diagonal violet → cyan.
    gradient = Image.new("RGB", (big, big))
    pixels = gradient.load()
    for y in range(big):
        for x in range(big):
            t = (x + y) / (2 * big)
            pixels[x, y] = tuple(int(VIOLET[i] + (CYAN[i] - VIOLET[i]) * t) for i in range(3))
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=big // 4.5, fill=255)
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    image.paste(gradient, (0, 0), mask)
    draw = ImageDraw.Draw(image)

    # Coins du cadre de détection.
    margin, arm, width = big * 0.17, big * 0.17, int(big * 0.045)
    low, high = margin, big - margin
    for cx, cy, dx, dy in ((low, low, 1, 1), (high, low, -1, 1), (low, high, 1, -1), (high, high, -1, -1)):
        draw.line((cx, cy, cx + dx * arm, cy), fill=WHITE, width=width)
        draw.line((cx, cy, cx, cy + dy * arm), fill=WHITE, width=width)
        draw.ellipse((cx - width / 2, cy - width / 2, cx + width / 2, cy + width / 2), fill=WHITE)

    # Œil : amande blanche, iris marine, anneau cyan, reflet.
    c = big / 2
    eye_w, eye_h = big * 0.50, big * 0.30
    eye = Image.new("L", (big, big), 0)
    eye_draw = ImageDraw.Draw(eye)
    # Amande = intersection de deux grands disques.
    radius = (eye_w**2 / 4 + eye_h**2 / 4) / eye_h
    top = Image.new("L", (big, big), 0)
    ImageDraw.Draw(top).ellipse((c - radius, c + eye_h / 2 - 2 * radius, c + radius, c + eye_h / 2), fill=255)
    eye_draw.ellipse((c - radius, c - eye_h / 2, c + radius, c - eye_h / 2 + 2 * radius), fill=255)
    eye = Image.fromarray(np.minimum(np.array(eye), np.array(top)))
    image.paste(WHITE, (0, 0), eye)
    iris = big * 0.115
    draw.ellipse((c - iris, c - iris, c + iris, c + iris), fill=NAVY)
    ring = int(big * 0.022)
    draw.ellipse((c - iris, c - iris, c + iris, c + iris), outline=CYAN, width=ring)
    pupil = big * 0.045
    draw.ellipse((c - pupil, c - pupil, c + pupil, c + pupil), fill=(30, 27, 75))
    shine = big * 0.03
    draw.ellipse((c + iris * 0.25, c - iris * 0.62, c + iris * 0.25 + shine * 2, c - iris * 0.62 + shine * 2), fill=WHITE)
    return image.resize((size, size), Image.LANCZOS)


def wordmark(text_color: tuple[int, int, int], sub_color: tuple[int, int, int]) -> Image.Image:
    height = 240
    mark = icon(height)
    title = ImageFont.truetype(BOLD, 112)
    subtitle = ImageFont.truetype(REGULAR, 46)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    width = height + 40 + int(max(probe.textlength("Projet Vision", font=title),
                                  probe.textlength("analyse d'un point de vente", font=subtitle))) + 10
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    image.alpha_composite(mark, (0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((height + 40, 18), "Projet Vision", font=title, fill=text_color)
    draw.text((height + 44, 158), "analyse d'un point de vente", font=subtitle, fill=sub_color)
    return image


def main() -> int:
    assets = ROOT / "frontend" / "assets"
    logos = ROOT / "docs" / "images" / "logos"
    assets.mkdir(parents=True, exist_ok=True)
    logos.mkdir(parents=True, exist_ok=True)
    icon(512).save(assets / "logo_icone.png")
    wordmark(WHITE, (199, 210, 254)).save(assets / "logo_sombre.png")
    wordmark((30, 27, 75), (75, 85, 99)).save(logos / "logo_clair.png")
    for path in (assets / "logo_icone.png", assets / "logo_sombre.png", logos / "logo_clair.png"):
        print("Écrit :", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
