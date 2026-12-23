"""Génère des tickets de caisse de test, avec leur vérité, en trois qualités.

Chaque ticket est un ticket français imprimé (enseigne, date, articles, total,
TVA, paiement) dont toutes les valeurs sont connues. Il est enregistré en
trois versions, de la plus facile à la plus dure :

- ``scan`` : image nette, droite, grande (scanner) ;
- ``photo`` : photo de téléphone (légère inclinaison, flou, JPEG moyen) ;
- ``whatsapp`` : photo renvoyée par une messagerie (petite, pâle, très
  compressée), comme un ticket thermique ancien envoyé par WhatsApp.

Les images et ``verite.json`` vont dans ``data/test_receipts`` ; le test
``tests/test_receipts_ocr.py`` et ``scripts/score_test_receipts.py`` les lisent.
Le générateur est déterministe (graine fixe) : relancé, il redonne les mêmes
images.

Usage (depuis ``ocr_extraction``) :

    python scripts/make_test_receipts.py
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "test_receipts"
FONTS = (
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)

STORES = (
    ("Carrefour", "CARREFOUR MARKET", "12 AVENUE DES FLEURS", "75011 PARIS"),
    ("Marjane", "MARJANE HAY RIAD", "AVENUE ANNAKHIL", "10100 RABAT"),
    ("Auchan", "AUCHAN SUPERMARCHE", "3 RUE DU COMMERCE", "59000 LILLE"),
    ("Lidl", "LIDL", "45 BOULEVARD VOLTAIRE", "13001 MARSEILLE"),
    ("Monoprix", "MONOPRIX", "8 PLACE DE LA GARE", "69002 LYON"),
    ("BIM", "BIM STORES", "RUE IBN BATOUTA", "20250 CASABLANCA"),
)
ITEMS = (
    "LAIT DEMI ECREME 1L", "PAIN DE MIE", "CRISTALINE 1.5L", "YAOURT NATURE X4",
    "BEURRE DOUX 250G", "PATES PENNE 500G", "RIZ BASMATI 1KG", "POMMES GOLDEN",
    "CAFE MOULU 250G", "JUS D'ORANGE 1L", "FROMAGE RAPE", "THON EN BOITE",
    "SAVON LIQUIDE", "PAPIER TOILETTE X6", "CHOCOLAT NOIR", "HUILE OLIVE 50CL",
)
TOTAL_WORDS = ("TOTAL A PAYER", "TOTAL", "NET A PAYER", "TOTAL TTC")
DATE_FORMATS = ("{d:02d}/{m:02d}/{y}", "{d:02d}.{m:02d}.{y}", "{d:02d}-{m:02d}-{y}")


def font(size: int) -> ImageFont.FreeTypeFont:
    """Police à chasse fixe, comme sur une imprimante de caisse."""
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    sys.exit("Aucune police à chasse fixe trouvée (Consolas, Courier ou DejaVu).")


def money(value: float) -> str:
    """Montant à la française : 12,50."""
    return f"{value:.2f}".replace(".", ",")


def receipt(index: int, rng: random.Random) -> tuple[list[str], dict]:
    """Lignes d'un ticket et sa vérité."""
    brand, name, street, city = STORES[index % len(STORES)]
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.choice((2023, 2024, 2025))
    date_text = rng.choice(DATE_FORMATS).format(d=day, m=month, y=year)
    hour = f"{rng.randint(8, 20):02d}:{rng.randint(0, 59):02d}"
    chosen = rng.sample(ITEMS, rng.randint(3, 7))
    prices = [round(rng.uniform(0.6, 12.0), 2) for _ in chosen]
    total = round(sum(prices), 2)
    vat = round(total - total / 1.055, 2)
    width = 34
    lines = [name.center(width), street.center(width), city.center(width), ""]
    lines.append(f"{date_text} {hour}  CAISSE {rng.randint(1, 12):02d}")
    lines.append("-" * width)
    for label, price in zip(chosen, prices, strict=True):
        lines.append(f"{label:<24}{money(price):>10}")
    lines.append("-" * width)
    word = TOTAL_WORDS[index % len(TOTAL_WORDS)]
    lines.append(f"{len(chosen)} ARTICLES")
    lines.append(f"{word:<22}{money(total) + ' EUR':>12}")
    if index % 2 == 0:
        given = float(int(total // 10 + 1) * 10)
        lines.append(f"{'ESPECES':<24}{money(given):>10}")
        lines.append(f"{'A RENDRE':<24}{money(given - total):>10}")
        payment = "cash"
    else:
        lines.append(f"{'CARTE BANCAIRE':<24}{money(total):>10}")
        payment = "card"
    lines.append(f"{'TVA 5,50%':<14}{money(total - vat):>10}{money(vat):>10}")
    lines += ["", "MERCI DE VOTRE VISITE".center(width), f"A BIENTOT CHEZ {brand.upper()}".center(width)]
    truth = {
        "company": brand,
        "date": f"{year}-{month:02d}-{day:02d}",
        "total": f"{total:.2f}",
        "payment_method": payment,
    }
    return lines, truth


def render(lines: list[str]) -> Image.Image:
    """Ticket blanc, texte noir, grande résolution (comme un scan à 300 dpi)."""
    face = font(30)
    step = 40
    image = Image.new("L", (760, 80 + step * len(lines)), 250)
    draw = ImageDraw.Draw(image)
    for row, text in enumerate(lines):
        draw.text((40, 40 + row * step), text, fill=25, font=face)
    return image


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Compression JPEG réelle (artefacts de blocs)."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("L")


def degrade(image: Image.Image, quality: str, rng: random.Random) -> Image.Image:
    """Abîme le ticket selon la qualité demandée."""
    if quality == "scan":
        return image
    angle = rng.uniform(-3.0, 3.0)
    tilted = image.rotate(angle, expand=True, fillcolor=110, resample=Image.BICUBIC)
    # Papier thermique pâle et éclairage inégal.
    array = np.asarray(tilted, dtype=np.float32)
    gradient = np.linspace(0.85, 1.0, array.shape[1], dtype=np.float32)[None, :]
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, array.shape)
    array = np.clip(array * gradient + 40 * (array < 128) + noise, 0, 255)
    photo = Image.fromarray(array.astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    if quality == "photo":
        return jpeg(photo, 70)
    # Encre pâlie (papier thermique ancien), puis image réduite et très compressée.
    faded = np.asarray(photo, dtype=np.float32)
    faded = Image.fromarray((255 - (255 - faded) * 0.55).astype(np.uint8))
    small = faded.resize((340, int(faded.height * 340 / faded.width)), Image.LANCZOS)
    return jpeg(small, 25)


def main() -> int:
    """Génère 12 tickets x 3 qualités et la vérité."""
    rng = random.Random(42)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    truth: dict[str, dict] = {}
    for index in range(12):
        lines, values = receipt(index, rng)
        clean = render(lines)
        for quality in ("scan", "photo", "whatsapp"):
            name = f"ticket_{index:02d}_{quality}.jpg"
            degrade(clean, quality, rng).save(OUTPUT / name, "JPEG", quality=95)
            truth[name] = values
    (OUTPUT / "verite.json").write_text(
        json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(truth)} images écrites dans {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
