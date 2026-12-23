"""Lit les tickets de test générés et compare la fiche à la vérité.

Les tickets viennent de ``scripts/make_test_receipts.py`` (12 tickets x 3
qualités : scan, photo, whatsapp). Pour chaque qualité et chaque champ
(société, date, total, paiement), affiche la part de tickets justes, puis le
détail des erreurs.

Usage (depuis ``ocr_extraction``) :

    python scripts/score_test_receipts.py
    python scripts/score_test_receipts.py --quality whatsapp
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import read_image  # noqa: E402
from src.extractor import InformationExtractor  # noqa: E402
from src.utils import load_config  # noqa: E402

FOLDER = ROOT / "data" / "test_receipts"
FIELDS = ("company", "date", "total", "payment_method")
QUALITIES = ("scan", "photo", "whatsapp")


def same(field: str, found: str | None, expected: str) -> bool:
    """Valeur juste ? Société sans tenir compte de la casse."""
    if found is None:
        return False
    if field == "company":
        return expected.lower() in str(found).lower()
    return str(found) == expected


def score(qualities: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Exactitude par qualité et par champ ; affiche le détail."""
    truth = json.loads((FOLDER / "verite.json").read_text(encoding="utf-8"))
    extractor = InformationExtractor(load_config())
    table: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    for quality in qualities:
        names = sorted(name for name in truth if name.endswith(f"_{quality}.jpg"))
        right = dict.fromkeys(FIELDS, 0)
        started = time.perf_counter()
        for name in names:
            result = extractor.extract_image(read_image(FOLDER / name), source=name)
            for field in FIELDS:
                found = result.fields[field].value
                if same(field, found, truth[name][field]):
                    right[field] += 1
                else:
                    errors.append(f"{name:<24} {field:<15} lu {found!r:<16} attendu {truth[name][field]!r}")
        seconds = (time.perf_counter() - started) / max(len(names), 1)
        table[quality] = {field: right[field] / len(names) for field in FIELDS}
        table[quality]["secondes"] = seconds
    print(f"\n{'qualite':<10}" + "".join(f"{field:>16}" for field in FIELDS) + f"{'s/ticket':>10}")
    for quality, row in table.items():
        cells = "".join(f"{row[field]:>16.0%}" for field in FIELDS)
        print(f"{quality:<10}{cells}{row['secondes']:>10.1f}")
    if errors:
        print("\nErreurs :")
        print("\n".join(errors))
    return table


def main() -> int:
    """Point d'entrée."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quality", choices=QUALITIES, help="Une seule qualité.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    score((args.quality,) if args.quality else QUALITIES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
