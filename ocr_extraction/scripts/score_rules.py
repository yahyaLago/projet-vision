"""Mesure rapide des règles sur des reçus SROIE (texte officiel, sans OCR).

Sert à vérifier une modification des règles en quelques secondes, avant de
relancer l'évaluation complète (``python main.py --evaluate``).

Usage (depuis ``ocr_extraction``) :

    python scripts/score_rules.py                 # tous les reçus
    python scripts/score_rules.py --first 0 --last 99
    python scripts/score_rules.py --show-errors total
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_sroie  # noqa: E402
from src.evaluation import exact_match  # noqa: E402
from src.extraction_rules import extract_fields  # noqa: E402
from src.utils import load_config  # noqa: E402

FIELDS = ("company", "date", "address", "total")


def main() -> int:
    """Affiche l'exact match des règles par champ."""
    parser = argparse.ArgumentParser(description="Score des regles sur SROIE.")
    parser.add_argument("--root", default=str(ROOT / "data" / "sroie" / "train"))
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=10**6)
    parser.add_argument("--show-errors", default="", help="Champ dont lister les erreurs.")
    args = parser.parse_args()
    root = Path(args.root)
    config = load_config()
    hits = {field: 0 for field in FIELDS}
    count = 0
    # load_sroie normalise la vérité terrain (date ISO, montant) comme
    # l'évaluation officielle du projet.
    for document in load_sroie(root.parent if root.name == "train" else root):
        stem = Path(document.source).stem
        if not stem.isdigit() or not args.first <= int(stem) <= args.last:
            continue
        truth = document.truth
        fields = extract_fields(document.lines, config)
        count += 1
        for field in FIELDS:
            ok = exact_match(field, fields[field].value, truth.get(field, ""))
            hits[field] += ok
            if not ok and field == args.show_errors:
                print(f"{stem}: attendu {truth.get(field)!r}")
                print(f"     obtenu  {fields[field].value!r}  <- {fields[field].evidence!r}")
    print(f"{count} recus")
    for field in FIELDS:
        print(f"  {field:8s} {hits[field] / max(count, 1):.2f}")
    print(f"  moyenne  {sum(hits.values()) / max(count * len(FIELDS), 1):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
