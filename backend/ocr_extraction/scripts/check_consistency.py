"""Mesure le contrôle de cohérence (articles + remises = total) sur SROIE.

SROIE n'annote pas les articles : ce contrôle en est la meilleure mesure
indirecte. Un ticket « ok » a des articles **et** un total qui se
confirment mutuellement ; on vérifie aussi que ces totaux confirmés sont
bien justes (précision du contrôle).

Usage (depuis ``ocr_extraction``) ::

    python scripts/check_consistency.py
    python scripts/check_consistency.py --show 10   # exemples d'écarts
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_sroie  # noqa: E402
from src.extractor import InformationExtractor  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", type=int, default=0, help="Nombre d'écarts à afficher.")
    args = parser.parse_args()

    config = load_config()
    documents = load_sroie(ROOT / "data" / "sroie")
    extractor = InformationExtractor(config)
    statuses: Counter[str] = Counter()
    confirmed_right = 0
    total_right = {"ok": 0, "ecart": 0, "incomplet": 0}
    shown = 0
    for document in documents:
        result = extractor.extract_lines(document.lines, document.source, mode="rules")
        status = str(result.checks["status"])
        statuses[status] += 1
        right = result.fields["total"].value == document.truth.get("total")
        total_right[status] += int(right)
        if status == "ok" and right:
            confirmed_right += 1
        if status == "ecart" and shown < args.show:
            shown += 1
            print(f"- {document.source} : {result.checks['message']}")
    count = len(documents)
    print(f"\n{count} recus SROIE (texte officiel), mode rules")
    for status in ("ok", "ecart", "incomplet"):
        number = statuses[status]
        share = number / count if count else 0.0
        accuracy = total_right[status] / number if number else 0.0
        print(f"  {status:<9} {number:>4} recus ({share:.0%}) - total juste : {accuracy:.0%}")
    if statuses["ok"]:
        print(f"  precision du controle : {confirmed_right / statuses['ok']:.0%} des totaux confirmes sont justes")


if __name__ == "__main__":
    main()
