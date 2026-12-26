"""Télécharge un échantillon du jeu de reçus réels SROIE (ICDAR 2019).

Le jeu officiel est sur Kaggle (compte requis). Ce script utilise le miroir
public https://github.com/zzzDavid/ICDAR-2019-SROIE (licence MIT) et ne
récupère que ``--count`` reçus, pour éviter de télécharger ~285 Mo.

Pour chaque reçu, trois fichiers sont écrits dans ``data/sroie/train`` :

- ``img/<id>.jpg`` : la photo scannée du ticket ;
- ``box/<id>.txt`` : le texte officiel ligne par ligne, avec ses coordonnées ;
- ``key/<id>.txt`` : la vérité terrain (société, date, adresse, total) en JSON.

Usage (depuis le dossier ``ocr_extraction``) :

    python scripts/download_sroie.py --count 100
    python scripts/download_sroie.py --count 100 --start 100   # lot suivant

Ensuite, ``python main.py --evaluate`` utilise automatiquement ces reçus
réels au lieu du corpus synthétique.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPOSITORY = "zzzDavid/ICDAR-2019-SROIE"
BRANCH = "master"
TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{BRANCH}?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{BRANCH}/data/{{folder}}/{{name}}"
# Le miroir nomme les fichiers .csv (box) et .json (key) ; le format officiel
# Kaggle, attendu par le chargeur, utilise .txt. Le contenu est identique.
REMOTE_EXTENSIONS = {"img": ".jpg", "box": ".csv", "key": ".json"}
LOCAL_EXTENSIONS = {"img": ".jpg", "box": ".txt", "key": ".txt"}
HEADERS = {"User-Agent": "ocr-extraction-academic/1.0"}


def _get(url: str, timeout: int = 60) -> bytes:
    """Télécharge une ressource HTTP."""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def list_receipts() -> list[str]:
    """Identifiants des reçus qui ont une image, un fichier box et un fichier key."""
    tree = json.loads(_get(TREE_URL))["tree"]
    files: dict[str, set[str]] = {"img": set(), "box": set(), "key": set()}
    for entry in tree:
        parts = entry["path"].split("/")
        if len(parts) == 3 and parts[0] == "data" and parts[1] in files:
            files[parts[1]].add(Path(parts[2]).stem)
    return sorted(files["img"] & files["box"] & files["key"])


def download(count: int, destination: Path, start: int = 0) -> int:
    """Télécharge ``count`` reçus complets.

    Returns:
        Nombre de reçus disponibles localement à la fin.
    """
    receipts = list_receipts()[start : start + count]
    for folder in ("img", "box", "key"):
        (destination / folder).mkdir(parents=True, exist_ok=True)
    done = 0
    for index, stem in enumerate(receipts, start=1):
        targets = {
            folder: destination / folder / f"{stem}{LOCAL_EXTENSIONS[folder]}"
            for folder in ("img", "box", "key")
        }
        try:
            for folder, target in targets.items():
                if target.is_file() and target.stat().st_size > 0:
                    continue
                remote = f"{stem}{REMOTE_EXTENSIONS[folder]}"
                target.write_bytes(_get(RAW_URL.format(folder=folder, name=remote)))
        except OSError as exc:
            print(f"  {stem} ignore : {exc}", file=sys.stderr)
            for target in targets.values():
                target.unlink(missing_ok=True)
            continue
        done += 1
        if index % 10 == 0 or index == len(receipts):
            print(f"  {index}/{len(receipts)} recus telecharges")
    return done


def main() -> int:
    """Point d'entrée en ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=100, help="Nombre de recus.")
    parser.add_argument(
        "--start", type=int, default=0, help="Rang du premier recu (pour un 2e lot)."
    )
    parser.add_argument(
        "--destination",
        default=str(Path(__file__).resolve().parents[1] / "data" / "sroie" / "train"),
        help="Dossier cible (defaut : data/sroie/train).",
    )
    args = parser.parse_args()
    done = download(args.count, Path(args.destination), start=args.start)
    print(f"{done} recus SROIE prets dans {args.destination}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
