"""Mesure le suivi sur une vraie vidéo annotée : MOTA, IDF1, personnes comptées.

La vérité terrain vient de ``scripts/annotate.py`` (boîtes du détecteur,
identités vérifiées par un humain). Le suivi tourne comme en direct ; chaque
visage affiché est comparé à la vérité avec le **numéro affiché** (« ? »
pendant l'essai : une piste à l'essai n'a pas d'identité, elle compte comme
un numéro à part, ce qui pénalise IDF1 pendant ~1 s par personne).

Usage :
    python scripts/evaluate_real.py VIDEO VERITE.csv [--min-face 60]
        [--set tracking.reid.late_window=30 ...] [--csv sortie.csv]
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import run_inference  # noqa: E402
from src.mot_metrics import evaluate_mot  # noqa: E402
from src.utils import BBox, load_config  # noqa: E402


def read_truth(path: str) -> dict[int, list[tuple[str, BBox]]]:
    truth: dict[int, list[tuple[str, BBox]]] = {}
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            box = BBox(float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"]))
            truth.setdefault(int(row["frame"]), []).append((row["person"], box))
    return truth


def apply_overrides(config: dict, overrides: list[str]) -> None:
    for item in overrides:
        key, value = item.split("=", 1)
        node = config
        *parents, last = key.split(".")
        for part in parents:
            node = node[part]
        node[last] = yaml.safe_load(value)


def evaluate(video: str, truth_path: str, min_face: int, overrides: list[str]) -> dict:
    config = load_config()
    config["detection"]["min_face_width"] = min_face
    apply_overrides(config, overrides)
    predictions: dict[int, list[tuple[str, BBox]]] = {}

    def record(index: int, tracks: list) -> None:
        predictions[index] = [
            (track.label if track.person_id is not None else f"?{track.track_id}", track.bbox)
            for track in tracks
            if track.alive
        ]

    started = time.perf_counter()
    result = run_inference(
        config,
        source=video,
        detector_name="yunet",
        save=False,
        display=False,
        on_frame=record,
    )
    elapsed = time.perf_counter() - started
    score = evaluate_mot(read_truth(truth_path), predictions)
    return {
        "video": Path(video).name,
        **score.as_row(),
        "personnes_comptees": result.people_count,
        "fps": round(result.frames / elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("truth")
    parser.add_argument("--min-face", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    row = evaluate(args.video, args.truth, args.min_face, args.overrides)
    print(" | ".join(f"{k}={v}" for k, v in row.items()))
    if args.csv:
        path = Path(args.csv)
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["reglage", *row])
            if new:
                writer.writeheader()
            writer.writerow({"reglage": " ".join(args.overrides) or "defaut", **row})


if __name__ == "__main__":
    main()
