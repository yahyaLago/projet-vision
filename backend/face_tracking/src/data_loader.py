"""Chargement des frames : vidéo, webcam, dossier annoté, séquence synthétique.

Le chargeur unifie YouTube Faces / CelebA (dossier d'images + CSV ou
``list_bbox_celeba.txt``), un fichier ``.mp4`` et la webcam. La source
``synthetic`` fabrique une séquence reproductible, avec un vrai visage
recollé si le portrait d'exemple est disponible.

Example:
    >>> from src.utils import load_config
    >>> from src.data_loader import open_source
    >>> source = open_source("synthetic", load_config(), max_frames=2)
    >>> frames = list(source)
    >>> len(frames) == 2
    True
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.utils import BBox, download_file, resolve_path

LOGGER = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".jpe", ".png", ".bmp", ".webp"}


@dataclass
class FrameItem:
    """Une frame et, lorsqu'elles existent, ses boîtes de vérité terrain.

    Attributes:
        index: Indice temporel à partir de 0.
        image: Image BGR ``uint8``.
        ground_truth: Boîtes annotées. ``label`` porte l'identité (``"1"``).
        name: Nom de fichier ou libellé de la source.
    """

    index: int
    image: np.ndarray
    ground_truth: list[BBox] = field(default_factory=list)
    name: str = ""


class FrameSource:
    """Itérateur de frames fermable (fichier vidéo ou liste déjà en mémoire).

    Attributes:
        fps: Cadence estimée de la source.
        width: Largeur de la première frame, 0 tant qu'elle est inconnue.
        height: Hauteur de la première frame.
    """

    def __init__(
        self,
        frames: list[FrameItem] | None = None,
        capture: cv2.VideoCapture | None = None,
        annotations: dict[int, list[BBox]] | None = None,
        max_frames: int = 0,
        fps: float = 25.0,
        name: str = "",
    ) -> None:
        """Construit une source mémoire ou une capture OpenCV.

        Args:
            frames: Frames déjà matérialisées. Prioritaires sur ``capture``.
            capture: Capture OpenCV ouverte.
            annotations: Vérité terrain indexée par numéro de frame.
            max_frames: Arrêt anticipé. 0 signifie « toute la source ».
            fps: Cadence utilisée pour l'export vidéo.
            name: Libellé journalisé.
        """
        self._frames = frames
        self._capture = capture
        self._annotations = annotations or {}
        self._max_frames = max_frames
        self.fps = fps
        self.name = name
        self.width = 0
        self.height = 0
        if frames:
            self.height, self.width = frames[0].image.shape[:2]

    def __iter__(self) -> Iterator[FrameItem]:
        """Yield les frames jusqu'à épuisement ou ``max_frames``."""
        if self._frames is not None:
            yield from self._iter_memory()
            return
        yield from self._iter_capture()

    def __enter__(self) -> FrameSource:
        """Ouvre le contexte."""
        return self

    def __exit__(self, *args: object) -> None:
        """Ferme la capture."""
        self.close()

    def close(self) -> None:
        """Libère la capture vidéo si elle existe."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _iter_memory(self) -> Iterator[FrameItem]:
        """Itère une liste déjà construite."""
        assert self._frames is not None
        limit = (
            len(self._frames)
            if self._max_frames <= 0
            else min(self._max_frames, len(self._frames))
        )
        yield from self._frames[:limit]

    def _iter_capture(self) -> Iterator[FrameItem]:
        """Lit une ``VideoCapture`` jusqu'à une frame vide ou la limite.

        Raises:
            RuntimeError: Si la capture n'a pas été fournie.
        """
        if self._capture is None:
            raise RuntimeError(f"Source video non ouverte : {self.name}")
        index = 0
        while self._max_frames <= 0 or index < self._max_frames:
            ok, frame = self._capture.read()
            if not ok or frame is None or frame.size == 0:
                break
            self.height, self.width = frame.shape[:2]
            yield FrameItem(
                index=index,
                image=frame,
                ground_truth=list(self._annotations.get(index, [])),
                name=f"{self.name}:{index}",
            )
            index += 1
        LOGGER.info("Lecture terminee : %s frames depuis %s", index, self.name)


def open_source(source: str, config: dict, max_frames: int = 0) -> FrameSource:
    """Ouvre une webcam, une vidéo, un dossier ou la séquence synthétique.

    Args:
        source: ``synthetic``, ``scene`` (démonstration à deux visages
            publics, voir ``src.demo_scene``), indice de webcam (``"0"``),
            chemin vidéo, photo seule ou dossier d'images.
        config: Configuration complète.
        max_frames: Limite de frames. 0 reprend ``inference.max_frames``.

    Returns:
        Source prête à être itérée.

    Raises:
        FileNotFoundError: Si le fichier ou le dossier n'existe pas.
        ValueError: Si la source est vide ou illisible.
    """
    limit = max_frames if max_frames > 0 else int(config["inference"]["max_frames"])
    key = source.strip()
    if key.lower() == "synthetic":
        frames = build_synthetic_sequence(config)
        fps = float(config["inference"]["output_video_fps"])
        return FrameSource(frames=frames, max_frames=limit, fps=fps, name="synthetic")

    if key.lower() == "scene":
        from src.demo_scene import build_scene  # import local : évite une dépendance circulaire

        key = str(build_scene(config, resolve_path(config["paths"]["outputs_dir"]) / "scene_demo.avi"))

    if key.isdigit():
        capture = cv2.VideoCapture(int(key))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Webcam inaccessible : index {key}")
        fps = capture.get(cv2.CAP_PROP_FPS) or float(
            config["inference"]["output_video_fps"]
        )
        LOGGER.info("Webcam %s ouverte.", key)
        return FrameSource(
            capture=capture, max_frames=limit, fps=float(fps), name=f"webcam-{key}"
        )

    path = Path(key)
    if not path.is_absolute():
        candidate = resolve_path(key)
        path = candidate if candidate.exists() else path
    if not path.exists():
        raise FileNotFoundError(f"Source introuvable : {source}")

    if path.is_dir():
        frames = load_image_directory(path)
        fps = float(config["inference"]["output_video_fps"])
        return FrameSource(frames=frames, max_frames=limit, fps=fps, name=str(path))

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Image illisible : {path}")
        fps = float(config["inference"]["output_video_fps"])
        frames = [FrameItem(index=0, image=image, ground_truth=[], name=path.name)]
        return FrameSource(frames=frames, max_frames=limit, fps=fps, name=str(path))

    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Extension non supportee : {path.suffix}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Video illisible : {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or float(
        config["inference"]["output_video_fps"]
    )
    annotations = _annotations_near_video(path)
    LOGGER.info("Video ouverte : %s", path)
    return FrameSource(
        capture=capture,
        annotations=annotations,
        max_frames=limit,
        fps=float(fps),
        name=str(path),
    )


def load_image_directory(directory: Path) -> list[FrameItem]:
    """Charge un dossier d'images triées et leurs boîtes éventuelles.

    Args:
        directory: Dossier de frames. Accepte ``boxes.csv``,
            ``annotations.csv`` ou ``list_bbox_celeba.txt``.

    Returns:
        Frames BGR dans l'ordre lexicographique.

    Raises:
        FileNotFoundError: Si le dossier ne contient aucune image.
        ValueError: Si une image annoncée est illisible.
    """
    images = sorted(
        path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"Aucune image dans {directory}")
    by_name, by_index = _load_annotation_tables(directory)
    frames: list[FrameItem] = []
    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path))
        if image is None or image.size == 0:
            raise ValueError(f"Image illisible : {image_path}")
        boxes = by_name.get(image_path.name, by_index.get(index, []))
        frames.append(
            FrameItem(
                index=index, image=image, ground_truth=boxes, name=image_path.name
            )
        )
    LOGGER.info("%s images chargees depuis %s", len(frames), directory)
    return frames


def build_synthetic_sequence(config: dict) -> list[FrameItem]:
    """Construit une séquence reproductible de visages en mouvement.

    Si le portrait d'exemple peut être téléchargé, le visage détecté (ou un
    recadrage central) est collé sur un fond fixe. Sinon, deux motifs
    texturés servent de cibles pour le suivi.

    Args:
        config: Configuration complète. La section ``evaluation`` fixe
            la taille et le nombre de frames.

    Returns:
        Liste de ``FrameItem`` avec vérité terrain.
    """
    section = config["evaluation"]
    count = int(section["synthetic_frames"])
    width = int(section["synthetic_width"])
    height = int(section["synthetic_height"])
    box_w = int(section["box_width"])
    box_h = int(section["box_height"])
    n_objects = int(section["synthetic_objects"])
    seed = int(config["project"]["seed"])
    rng = np.random.default_rng(seed)
    background = rng.integers(25, 50, size=(height, width, 3), dtype=np.uint8)
    patches = _moving_patches(config, box_w, box_h)
    frames: list[FrameItem] = []
    for index in range(count):
        canvas = background.copy()
        boxes: list[BBox] = []
        for obj_id in range(n_objects):
            left, top = _trajectory(index, obj_id, width, height, box_w, box_h)
            patch = patches[obj_id % len(patches)]
            _paste(canvas, patch, left, top)
            boxes.append(
                BBox(
                    x=float(left),
                    y=float(top),
                    w=float(patch.shape[1]),
                    h=float(patch.shape[0]),
                    confidence=1.0,
                    label=str(obj_id + 1),
                )
            )
        frames.append(
            FrameItem(
                index=index, image=canvas, ground_truth=boxes, name=f"syn_{index:04d}"
            )
        )
    LOGGER.info("Sequence synthetique : %s frames, %s cibles.", count, n_objects)
    return frames


def _moving_patches(config: dict, box_w: int, box_h: int) -> list[np.ndarray]:
    """Fournit deux patchs : visage réel si possible, sinon textures stables."""
    face = _try_face_patch(config, box_w, box_h)
    if face is not None:
        darker = np.clip(face.astype(np.int16) - 25, 0, 255).astype(np.uint8)
        return [face, darker]
    return [_texture(box_w, box_h, kind=0), _texture(box_w, box_h, kind=1)]


def _try_face_patch(config: dict, box_w: int, box_h: int) -> np.ndarray | None:
    """Télécharge le portrait d'exemple et en extrait un visage.

    Returns:
        Patch BGR redimensionné, ou ``None`` si le réseau est indisponible.
    """
    destination = resolve_path(config["paths"]["sample_image"])
    try:
        download_file(str(config["paths"]["sample_image_url"]), destination, timeout=30)
    except OSError as exc:
        LOGGER.warning(
            "Portrait d'exemple indisponible (%s). Motifs synthetiques.", exc
        )
        return None
    image = cv2.imread(str(destination))
    if image is None:
        return None
    crop = _largest_detected_face(image, config)
    if crop is None:
        height, width = image.shape[:2]
        side = int(min(height, width) * 0.45)
        cx, cy = width // 2, height // 2
        crop = image[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2]
    if crop is None or crop.size == 0:
        return None
    return cv2.resize(crop, (box_w, box_h), interpolation=cv2.INTER_AREA)


def _largest_detected_face(image: np.ndarray, config: dict) -> np.ndarray | None:
    """Recadre le plus grand visage Haar du portrait, sans exiger le DNN."""
    cascade_name = str(config["paths"]["cascade_filename"])
    cascade_path = Path(cv2.data.haarcascades) / cascade_name
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    haar = config["detection"]["haar"]
    min_size = int(haar["min_size"])
    rects = cascade.detectMultiScale(
        gray,
        scaleFactor=float(haar["scale_factor"]),
        minNeighbors=int(haar["min_neighbors"]),
        minSize=(min_size, min_size),
    )
    if rects is None or len(rects) == 0:
        return None
    x_pos, y_pos, width, height = max(
        rects, key=lambda rect: int(rect[2]) * int(rect[3])
    )
    return image[int(y_pos) : int(y_pos + height), int(x_pos) : int(x_pos + width)]


def _texture(width: int, height: int, kind: int) -> np.ndarray:
    """Crée un motif stable, distinct d'un objet à l'autre, pour KCF/CSRT."""
    y_coords, x_coords = np.mgrid[0:height, 0:width]
    if kind == 0:
        pattern = ((x_coords // 6 + y_coords // 6) % 2) * 180 + 40
        color = np.stack([pattern, pattern // 2, 255 - pattern], axis=2)
    else:
        pattern = ((x_coords + y_coords) // 5 % 2) * 200 + 30
        color = np.stack([30 + pattern // 4, pattern, 80 + pattern // 5], axis=2)
    return color.astype(np.uint8)


def _trajectory(
    index: int,
    obj_id: int,
    width: int,
    height: int,
    box_w: int,
    box_h: int,
) -> tuple[int, int]:
    """Trajectoire sinusoïdale qui reste dans l'image, sans croisement."""
    if obj_id % 2 == 0:
        left = int(12 + (width * 0.28) * (1 + np.sin(index / 6.0)))
        top = int(height * 0.18)
    else:
        left = int(width * 0.55)
        top = int(12 + (height * 0.28) * (1 + np.cos(index / 7.0)))
    left = int(np.clip(left, 0, max(0, width - box_w)))
    top = int(np.clip(top, 0, max(0, height - box_h)))
    return left, top


def _paste(canvas: np.ndarray, patch: np.ndarray, left: int, top: int) -> None:
    """Colle un patch BGR dans le cadre, en le rognant s'il dépasse."""
    height, width = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x2 = min(width, left + pw)
    y2 = min(height, top + ph)
    if x2 <= left or y2 <= top:
        return
    canvas[top:y2, left:x2] = patch[: y2 - top, : x2 - left]


def _annotations_near_video(video_path: Path) -> dict[int, list[BBox]]:
    """Cherche un CSV de boîtes à côté d'une vidéo. Absent = pas de vérité."""
    for name in ("boxes.csv", "annotations.csv"):
        candidate = video_path.with_name(name)
        if candidate.is_file():
            _by_name, by_index = _read_box_csv(candidate)
            return by_index
    return {}


def _load_annotation_tables(
    directory: Path,
) -> tuple[dict[str, list[BBox]], dict[int, list[BBox]]]:
    """Lit le fichier d'annotations présent dans un dossier d'images."""
    celeba = directory / "list_bbox_celeba.txt"
    if celeba.is_file():
        return _read_celeba(celeba), {}
    for name in ("boxes.csv", "annotations.csv"):
        candidate = directory / name
        if candidate.is_file():
            return _read_box_csv(candidate)
    return {}, {}


def _read_box_csv(path: Path) -> tuple[dict[str, list[BBox]], dict[int, list[BBox]]]:
    """Lit un CSV ``frame,x,y,w,h`` ou ``filename,x,y,w,h``.

    Raises:
        ValueError: Si une ligne numérique est mal formée.
    """
    by_name: dict[str, list[BBox]] = {}
    by_index: dict[int, list[BBox]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV de boites sans en-tete : {path}")
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        key_name = fields.get("frame") or fields.get("filename") or fields.get("image")
        if key_name is None:
            raise ValueError(f"Colonne frame/filename absente dans {path}")
        for row in reader:
            box = BBox(
                x=float(row[fields["x"]]),
                y=float(row[fields["y"]]),
                w=float(row[fields["w"]]),
                h=float(row[fields["h"]]),
                confidence=1.0,
                label=str(row.get(fields.get("id", ""), "1") or "1"),
            )
            raw_key = row[key_name].strip()
            if raw_key.isdigit():
                by_index.setdefault(int(raw_key), []).append(box)
            else:
                by_name.setdefault(Path(raw_key).name, []).append(box)
    return by_name, by_index


def _read_celeba(path: Path) -> dict[str, list[BBox]]:
    """Lit ``list_bbox_celeba.txt`` (compteur, en-tête, puis une boîte par image).

    Raises:
        ValueError: Si une ligne de données n'a pas cinq colonnes.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    boxes: dict[str, list[BBox]] = {}
    for line in lines[2:]:
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Ligne CelebA invalide : {line}")
        name, x_pos, y_pos, width, height = parts[:5]
        boxes[name] = [
            BBox(
                x=float(x_pos),
                y=float(y_pos),
                w=float(width),
                h=float(height),
                confidence=1.0,
            )
        ]
    return boxes
