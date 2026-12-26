"""Structures partagées, configuration et vérification de Tesseract / Poppler.

Example:
    >>> from src.utils import ExtractedField
    >>> field = ExtractedField("total", "12.50", 0.9, "TOTAL 12.50", "rules")
    >>> field.value
    '12.50'
"""

from __future__ import annotations

import glob
import logging
import os
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger(__name__)

TESSERACT_HELP = (
    "Tesseract OCR est introuvable dans le PATH.\n"
    "Windows : installez le paquet UB Mannheim "
    "(https://github.com/UB-Mannheim/tesseract/wiki) et ajoutez son dossier au PATH, "
    "ou renseignez runtime.tesseract_cmd dans config/config.yaml.\n"
    "Linux : sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra"
)

POPPLER_HELP = (
    "Poppler est introuvable (pdftoppm/pdfinfo). Il est requis pour les PDF.\n"
    "Windows : https://github.com/oschwartz10612/poppler-windows/releases "
    "puis ajoutez le dossier Library/bin au PATH, ou renseignez runtime.poppler_path.\n"
    "Linux : sudo apt install poppler-utils"
)


def project_root() -> Path:
    """Racine du projet ``ocr_extraction``.

    Returns:
        Chemin absolu contenant ``config/`` et ``src/``.
    """
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge le YAML du projet.

    Args:
        path: Fichier alternatif. Défaut : ``config/config.yaml``.

    Returns:
        Configuration.

    Raises:
        FileNotFoundError: Si le fichier n'existe pas.
        ValueError: Si le contenu n'est pas un mapping.
    """
    config_path = Path(path) if path else project_root() / "config" / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration introuvable : {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration invalide : {config_path}")
    return loaded


def setup_logging(config: dict[str, Any]) -> None:
    """Configure le journal à partir de la section ``logging``.

    Args:
        config: Configuration complète.
    """
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            LOGGER.debug("Encodage console non modifie.")
    level = getattr(logging, str(config["logging"]["level"]).upper(), logging.INFO)
    logging.basicConfig(
        level=level, format=str(config["logging"]["format"]), force=True
    )


def resolve_path(relative: str | Path) -> Path:
    """Résout un chemin relatif à la racine du projet.

    Args:
        relative: Chemin relatif ou absolu.

    Returns:
        Chemin absolu.
    """
    path = Path(relative)
    return path if path.is_absolute() else project_root() / path


def ensure_dir(path: str | Path) -> Path:
    """Crée un dossier s'il n'existe pas.

    Args:
        path: Dossier relatif ou absolu.

    Returns:
        Chemin absolu.
    """
    folder = resolve_path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def locate_tesseract(config: dict[str, Any]) -> str | None:
    """Cherche l'exécutable Tesseract.

    Args:
        config: Configuration. ``runtime.tesseract_cmd`` est prioritaire.

    Returns:
        Chemin ou nom trouvé dans le PATH, sinon ``None``.
    """
    configured = str(config["runtime"]["tesseract_cmd"]).strip()
    if configured and Path(configured).is_file():
        return configured
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in config["runtime"]["tesseract_candidates"]:
        if Path(candidate).is_file():
            return str(candidate)
    return None


def locate_poppler(config: dict[str, Any]) -> str | None:
    """Cherche le dossier ou les binaires Poppler.

    Args:
        config: Configuration. ``runtime.poppler_path`` peut être un dossier.

    Returns:
        Dossier Poppler à passer à pdf2image, ou ``None`` si ``pdftoppm``
        est déjà dans le PATH. Retourne ``None`` aussi lorsqu'il est absent :
        le booléen ``poppler_available`` distingue les deux cas.
    """
    configured = str(config["runtime"]["poppler_path"]).strip()
    if configured and Path(configured).is_dir():
        return configured
    if shutil.which("pdftoppm") or shutil.which("pdfinfo"):
        return ""
    # Emplacements d'installation connus (winget, archive décompressée…),
    # utiles quand le PATH de la session n'a pas encore été rafraîchi.
    for pattern in config["runtime"].get("poppler_candidates", []) or []:
        expanded = os.path.expandvars(os.path.expanduser(str(pattern)))
        for match in sorted(glob.glob(expanded, recursive=True)):
            folder = Path(match).parent if Path(match).is_file() else Path(match)
            if (folder / "pdftoppm.exe").is_file() or (folder / "pdftoppm").is_file():
                return str(folder)
    return None


def poppler_available(config: dict[str, Any]) -> bool:
    """Indique si une conversion PDF est possible.

    Args:
        config: Configuration complète.

    Returns:
        Vrai si Poppler est joignable.
    """
    return locate_poppler(config) is not None


def ensure_tesseract(config: dict[str, Any]) -> str:
    """Vérifie Tesseract et règle ``pytesseract`` s'il est importable.

    Args:
        config: Configuration complète.

    Returns:
        Chemin de l'exécutable.

    Raises:
        RuntimeError: Si Tesseract n'est pas installé. Le message décrit
            l'installation Windows et Linux.
    """
    executable = locate_tesseract(config)
    if executable is None:
        raise RuntimeError(TESSERACT_HELP)
    try:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = executable
    except ImportError as exc:
        raise RuntimeError("Le paquet Python pytesseract n'est pas installe.") from exc
    ensure_languages(config, executable)
    return executable


def installed_languages(executable: str) -> set[str]:
    """Langues que Tesseract sait lire avec son dossier ``tessdata`` actuel.

    Args:
        executable: Chemin de ``tesseract``.

    Returns:
        Codes de langue (``eng``, ``fra``…). Ensemble vide en cas d'échec.
    """
    try:
        completed = subprocess.run(
            [executable, "--list-langs"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    lines = (completed.stdout + completed.stderr).splitlines()
    return {line.strip() for line in lines[1:] if line.strip() and " " not in line}


def ensure_languages(config: dict[str, Any], executable: str) -> Path | None:
    """Garantit que les langues demandées sont disponibles pour Tesseract.

    L'installateur Windows n'installe souvent que l'anglais, et son dossier
    ``Program Files`` n'est pas modifiable sans droits administrateur. Les
    langues manquantes sont donc téléchargées dans un dossier ``tessdata``
    du projet (``ocr.tessdata_dir``), avec une copie des langues déjà
    installées, puis ``TESSDATA_PREFIX`` pointe vers ce dossier.

    Args:
        config: Configuration complète (``ocr.languages``, ``ocr.tessdata_dir``,
            ``ocr.tessdata_url``).
        executable: Chemin de ``tesseract``.

    Returns:
        Dossier ``tessdata`` local utilisé, ou ``None`` si l'installation
        système suffit.

    Raises:
        RuntimeError: Si une langue manque et ne peut pas être téléchargée.
    """
    wanted = {lang for lang in str(config["ocr"]["languages"]).split("+") if lang}
    local_setting = str(config["ocr"].get("tessdata_dir", "") or "").strip()
    local_dir = resolve_path(local_setting) if local_setting else None
    if local_dir is not None and all(
        (local_dir / f"{lang}.traineddata").is_file() for lang in wanted
    ):
        os.environ["TESSDATA_PREFIX"] = str(local_dir)
        return local_dir
    available = installed_languages(executable)
    missing = wanted - available
    if not missing:
        return None
    if local_dir is None:
        raise RuntimeError(
            f"Langues Tesseract manquantes : {sorted(missing)}. "
            "Installez-les ou renseignez ocr.tessdata_dir."
        )
    local_dir.mkdir(parents=True, exist_ok=True)
    system_dir = Path(executable).parent / "tessdata"
    for lang in wanted | {"osd"}:
        target = local_dir / f"{lang}.traineddata"
        source = system_dir / f"{lang}.traineddata"
        if target.is_file():
            continue
        if source.is_file():
            shutil.copy2(source, target)
            continue
        url = str(config["ocr"]["tessdata_url"]).format(lang=lang)
        LOGGER.info("Telechargement de la langue Tesseract %s", lang)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "ocr-extraction-academic/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
        except OSError as exc:
            if lang == "osd":
                continue
            raise RuntimeError(
                f"Langue Tesseract {lang} introuvable et non telechargeable ({url})."
            ) from exc
    os.environ["TESSDATA_PREFIX"] = str(local_dir)
    LOGGER.info("Langues Tesseract lues depuis %s", local_dir)
    return local_dir


def ensure_poppler(config: dict[str, Any]) -> str | None:
    """Vérifie Poppler avant une conversion PDF.

    Args:
        config: Configuration complète.

    Returns:
        Dossier Poppler, ou une chaîne vide si les binaires sont dans le PATH.

    Raises:
        RuntimeError: Si Poppler est absent, avec la procédure d'installation.
    """
    located = locate_poppler(config)
    if located is None:
        raise RuntimeError(POPPLER_HELP)
    return located or None


@dataclass
class OcrWord:
    """Mot reconnu, avec sa confiance et sa boîte.

    Attributes:
        text: Texte du mot.
        confidence: Confiance Tesseract entre 0 et 100.
        x: Abscisse du mot.
        y: Ordonnée du mot.
        w: Largeur.
        h: Hauteur.
    """

    text: str
    confidence: float
    x: int
    y: int
    w: int
    h: int


@dataclass
class OcrLine:
    """Ligne reconstruite à partir des mots d'une même ligne Tesseract.

    Attributes:
        text: Mots joints par des espaces.
        confidence: Confiance moyenne des mots conservés.
        x: Abscisse minimale.
        y: Ordonnée minimale.
        w: Largeur englobante.
        h: Hauteur englobante.
        words: Mots d'origine.
    """

    text: str
    confidence: float
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    words: list[OcrWord] = field(default_factory=list)


@dataclass
class ExtractedField:
    """Champ structuré extrait d'un document.

    Attributes:
        name: Nom du champ (``company``, ``date``, ``address``, ``total``,
            ``invoice_number``).
        value: Valeur normalisée, ou ``None`` si elle est absente.
        confidence: Score entre 0 et 1.
        evidence: Ligne OCR qui a servi de preuve.
        method: ``rules``, ``ml`` ou ``hybrid``.
    """

    name: str
    value: str | None
    confidence: float
    evidence: str
    method: str


@dataclass
class DocumentResult:
    """Résultat d'extraction pour un document.

    Attributes:
        source: Chemin ou identifiant.
        fields: Champs indexés par leur nom.
        raw_text: Texte OCR brut.
        items: Articles achetés ``{"label", "quantity", "price"}``.
        date_order: Explication de l'ordre jour/mois retenu pour la date.
        checks: Contrôle de cohérence articles + remises = total.
    """

    source: str
    fields: dict[str, ExtractedField]
    raw_text: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)
    date_order: str = ""
    checks: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Sérialise le document. Le total est un flottant lorsqu'il est parsé.

        Returns:
            Dictionnaire prêt pour JSON.
        """
        payload: dict[str, Any] = {}
        for name, item in self.fields.items():
            value: Any = item.value
            if name == "total" and item.value not in {None, ""}:
                try:
                    value = float(item.value)
                except ValueError:
                    value = item.value
            payload[name] = {
                "value": value,
                "confidence": round(item.confidence, 4),
                "evidence": item.evidence,
                "method": item.method,
            }
        for name in ("vat",):
            if name in payload and payload[name]["value"] not in {None, ""}:
                try:
                    payload[name]["value"] = float(payload[name]["value"])
                except (TypeError, ValueError):
                    pass
        return {
            "source": self.source,
            "fields": payload,
            "items": self.items,
            "date_order": self.date_order,
            "checks": self.checks,
            "raw_text": self.raw_text,
        }
