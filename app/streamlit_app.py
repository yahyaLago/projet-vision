"""Interface web du projet vision : suivi de visages et lecture de tickets.

Lancement, depuis la racine du dépôt :

    streamlit run app/streamlit_app.py

Le navigateur s'ouvre sur http://localhost:8501 avec deux onglets :

- **Suivi de visages** : vidéo envoyée, photo prise avec la webcam, ou
  séquence de démonstration. Affiche l'aperçu animé, le nombre de personnes,
  les trajectoires et le temps de calcul par étape.
- **Lecture de tickets (OCR)** : image ou PDF d'un reçu. Affiche la fiche
  extraite (société, date, total, TVA, paiement, articles) et le texte lu.

Pourquoi des sous-processus ? Les deux applications ont chacune un paquet
nommé ``src`` ; les importer dans le même processus Python les ferait
entrer en collision. L'interface appelle donc leur ``main.py`` comme on le
ferait dans un terminal, dans un dossier temporaire, puis lit les fichiers
produits. Chaque application reste ainsi utilisable seule.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
FACE_DIR = ROOT / "face_tracking"
OCR_DIR = ROOT / "ocr_extraction"
FIELD_LABELS = {
    "company": "Société",
    "date": "Date",
    "address": "Adresse",
    "total": "Total",
    "invoice_number": "N° de facture",
    "vat": "TVA / taxe",
    "payment_method": "Moyen de paiement",
    "currency": "Devise",
}
PAYMENT_LABELS = {"card": "Carte", "cash": "Espèces", "cheque": "Chèque", "mobile": "Mobile"}


# ---------------------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------------------


def run_cli(project: Path, args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    """Lance ``main.py`` d'une application avec le Python courant."""
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=project,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def config_with_outputs(project: Path, outputs: Path, overrides: dict | None = None) -> Path:
    """Copie la configuration d'une application en redirigeant ses sorties.

    Args:
        project: Dossier de l'application.
        outputs: Dossier temporaire où écrire les résultats.
        overrides: Valeurs à remplacer, par section (``{"tracking": {...}}``).

    Returns:
        Chemin du YAML temporaire à passer avec ``--config``.
    """
    config = yaml.safe_load((project / "config" / "config.yaml").read_text(encoding="utf-8"))
    config["paths"]["outputs_dir"] = str(outputs)
    for section, values in (overrides or {}).items():
        config.setdefault(section, {}).update(values)
    path = outputs / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def video_to_gif(video: Path, gif: Path, max_frames: int = 150, width: int = 480) -> Path | None:
    """Convertit la vidéo annotée en GIF, lisible directement par le navigateur.

    Le MP4 produit par OpenCV (codec mp4v) ne se lit pas dans tous les
    navigateurs ; un GIF, si.
    """
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    frames: list[Image.Image] = []
    while len(frames) < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        height, current_width = frame.shape[:2]
        if current_width > width:
            frame = cv2.resize(frame, (width, int(height * width / current_width)))
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    if not frames:
        return None
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    return gif


def show_log(process: subprocess.CompletedProcess) -> None:
    """Affiche le journal du programme dans un bloc repliable."""
    with st.expander("Journal du programme"):
        st.code((process.stdout + process.stderr)[-6000:] or "(vide)", language="text")


# ---------------------------------------------------------------------------
# Onglet 1 : suivi de visages
# ---------------------------------------------------------------------------


def face_tab() -> None:
    """Onglet de détection et de suivi de visages."""
    st.subheader("Détection et suivi de visages")
    st.caption(
        "Chaque visage reçoit un numéro (ID) qui le suit d'une image à l'autre. "
        "Un visage qui disparaît puis revient retrouve son numéro grâce à sa "
        "signature de couleurs."
    )
    source_kind = st.radio(
        "Source",
        ["Séquence de démonstration", "Vidéo", "Photo (webcam)"],
        horizontal=True,
    )
    col1, col2, col3 = st.columns(3)
    detector = col1.selectbox(
        "Détecteur",
        ["yunet", "haar", "dnn"],
        help="YuNet : récent et robuste. Haar : très rapide, visages de face. "
        "DNN : SSD ResNet-10.",
    )
    tracker = col2.selectbox(
        "Tracker", ["kcf", "csrt"], help="KCF : rapide. CSRT : plus précis, plus lent."
    )
    redetect = col3.slider("Détection toutes les N images", 1, 30, 15)
    max_frames = st.slider("Nombre maximal d'images à traiter (0 = tout)", 0, 600, 300, 50)

    upload = None
    photo = None
    if source_kind == "Vidéo":
        upload = st.file_uploader("Vidéo", type=["mp4", "avi", "mov", "mkv"])
    elif source_kind == "Photo (webcam)":
        photo = st.camera_input("Prenez une photo")

    if not st.button("Lancer le suivi", type="primary"):
        return
    if source_kind == "Vidéo" and upload is None:
        st.warning("Choisissez d'abord une vidéo.")
        return
    if source_kind == "Photo (webcam)" and photo is None:
        st.warning("Prenez d'abord une photo.")
        return

    work = Path(tempfile.mkdtemp(prefix="face_"))
    if source_kind == "Vidéo":
        source = work / f"input{Path(upload.name).suffix.lower()}"
        source.write_bytes(upload.getvalue())
    elif source_kind == "Photo (webcam)":
        folder = work / "photo"
        folder.mkdir()
        (folder / "photo.jpg").write_bytes(photo.getvalue())
        source = folder
    else:
        source = "synthetic"
    outputs = work / "outputs"
    outputs.mkdir()
    config = config_with_outputs(FACE_DIR, outputs)
    args = [
        "--config", str(config),
        "--source", str(source),
        "--detector", detector,
        "--tracker", tracker,
        "--redetect-every", str(redetect),
        "--max-frames", str(max_frames),
        "--save",
        "--no-display",
    ]
    with st.spinner("Analyse en cours…"):
        process = run_cli(FACE_DIR, args)
    if process.returncode != 0:
        st.error("Le traitement a échoué.")
        show_log(process)
        return

    stem = f"{detector}_{tracker}"
    people_path = outputs / f"{stem}_people.csv"
    people = []
    if people_path.is_file():
        with people_path.open(encoding="utf-8") as handle:
            people = list(csv.DictReader(handle))
    counted = sum(1 for row in people if row["counted"] == "1")
    log = process.stdout + process.stderr

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Personnes distinctes", counted)
    metric2.metric("Numéros attribués", sum(1 for row in people if row.get("person_id")))
    metric3.metric("Ré-identifications", log.count("re-identifiee"))

    left, right = st.columns(2)
    gif = video_to_gif(outputs / f"{stem}.mp4", outputs / f"{stem}.gif")
    if gif is not None:
        left.image(str(gif), caption="Aperçu annoté (pointillés = position estimée)")
    elif (outputs / f"{stem}_overlay.png").is_file():
        left.image(str(outputs / f"{stem}_overlay.png"), caption="Résultat")
    if (outputs / f"{stem}_trajectories.png").is_file():
        right.image(str(outputs / f"{stem}_trajectories.png"), caption="Trajectoires des centres")

    if people:
        st.markdown("**Résumé par personne**")
        st.dataframe(people, width="stretch")
    # Diagnostic : pourquoi aucun visage n'a été détecté par moments.
    for line in log.splitlines():
        if "Aucun visage depuis" in line:
            st.warning(line.split(" | ")[-1])
        elif "Detections sans visage" in line:
            st.info(line.split(" | ")[-1])
    timing = next((line for line in log.splitlines() if "Temps moyen par frame" in line), "")
    if timing:
        st.caption(timing.split("INFO | src.inference | ")[-1])

    downloads = st.columns(3)
    for column, (label, name) in zip(
        downloads,
        [
            ("Vidéo annotée (MP4)", f"{stem}.mp4"),
            ("Trajectoires (CSV)", f"{stem}_trajectories.csv"),
            ("Personnes (CSV)", f"{stem}_people.csv"),
        ],
        strict=True,
    ):
        path = outputs / name
        if path.is_file():
            column.download_button(label, path.read_bytes(), file_name=name)
    show_log(process)


# ---------------------------------------------------------------------------
# Onglet 2 : OCR
# ---------------------------------------------------------------------------


def ocr_tab() -> None:
    """Onglet de lecture de reçus et factures."""
    st.subheader("Lecture automatique de tickets et factures")
    st.caption(
        "Déposez la photo ou le PDF d'un reçu : le texte est lu par OCR, puis "
        "les informations utiles sont rangées dans une fiche."
    )
    upload = st.file_uploader(
        "Ticket ou facture", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "pdf", "txt"]
    )
    col1, col2 = st.columns(2)
    mode = col1.selectbox(
        "Méthode d'extraction",
        ["hybrid", "rules", "ml"],
        help="hybrid (conseillé) : la règle d'abord, le classifieur en secours "
        "quand la règle ne trouve rien.",
    )
    engine = col2.selectbox(
        "Moteur OCR",
        ["tesseract", "easyocr"],
        help="Tesseract (conseillé) : le meilleur sur les tickets scannés. "
        "EasyOCR : alternative pour les photos de téléphone, 4 fois plus lente "
        "et à installer à part (voir le README).",
    )
    if upload is None or not st.button("Lire le ticket", type="primary"):
        return

    work = Path(tempfile.mkdtemp(prefix="ocr_"))
    document = work / upload.name
    document.write_bytes(upload.getvalue())
    outputs = work / "outputs"
    outputs.mkdir()
    config = config_with_outputs(OCR_DIR, outputs)
    args = [
        "--config", str(config),
        "--input", str(document),
        "--mode", mode,
        "--engine", engine,
        "--output", str(outputs),
    ]
    with st.spinner("Lecture en cours…"):
        process = run_cli(OCR_DIR, args)
    result_path = outputs / "document_0000.json"
    if process.returncode != 0 or not result_path.is_file():
        st.error("La lecture a échoué (Tesseract, Poppler ou EasyOCR installé ?).")
        show_log(process)
        return
    result = json.loads(result_path.read_text(encoding="utf-8"))

    left, right = st.columns([2, 3])
    if document.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        left.image(str(document), caption="Document envoyé")
    rows = []
    for name, label in FIELD_LABELS.items():
        field = result["fields"].get(name)
        if field is None:
            continue
        value = field["value"]
        if name == "payment_method" and value:
            value = PAYMENT_LABELS.get(value, value)
        rows.append(
            {
                "Champ": label,
                "Valeur": "—" if value in (None, "") else str(value),
                "Confiance": f"{field['confidence']:.0%}",
                "Ligne source": field["evidence"],
            }
        )
    right.markdown("**Fiche extraite**")
    right.dataframe(rows, width="stretch", hide_index=True)
    if result.get("date_order"):
        right.caption(f"Ordre jour/mois : {result['date_order']}")
    checks = result.get("checks") or {}
    if checks.get("status") == "ok":
        right.success(f"Ticket cohérent : {checks['message']}")
    elif checks.get("status") == "ecart":
        right.warning(f"À vérifier : {checks['message']}")
    if result.get("items"):
        st.markdown("**Articles**")
        st.dataframe(result["items"], width="stretch")
    with st.expander("Texte lu par l'OCR"):
        st.text(result.get("raw_text", ""))
    st.download_button(
        "Télécharger la fiche (JSON)",
        result_path.read_bytes(),
        file_name=f"{Path(upload.name).stem}.json",
    )
    show_log(process)


def main() -> None:
    """Mise en page générale."""
    st.set_page_config(page_title="Projet vision", page_icon="👁️", layout="wide")
    st.title("Projet vision par ordinateur")
    faces, receipts = st.tabs(["Suivi de visages", "Lecture de tickets (OCR)"])
    with faces:
        face_tab()
    with receipts:
        ocr_tab()


if __name__ == "__main__":
    main()
