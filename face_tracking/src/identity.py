"""Identité des visages : mémoire, ré-identification, empreintes, recollage.

``IdentityMixin`` regroupe tout ce qui décide **qui** est un visage :

* la mémoire des pistes perdues et la ré-identification d'un visage qui
  revient (``_revive``), y compris pendant sa période d'essai
  (``_late_revive``) ;
* les galeries d'empreintes SFace, leur garde de qualité et la garde
  d'identité (``_add_embedding``, ``_identity_conflict``) ;
* le recollage de deux numéros d'une même personne (``_stitch``).

Il s'utilise uniquement mélangé à ``src.tracking.MultiFaceTracker``, qui
porte l'état (pistes, mémoire, galeries) et les réglages.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.association import appearance_histogram, appearance_similarity
from src.utils import BBox, Track

if TYPE_CHECKING:
    from src.face_embedding import FaceEmbedder

LOGGER = logging.getLogger("src.tracking")


@dataclass
class _Memory:
    """Piste perdue gardée en mémoire pour une ré-identification."""

    track: Track
    lost_at: int
    # Retirée comme doublon : pendant ses dernières images, elle suivait le
    # visage d'une autre piste, pas le sien.
    duplicate: bool = False
    # Dernière image où une DÉTECTION a confirmé la piste. Le tracker KCF ne
    # compte pas : il peut « réussir » en ayant glissé sur le décor.
    last_seen: int = -1


class IdentityMixin:
    """Méthodes d'identité de ``MultiFaceTracker`` (voir le module)."""

    _embedder: FaceEmbedder | None

    def _revive(self, detection: BBox, frame: np.ndarray, frame_index: int) -> bool:
        """Rend son ancien identifiant à un visage qui réapparaît.

        Une piste perdue récemment est candidate si son âge, sa distance au
        nouveau visage et sa ressemblance passent les seuils. La plus
        ressemblante l'emporte.

        Returns:
            Vrai si une piste a été ressuscitée.
        """
        if not self.use_reid or not self._memory:
            return False
        self._expire_memory(frame_index)
        if not self._memory:
            return False
        signature = appearance_histogram(frame, detection, self.h_bins, self.s_bins)
        embedding = self._embed(frame, detection)
        if signature is None and embedding is None:
            return False
        height, width = frame.shape[:2]
        diagonal = math.hypot(width, height)
        best: tuple[float, float, _Memory, str] | None = None
        closest: tuple[float, float, float, int, str] | None = None  # pour expliquer un refus
        for entry in self._memory:
            score, threshold, kind = self._identity_score(
                entry.track.track_id, signature, embedding
            )
            last_x, last_y = entry.track.bbox.center
            new_x, new_y = detection.center
            distance = math.hypot(new_x - last_x, new_y - last_y) / diagonal
            threshold = self._ambiguous_threshold(kind, threshold, distance)
            margin = score - threshold
            if closest is None or margin > closest[0] - closest[1]:
                closest = (score, threshold, distance, entry.track.track_id, kind)
            if score < threshold or distance > self.reid_max_distance:
                continue
            # Une personne confirmée passe avant un fragment.
            margin += 0.0 if entry.track.confirmed else -1.0
            if best is None or margin > best[0] - best[1] + (
                0.0 if best[2].track.confirmed else -1.0
            ):
                best = (score, threshold, entry, kind)
        if best is None:
            if closest is not None:
                score, threshold, distance, track_id, kind = closest
                reasons = []
                if score < threshold:
                    reasons.append(f"ressemblance {score:.3f} < {threshold:.3f}")
                if distance > self.reid_max_distance:
                    reasons.append(f"distance {distance:.2f} > {self.reid_max_distance:.2f}")
                LOGGER.info(
                    "Re-identification refusee (plus proche : piste %s, %s %.2f, "
                    "distance %.2f diagonale ; %s) : nouveau numero.",
                    track_id,
                    kind,
                    score,
                    distance,
                    " et ".join(reasons) or "aucune raison",
                )
            return False
        score, _threshold, entry, kind = best
        track = entry.track
        if not self._init_handler(track.track_id, detection, frame):
            return False
        if not track.confirmed and self.late_window > 0:
            # Un fragment qui revient : nouvel essai pour devenir une personne.
            track.confirmed = True
            track.tentative = True
            self._tentative[track.track_id] = frame_index
        self._memory.remove(entry)
        if track in self.archived:
            self.archived.remove(track)
        if track.track_id in self.removed_ids:
            self.removed_ids.remove(track.track_id)
        track.bbox = detection
        track.misses = 0
        track.hits += 1
        track.alive = True
        self._last_seen[track.track_id] = frame_index
        track.append_center(frame_index)
        self.tracks.append(track)
        if embedding is not None:
            # Déjà calculée pour la comparaison : inutile de la refaire.
            self._add_embedding(track.track_id, embedding, detection)
            self._embedded_at[track.track_id] = frame_index
        self._attach_state(track.track_id, detection, frame)
        self.revived += 1
        LOGGER.info(
            "Piste %s re-identifiee apres %s frames (%s %.2f).",
            track.track_id,
            frame_index - entry.lost_at,
            kind,
            score,
        )
        return True

    def _late_revive(self, track_index: int, frame_index: int) -> None:
        """Rattache une piste à l'essai à une ancienne piste qui la reconnaît.

        La première détection d'un visage qui revient est souvent mauvaise
        (de profil, flou, coupé par le bord) : son empreinte ne ressemble pas
        assez à celle en mémoire, et un nouveau numéro est créé. Mesuré sur
        une vraie webcam : cosinus SFace de 0,21 à 0,32 au retour, alors que
        le visage était revenu au même endroit. Une piste née alors qu'un
        visage était en mémoire est donc comparée à nouveau à chaque
        empreinte rafraîchie (à chaque détection pendant son essai, puis
        toutes les ``refresh_every`` images) ; si l'une la reconnaît, la piste
        reprend l'ancien numéro et son historique est fusionné. Garde-fou :
        l'ancienne piste doit avoir disparu **avant** la naissance de la
        nouvelle (deux pistes simultanées sont deux personnes).
        """
        track = self.tracks[track_index]
        born = self._mergeable.get(track.track_id)
        if born is None or not self._memory:
            return
        self._expire_memory(frame_index)
        signature = self._signatures.get(track.track_id)
        embedding = self._embeddings.get(track.track_id)
        diagonal = math.hypot(*self._frame_size) if self._frame_size else 1.0
        best: tuple[float, _Memory, str, float] | None = None
        for entry in self._memory:
            if entry.last_seen >= born and not entry.duplicate:
                # Les deux pistes ont vu chacune un visage en même temps :
                # deux personnes. Une ancienne piste qui ne voyait plus rien
                # (cachée, seul Kalman la prolongeait) ou qui suivait un
                # autre visage (doublon) ne compte pas.
                continue
            score, threshold, kind = self._identity_score(
                entry.track.track_id, signature, embedding
            )
            last_x, last_y = entry.track.bbox.center
            new_x, new_y = track.bbox.center
            distance = math.hypot(new_x - last_x, new_y - last_y) / diagonal
            threshold = self._ambiguous_threshold(kind, threshold, distance)
            if score < threshold:
                continue  # même seuil que la ré-identification ordinaire
            if distance > self.reid_max_distance:
                continue
            margin = score - threshold + (0.0 if entry.track.confirmed else -1.0)
            if best is None or margin > best[3]:
                best = (score, entry, kind, margin)
        if best is None:
            return
        score, entry, kind, _margin = best
        old = entry.track
        self._memory.remove(entry)
        if old in self.archived:
            self.archived.remove(old)
        if old.track_id in self.removed_ids:
            self.removed_ids.remove(old.track_id)
        old.trajectory.extend(track.trajectory)
        old.observations.extend(track.observations)
        old.bbox = track.bbox
        old.hits += track.hits
        old.misses = 0
        old.alive = track.alive
        # Rattachée à une personne confirmée : plus d'essai. Rattachée à un
        # fragment : l'essai continue, depuis la naissance de la jeune piste.
        young_trial = self._tentative.get(track.track_id)
        if old.person_id is not None or young_trial is None:
            self._confirm(old)
        else:
            old.tentative = True
            self._tentative[old.track_id] = young_trial
            old.confirmed = True
        for store in (self._handlers, self._kalmans, self._signatures):
            if track.track_id in store:
                store[old.track_id] = store.pop(track.track_id)
        # Les deux galeries d'empreintes sont réunies (les plus récentes d'abord gardées).
        merged = self._embeddings.get(old.track_id, []) + self._embeddings.pop(track.track_id, [])
        if merged:
            self._embeddings[old.track_id] = merged[-self.gallery_size :]
        self._embedded_at[old.track_id] = frame_index
        self._embedded_at.pop(track.track_id, None)
        self._tentative.pop(track.track_id, None)
        self._mergeable.pop(track.track_id, None)
        self.tracks[track_index] = old
        self.merged += 1
        self.revived += 1
        LOGGER.info(
            "Piste %s rattachee a la piste %s, %s images apres sa creation (%s %.2f).",
            track.track_id,
            old.track_id,
            frame_index - born,
            kind,
            score,
        )

    def _identity_score(
        self,
        track_id: int,
        signature: np.ndarray | None,
        embedding: np.ndarray | None,
    ) -> tuple[float, float, str]:
        """Ressemblance entre une détection et une piste, avec son seuil.

        L'empreinte SFace est utilisée quand la piste et la détection en ont
        une ; sinon, la signature de couleurs.

        Returns:
            ``(score, seuil, nom de la mesure)``.
        """
        gallery = self._embeddings.get(track_id)
        queries = embedding if isinstance(embedding, list) else [embedding]
        if gallery and self._embedder is not None:
            score = self._gallery_similarity(gallery, queries)
            if score is not None:
                return score, self.embedding_min_similarity, "empreinte SFace"
        score = appearance_similarity(self._signatures.get(track_id), signature)
        return score, self.reid_min_similarity, "couleurs"

    def _embed(self, frame: np.ndarray, detection: BBox) -> np.ndarray | None:
        """Empreinte SFace d'une détection, si elle est possible."""
        if not self.use_embedding or detection.landmarks is None:
            return None
        if detection.w < self.embedding_min_face:
            return None  # visage trop petit : empreinte floue, la couleur sert
        if self._embedder is None:
            try:
                from src.face_embedding import FaceEmbedder

                self._embedder = FaceEmbedder(self._config)
            except (RuntimeError, FileNotFoundError, OSError, cv2.error) as exc:
                LOGGER.warning("Empreinte SFace indisponible (%s) : la couleur sert seule.", exc)
                self.use_embedding = False
                return None
        return self._embedder.embed(frame, detection)

    def _store_embedding(self, track_id: int, frame: np.ndarray, detection: BBox) -> None:
        """Rafraîchit l'empreinte d'une piste sur une détection confirmée.

        Une empreinte coûte ~30 ms sur CPU : elle n'est recalculée qu'une fois
        toutes les ``reid.embedding.refresh_every`` images par piste.
        """
        last = self._embedded_at.get(track_id)
        tentative = track_id in self._tentative
        if not tentative and last is not None and self._frame_index - last < self.embedding_refresh:
            return
        embedding = self._embed(frame, detection)
        if embedding is not None:
            self._add_embedding(track_id, embedding, detection)
            self._embedded_at[track_id] = self._frame_index
            self._stitch(track_id)

    def _add_embedding(self, track_id: int, embedding: np.ndarray, detection: BBox) -> None:
        """Ajoute une empreinte à la galerie d'une piste, si l'image est bonne.

        Une seule empreinte de référence ne suffit pas : prise sur une
        mauvaise image (profil, flou), elle fait échouer toutes les
        comparaisons suivantes. La galerie garde les ``gallery_size``
        dernières empreintes de **bonnes** images (détection sûre, visage non
        coupé par le bord) ; une piste sans galerie accepte la première venue.
        """
        gallery = self._embeddings.setdefault(track_id, [])
        if gallery and not self._good_view(detection):
            return
        if self._identity_conflict(track_id, gallery, embedding):
            return  # visage d'un autre : ne pollue pas la galerie
        gallery.append(embedding)
        del gallery[: -self.gallery_size]

    def _stitch(self, track_id: int) -> None:
        """Redonne son ancien numéro à une personne qui revient.

        La ré-identification ordinaire ne compare un visage qui revient qu'à
        sa première détection et pendant son essai ; une personne mal vue à ce
        moment reçoit un nouveau numéro. Ici, chaque fois que la galerie d'une
        personne confirmée s'enrichit, elle est comparée à toutes les autres
        personnes. Deux numéros sont réunis si :

        * leurs morceaux ne se sont jamais vus en même temps (au plus
          ``stitch.max_overlap`` images communes : deux visages simultanés
          sont deux personnes) ;
        * leurs galeries se ressemblent (cosinus >= ``stitch.min_similarity``).

        Le plus petit numéro est gardé, puis le dernier numéro attribué
        prend la place libérée : les numéros restent 1, 2, 3… sans trou.
        """
        if not self.stitch_enabled or self._embedder is None:
            return
        track = next((t for t in self.tracks if t.track_id == track_id), None)
        if track is None or track.person_id is None:
            return
        pieces: dict[int, list[Track]] = {}
        for piece in [*self.tracks, *self.archived]:
            if piece.person_id is not None:
                pieces.setdefault(piece.person_id, []).append(piece)
        mine = pieces.get(track.person_id, [])
        my_frames = {frame for piece in mine for frame, *_ in piece.trajectory}
        my_gallery = [e for piece in mine for e in self._embeddings.get(piece.track_id, [])]
        best: tuple[float, int] | None = None
        for person, others in pieces.items():
            if person == track.person_id or any(piece in self.tracks for piece in others):
                continue  # encore à l'écran en même temps : une autre personne
            frames = {frame for piece in others for frame, *_ in piece.trajectory}
            if len(frames & my_frames) > self.stitch_max_overlap:
                continue
            gallery = [e for piece in others for e in self._embeddings.get(piece.track_id, [])]
            if not gallery:
                continue
            score = self._gallery_similarity(gallery, my_gallery)
            if score is not None and score >= self.stitch_similarity:
                if best is None or score > best[0]:
                    best = (score, person)
        if best is None:
            return
        score, person = best
        keep, drop = sorted((person, track.person_id))
        LOGGER.info(
            "Personne %s reconnue : c'est la personne %s (empreinte %.3f).",
            drop,
            keep,
            score,
        )
        self._renumber(drop, keep)
        last = self._next_person - 1
        if drop != last:
            self._renumber(last, drop)
            LOGGER.info("Personne %s renumerotee %s (numeros sans trou).", last, drop)
        self._next_person -= 1
        self.stitched += 1

    def _renumber(self, old: int, new: int) -> None:
        """Change le numéro de personne de tous les morceaux d'une personne."""
        for piece in [*self.tracks, *self.archived]:
            if piece.person_id == old:
                piece.person_id = new

    def _ambiguous_threshold(self, kind: str, threshold: float, distance: float) -> float:
        """Seuil SFace selon l'endroit où le visage réapparaît.

        Entre ``min_similarity`` (0,363) et ``revive_min_similarity`` (0,40),
        l'empreinte ne départage pas bien deux personnes sur une webcam :
        mesuré, une vraie reconnaissance à 0,37-0,39 (même personne revenue
        au même endroit) et une fausse à 0,37 (une autre personne entrée
        ailleurs). Dans cette zone, la ressemblance n'est acceptée que si le
        visage réapparaît **près** de l'ancien (``ambiguous_max_distance``,
        en fraction de la diagonale).
        """
        if kind != "empreinte SFace" or distance <= self.ambiguous_max_distance:
            return threshold
        return max(threshold, self.revive_min_similarity)

    def _identity_conflict(
        self, track_id: int, gallery: list[np.ndarray], embedding: np.ndarray
    ) -> bool:
        """Vrai si une bonne image montre un autre visage que celui de la piste.

        Un tracker peut glisser d'un visage à un autre (deux personnes
        proches, l'une qui sort pendant que l'autre entre) : la piste suit
        alors quelqu'un d'autre **sous le même numéro**. L'empreinte le voit :
        deux personnes différentes donnent un cosinus proche de 0. Après
        ``conflict_count`` conflits de suite, la piste est coupée (elle
        retourne en mémoire avec sa galerie intacte) et le visage suivi
        recevra son propre numéro à la détection suivante.
        """
        track = next((t for t in self.tracks if t.track_id == track_id), None)
        if self.conflict_count <= 0 or track is None or track.person_id is None or len(gallery) < 3:
            return False
        score = self._gallery_similarity(gallery, [embedding])
        if score is None or score >= self.conflict_similarity:
            self._conflicts.pop(track_id, None)
            return False
        count = self._conflicts.get(track_id, 0) + 1
        self._conflicts[track_id] = count
        if count >= self.conflict_count:
            LOGGER.info(
                "Personne %s (piste %s) : le cadre suit un autre visage "
                "(empreinte %.2f < %.2f) : piste coupee.",
                track.person_id,
                track_id,
                score,
                self.conflict_similarity,
            )
            track.misses = self.max_misses
            track.alive = False
            self._conflicts.pop(track_id, None)
            self.identity_splits += 1
        return True

    def _good_view(self, detection: BBox) -> bool:
        """Vrai si la détection est sûre et que le visage n'est pas coupé."""
        if detection.confidence < self.gallery_min_score:
            return False
        if self._frame_size is None:
            return True
        width, height = self._frame_size
        border = 2.0
        return (
            detection.x > border
            and detection.y > border
            and detection.x + detection.w < width - border
            and detection.y + detection.h < height - border
        )

    def _gallery_similarity(
        self, gallery: list[np.ndarray], queries: list[np.ndarray | None]
    ) -> float | None:
        """Meilleur cosinus entre une galerie et des empreintes à comparer."""
        if self._embedder is None:
            return None
        scores = [
            self._embedder.similarity(reference, query)
            for reference in gallery
            for query in queries
            if query is not None
        ]
        scores = [score for score in scores if score is not None]
        return max(scores) if scores else None

    def _expire_memory(self, frame_index: int) -> None:
        """Oublie les pistes perdues depuis trop longtemps.

        Une piste qui a une empreinte SFace est gardée plus longtemps
        (``reid.embedding.max_age``) : l'empreinte reconnaît le visage lui-même,
        le risque de la donner à quelqu'un d'autre reste faible.
        """
        self._memory = [
            entry
            for entry in self._memory
            if frame_index - entry.lost_at <= self._max_age(entry.track.track_id)
        ]

    def _max_age(self, track_id: int) -> int:
        """Durée de mémoire d'une piste perdue, en images."""
        if self.use_embedding and track_id in self._embeddings:
            return max(self.reid_max_age, self.embedding_max_age)
        return self.reid_max_age
