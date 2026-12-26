"""Historique du point de vente : chaque analyse et chaque ticket, dans SQLite.

Une base locale (un seul fichier, aucun serveur) garde ce que l'interface a
mesuré, pour suivre le magasin dans le temps :

- ``analyses`` : une ligne par analyse de la page Clients (date, source,
  clients, présence moyenne, entrées, sorties) ;
- ``visits`` : une ligne par personne d'une analyse, avec son **heure
  d'arrivée** (début de l'analyse + instant où elle apparaît) : c'est ce qui
  donne l'**affluence par heure** ;
- ``tickets`` : une ligne par ticket lu (société, date, total, paiement…).

Le bilan par jour réunit les clients et les tickets du même jour (jour de
l'analyse et jour de lecture du ticket) : conversion et panier moyen par jour.
Export Excel : une feuille par table, plus le bilan par jour.

Emplacement : ``frontend/data/historique.sqlite`` (non versionné), ou la
variable d'environnement ``PROJET_VISION_DB`` (utilisée par les tests).
Aucune image ni empreinte de visage n'y est enregistrée : seulement des
nombres et des heures.
"""

from __future__ import annotations

import io
import os
import random
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from store_metrics import Ticket

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "historique.sqlite"
DEMO_PATH = DEFAULT_PATH.with_name("demo.sqlite")
DEMO_SOURCE = "simulation (démo)"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    source TEXT NOT NULL,
    clients INTEGER NOT NULL,
    mean_presence_s REAL,
    entries INTEGER,
    exits INTEGER
);
CREATE TABLE IF NOT EXISTS visits (
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL,
    arrival TEXT NOT NULL,
    presence_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    added_at TEXT NOT NULL,
    file TEXT NOT NULL,
    company TEXT,
    ticket_date TEXT,
    total REAL,
    vat REAL,
    payment TEXT,
    currency TEXT,
    proven INTEGER NOT NULL DEFAULT 0
);
"""


def database_path() -> Path:
    return Path(os.environ.get("PROJET_VISION_DB") or DEFAULT_PATH)


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Ouvre (et crée au besoin) la base."""
    target = path or database_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection


def record_analysis(
    connection: sqlite3.Connection,
    started_at: datetime,
    source: str,
    people: list[dict],
    entries: int | None = None,
    exits: int | None = None,
) -> int:
    """Enregistre une analyse et ses visiteurs ; renvoie son identifiant.

    ``people`` : une ligne par personne, avec ``Personne``, ``Arrivée (s)`` et
    ``Présence (s)`` (le format du tableau de bord).
    """
    presences = [float(row["Présence (s)"]) for row in people]
    cursor = connection.execute(
        "INSERT INTO analyses (started_at, source, clients, mean_presence_s, entries, exits) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            started_at.isoformat(timespec="seconds"),
            source,
            len(people),
            sum(presences) / len(presences) if presences else None,
            entries,
            exits,
        ),
    )
    analysis_id = int(cursor.lastrowid)
    connection.executemany(
        "INSERT INTO visits (analysis_id, person_id, arrival, presence_s) VALUES (?, ?, ?, ?)",
        [
            (
                analysis_id,
                int(row["Personne"]),
                (started_at + timedelta(seconds=float(row["Arrivée (s)"]))).isoformat(timespec="seconds"),
                float(row["Présence (s)"]),
            )
            for row in people
        ],
    )
    connection.commit()
    return analysis_id


def record_ticket(connection: sqlite3.Connection, ticket: Ticket, added_at: datetime) -> None:
    """Enregistre un ticket lu (un même fichier lu deux fois le même jour : une ligne)."""
    day = added_at.date().isoformat()
    connection.execute(
        "DELETE FROM tickets WHERE file = ? AND substr(added_at, 1, 10) = ?", (ticket.name, day)
    )
    connection.execute(
        "INSERT INTO tickets (added_at, file, company, ticket_date, total, vat, payment, currency, proven) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            added_at.isoformat(timespec="seconds"),
            ticket.name,
            ticket.company,
            ticket.date,
            ticket.total,
            ticket.vat,
            ticket.payment,
            ticket.currency,
            int(ticket.proven),
        ),
    )
    connection.commit()


def daily_summary(connection: sqlite3.Connection) -> list[dict]:
    """Bilan par jour, du plus récent au plus ancien."""
    clients = {
        row["day"]: (row["clients"], row["entries"])
        for row in connection.execute(
            "SELECT substr(started_at, 1, 10) AS day, SUM(clients) AS clients, "
            "SUM(entries) AS entries FROM analyses GROUP BY day"
        )
    }
    sales = {
        row["day"]: (row["tickets"], row["revenue"], row["with_total"])
        for row in connection.execute(
            "SELECT substr(added_at, 1, 10) AS day, COUNT(*) AS tickets, "
            "SUM(total) AS revenue, COUNT(total) AS with_total FROM tickets GROUP BY day"
        )
    }
    rows = []
    for day in sorted(set(clients) | set(sales), reverse=True):
        visitors, entries = clients.get(day, (0, None))
        tickets, revenue, with_total = sales.get(day, (0, None, 0))
        rows.append({
            "Jour": day,
            "Clients": int(visitors or 0),
            "Entrées": None if entries is None else int(entries),
            "Tickets": int(tickets),
            "Chiffre d'affaires": round(float(revenue or 0.0), 2),
            "Conversion": round(tickets / visitors, 3) if visitors else None,
            "Panier moyen": round(float(revenue) / with_total, 2) if with_total else None,
        })
    return rows


def hourly_traffic(connection: sqlite3.Connection) -> dict[int, int]:
    """Arrivées de clients par heure de la journée (0 à 23), tous jours confondus."""
    counts = Counter(
        datetime.fromisoformat(row["arrival"]).hour
        for row in connection.execute("SELECT arrival FROM visits")
    )
    return {hour: counts.get(hour, 0) for hour in range(24)}


def is_empty(connection: sqlite3.Connection) -> bool:
    analyses = connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    tickets = connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    return analyses == 0 and tickets == 0


def clear(connection: sqlite3.Connection) -> None:
    """Efface tout l'historique."""
    connection.executescript("DELETE FROM visits; DELETE FROM analyses; DELETE FROM tickets;")
    connection.commit()


def to_excel(connection: sqlite3.Connection) -> bytes:
    """Classeur Excel : bilan par jour, analyses, visiteurs, tickets."""
    import pandas as pd  # importé ici : seulement pour l'export

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame(daily_summary(connection)).to_excel(writer, sheet_name="Bilan par jour", index=False)
        for table, sheet in (("analyses", "Analyses"), ("visits", "Visiteurs"), ("tickets", "Tickets")):
            pd.read_sql_query(f"SELECT * FROM {table}", connection).to_excel(
                writer, sheet_name=sheet, index=False
            )
    return buffer.getvalue()


def _simulated_people(rng: random.Random, count: int, first_id: int) -> list[tuple[int, float, float]]:
    """Visiteurs simulés : (numéro, heure d'arrivée en heures, présence en s).

    Deux pointes, midi et fin d'après-midi, comme dans un commerce de quartier.
    """
    people = []
    for index in range(count):
        peak = rng.choice((12.5, 18.0, 18.0, 15.0))
        hour = min(21.5, max(9.0, rng.gauss(peak, 1.4)))
        people.append((first_id + index, hour, round(rng.uniform(25, 420), 1)))
    return people


def fill_demo(
    connection: sqlite3.Connection,
    tickets: list[Ticket],
    today_people: list[dict],
    now: datetime,
    extra_today: int = 28,
    days: int = 7,
    seed: int = 7,
) -> None:
    """Remplit une base de **démonstration** : une semaine d'activité simulée.

    Aujourd'hui : l'analyse réelle de la vidéo de démo (``today_people``), plus
    ``extra_today`` visiteurs simulés, et tous les ``tickets`` réellement lus.
    Jours précédents : visiteurs simulés et un tirage parmi ces mêmes tickets.
    Les analyses simulées portent la source ``simulation (démo)`` : rien ne
    se confond avec un vrai historique, qui est dans un autre fichier.
    """
    clear(connection)
    rng = random.Random(seed)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if today_people:
        record_analysis(connection, now.replace(second=0, microsecond=0), "vidéo de démonstration", today_people)
    for back in range(days - 1, -1, -1):
        day = midnight - timedelta(days=back)
        count = extra_today if back == 0 else rng.randint(18, 42)
        people = [
            {"Personne": number, "Arrivée (s)": hour * 3600, "Présence (s)": presence}
            for number, hour, presence in _simulated_people(rng, count, 1)
        ]
        record_analysis(connection, day, DEMO_SOURCE, people)
        sold = tickets if back == 0 else rng.sample(tickets, min(len(tickets), max(1, round(count * rng.uniform(0.25, 0.45)))))
        for ticket in sold:
            record_ticket(connection, ticket, day + timedelta(hours=rng.uniform(10, 20)))
