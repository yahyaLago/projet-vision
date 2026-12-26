"""Tests de l'historique SQLite : bilan par jour, affluence par heure, export."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import history
import pytest
from store_metrics import Ticket

PEOPLE = [
    {"Personne": 1, "Arrivée (s)": 0.0, "Présence (s)": 30.0},
    {"Personne": 2, "Arrivée (s)": 3700.0, "Présence (s)": 90.0},  # une heure plus tard
]


def ticket(name: str, total: float | None) -> Ticket:
    return Ticket(name=name, company="Épicerie", date="2026-12-01", total=total, vat=None,
                  payment="cash", currency="MAD", proven=total is not None)


@pytest.fixture
def connection(tmp_path: Path) -> sqlite3.Connection:
    with closing(history.connect(tmp_path / "h.sqlite")) as handle:
        yield handle


def test_daily_summary_joins_clients_and_tickets(connection: sqlite3.Connection) -> None:
    day = datetime(2026, 12, 1, 11, 0)
    history.record_analysis(connection, day, "vidéo", PEOPLE, entries=2, exits=1)
    history.record_ticket(connection, ticket("a.jpg", 40.0), day)
    history.record_ticket(connection, ticket("b.jpg", None), day)  # total illisible
    rows = history.daily_summary(connection)
    assert rows == [{
        "Jour": "2026-12-01", "Clients": 2, "Entrées": 2, "Tickets": 2,
        "Chiffre d'affaires": 40.0, "Conversion": 1.0, "Panier moyen": 40.0,
    }]


def test_same_ticket_read_twice_the_same_day_counts_once(connection: sqlite3.Connection) -> None:
    day = datetime(2026, 12, 1, 9, 0)
    history.record_ticket(connection, ticket("a.jpg", 10.0), day)
    history.record_ticket(connection, ticket("a.jpg", 12.0), day.replace(hour=15))
    assert history.daily_summary(connection)[0]["Chiffre d'affaires"] == 12.0


def test_hourly_traffic_uses_arrival_time(connection: sqlite3.Connection) -> None:
    history.record_analysis(connection, datetime(2026, 12, 1, 11, 59), "vidéo", PEOPLE)
    traffic = history.hourly_traffic(connection)
    assert traffic[11] == 1 and traffic[13] == 1 and sum(traffic.values()) == 2


def test_clear_and_is_empty(connection: sqlite3.Connection) -> None:
    assert history.is_empty(connection)
    history.record_analysis(connection, datetime(2026, 12, 1), "vidéo", PEOPLE)
    assert not history.is_empty(connection)
    history.clear(connection)
    assert history.is_empty(connection)
    assert connection.execute("SELECT COUNT(*) FROM visits").fetchone()[0] == 0


def test_demo_week_is_deterministic(connection: sqlite3.Connection) -> None:
    tickets = [ticket(f"t{i}.jpg", 10.0 + i) for i in range(12)]
    now = datetime(2026, 12, 7, 16, 0)
    history.fill_demo(connection, tickets, PEOPLE, now)
    rows = history.daily_summary(connection)
    assert len(rows) == 7
    today = rows[0]
    assert today["Jour"] == "2026-12-07"
    assert today["Clients"] == 2 + 28 and today["Tickets"] == 12
    assert today["Conversion"] == pytest.approx(12 / 30, abs=1e-3)
    first = [dict(row) for row in rows]
    history.fill_demo(connection, tickets, PEOPLE, now)  # même graine : mêmes chiffres
    assert history.daily_summary(connection) == first


def test_excel_export_has_four_sheets(connection: sqlite3.Connection) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    import io

    history.record_analysis(connection, datetime(2026, 12, 1, 10), "vidéo", PEOPLE)
    book = openpyxl.load_workbook(io.BytesIO(history.to_excel(connection)))
    assert book.sheetnames == ["Bilan par jour", "Analyses", "Visiteurs", "Tickets"]
