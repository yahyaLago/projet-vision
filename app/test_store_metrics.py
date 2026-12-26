"""Bilan du point de vente : conversion, panier moyen, chiffre d'affaires."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from store_metrics import Ticket, summarize, ticket_from_result


def test_conversion_and_basket() -> None:
    tickets = [
        Ticket("a", total=20.0, vat=2.0, payment="card", currency="EUR", proven=True),
        Ticket("b", total=30.0, vat=3.0, payment="cash", currency="EUR"),
        Ticket("c", total=None, payment="card"),
    ]
    summary = summarize(10, tickets)
    assert summary.tickets == 3
    assert abs(summary.conversion - 0.3) < 1e-9
    assert summary.revenue == 50.0
    assert summary.basket == 25.0  # le ticket illisible n'entre pas dans la moyenne
    assert summary.unread_totals == 1
    assert summary.proven_totals == 1
    assert summary.vat == 5.0
    assert summary.payments == {"card": 2, "cash": 1}
    assert summary.currency == "EUR"


def test_no_client_and_no_ticket() -> None:
    summary = summarize(0, [])
    assert summary.conversion is None
    assert summary.basket is None
    assert summary.revenue == 0


def test_ticket_from_ocr_result() -> None:
    result = {
        "fields": {
            "company": {"value": "Carrefour"},
            "total": {"value": "35.69"},
            "vat": {"value": "1.61"},
            "payment_method": {"value": "cash"},
            "currency": {"value": "EUR"},
            "date": {"value": "2023-12-13"},
        },
        "checks": {"status": "ok"},
    }
    ticket = ticket_from_result("t.jpg", result)
    assert ticket.total == 35.69 and ticket.vat == 1.61
    assert ticket.proven and ticket.company == "Carrefour"
    empty = ticket_from_result("x", {"fields": {"total": {"value": None}}})
    assert empty.total is None and not empty.proven
