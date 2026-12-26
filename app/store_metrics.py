"""Bilan du point de vente : relier les clients comptés et les tickets lus.

C'est ce qui donne son sens aux deux outils réunis. Avec le nombre de
clients (module 1) et les tickets de la même période (module 2) :

- **taux de conversion** = tickets ÷ clients : la part des visiteurs qui
  achètent ;
- **panier moyen** = chiffre d'affaires ÷ tickets ;
- **chiffre d'affaires**, TVA, répartition des moyens de paiement.

Un ticket sans total lisible compte comme un achat (il y a eu passage en
caisse) mais n'entre pas dans le chiffre d'affaires : il est signalé.

Module sans Streamlit, pour pouvoir le tester directement.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Ticket:
    """Ce que le bilan retient d'une fiche extraite par l'OCR."""

    name: str
    company: str | None = None
    date: str | None = None
    total: float | None = None
    vat: float | None = None
    payment: str | None = None
    currency: str | None = None
    proven: bool = False  # total vérifié par les articles ou le paiement


@dataclass
class StoreSummary:
    """Indicateurs du bilan."""

    clients: int
    tickets: int
    revenue: float
    vat: float
    conversion: float | None  # None si aucun client compté
    basket: float | None  # None si aucun total lu
    unread_totals: int
    proven_totals: int
    payments: dict[str, int] = field(default_factory=dict)
    currency: str | None = None


def _number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def ticket_from_result(name: str, result: dict) -> Ticket:
    """Fiche JSON de l'OCR (``document_0000.json``) → ``Ticket``."""
    fields = result.get("fields") or {}

    def value(key: str) -> object:
        return (fields.get(key) or {}).get("value")

    checks = result.get("checks") or {}
    return Ticket(
        name=name,
        company=value("company") or None,
        date=value("date") or None,
        total=_number(value("total")),
        vat=_number(value("vat")),
        payment=value("payment_method") or None,
        currency=value("currency") or None,
        proven=checks.get("status") == "ok",
    )


def summarize(clients: int, tickets: list[Ticket]) -> StoreSummary:
    """Calcule le bilan.

    Le taux de conversion peut dépasser 100 % si des clients n'ont pas été
    vus par la caméra (de dos, hors champ) : il est renvoyé tel quel, à
    l'interface de le signaler.
    """
    totals = [ticket.total for ticket in tickets if ticket.total is not None]
    revenue = round(sum(totals), 2)
    currencies = Counter(ticket.currency for ticket in tickets if ticket.currency)
    return StoreSummary(
        clients=clients,
        tickets=len(tickets),
        revenue=revenue,
        vat=round(sum(ticket.vat for ticket in tickets if ticket.vat is not None), 2),
        conversion=len(tickets) / clients if clients > 0 else None,
        basket=round(revenue / len(totals), 2) if totals else None,
        unread_totals=len(tickets) - len(totals),
        proven_totals=sum(1 for ticket in tickets if ticket.proven and ticket.total is not None),
        payments=dict(Counter(ticket.payment or "inconnu" for ticket in tickets).most_common()),
        currency=currencies.most_common(1)[0][0] if currencies else None,
    )
