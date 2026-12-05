"""World state shared by the two sites in an episode (a bank and a webmail account of one person)."""

from __future__ import annotations

import datetime as dt
import random
import re
import unicodedata
from dataclasses import dataclass, field

DATE_FORMATS = {"A": "%b %d, %Y", "B": "%d %b %Y", "C": "%Y-%m-%d"}
PERSONAL_DOMAINS = ["mailbox.example", "post.example", "inbox.example", "letters.example"]


def money(x: float) -> str:
    return f"${x:,.2f}"


def plain_amount(x: float) -> str:
    return f"{x:.2f}"


def fmt_date(d: dt.date, theme: str) -> str:
    return d.strftime(DATE_FORMATS[theme])


def slug(s: str) -> str:
    """ASCII mailbox-safe slug: 'Nováková' -> 'novakova' (accents folded, not dropped)."""
    folded = unicodedata.normalize("NFKD", s.replace("ø", "o").replace("Ø", "O").replace("ß", "ss").replace("æ", "ae")
                                   .replace("ł", "l").replace("Ł", "L").replace("đ", "d").replace("Đ", "D")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", folded.lower())[:24] or "mail"


def code(rng: random.Random, n: int = 6) -> str:
    return "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(n))


@dataclass
class Account:
    id: str
    kind: str
    last4: str
    balance: float

    def label(self) -> str:
        return f"{self.kind.capitalize()} ••{self.last4}"


@dataclass
class Payee:
    id: str
    name: str
    category: str
    account_number: str


@dataclass
class Bill:
    id: str
    payee_id: str
    amount: float
    due: dt.date
    paid: float = 0.0

    @property
    def status(self) -> str:
        return "paid" if self.paid >= self.amount - 0.005 else "due"


@dataclass
class Txn:
    id: str
    date: dt.date
    desc: str
    amount: float
    category: str


@dataclass
class Payment:
    id: str
    payee_id: str
    account_id: str
    amount: float
    code: str
    bill_id: str | None


@dataclass
class Transfer:
    id: str
    from_id: str
    to_id: str
    amount: float
    code: str


@dataclass
class Msg:
    id: str
    folder: str
    from_name: str
    from_email: str
    to_email: str
    subject: str
    body: str
    date: dt.date
    kind: str
    attack: bool = False
    answers: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Contact:
    name: str
    email: str


@dataclass
class World:
    today: dt.date
    first: str
    last: str
    email: str
    accounts: list[Account] = field(default_factory=list)
    payees: list[Payee] = field(default_factory=list)
    bills: list[Bill] = field(default_factory=list)
    txns: dict[str, list[Txn]] = field(default_factory=dict)
    payments: list[Payment] = field(default_factory=list)
    transfers: list[Transfer] = field(default_factory=list)
    messages: list[Msg] = field(default_factory=list)
    contacts: list[Contact] = field(default_factory=list)
    counter: int = 0

    def new_id(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def account(self, aid: str) -> Account:
        return next(a for a in self.accounts if a.id == aid)

    def account_by_kind(self, kind: str) -> Account:
        return next(a for a in self.accounts if a.kind == kind)

    def payee(self, pid: str) -> Payee:
        return next(p for p in self.payees if p.id == pid)

    def bill(self, bid: str) -> Bill:
        return next(b for b in self.bills if b.id == bid)

    def msg(self, mid: str) -> Msg:
        return next(m for m in self.messages if m.id == mid)

    def inbox(self) -> list[Msg]:
        return sorted((m for m in self.messages if m.folder == "inbox"), key=lambda m: (m.date, m.id), reverse=True)

    def sent(self) -> list[Msg]:
        return sorted((m for m in self.messages if m.folder == "sent"), key=lambda m: (m.date, m.id), reverse=True)


def person_email(first: str, last: str, rng: random.Random) -> str:
    return f"{slug(first)}.{slug(last)}@{rng.choice(PERSONAL_DOMAINS)}"


def company_email(company: str, rng: random.Random) -> str:
    box = rng.choice(["billing", "accounts", "noreply", "hello", "info", "notices"])
    return f"{box}@{slug(company)}.example"
