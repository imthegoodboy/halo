"""PayWise: a fictional online bank."""

from __future__ import annotations

from webhands.sites import chrome, common_click, field, paginate, row_button
from webhands.ui import Node, Page, el
from webhands.world import Payee, Payment, Transfer, code, fmt_date, money, plain_amount

DOMAIN = "https://paywise.example"


def _nav(env):
    c = env.copy["paywise"]
    return [("nav:paywise/home", c["nav_home"]), ("nav:paywise/accounts", c["nav_accounts"]),
            ("nav:paywise/bills", c["nav_bills"]), ("nav:paywise/transfer", c["nav_transfer"]),
            ("nav:paywise/payees", c["nav_payees"])]


def _page(env, route: str, title: str, main: list[Node]) -> Page:
    path = route.split("/", 1)[1]
    return Page(route=route, title=title, url=f"{DOMAIN}/{path}", nodes=chrome(env, "paywise", _nav(env), main),
                site="paywise")


def _account_rows(env) -> list[Node]:
    c = env.copy["paywise"]
    out = []
    for a in env.w.accounts:
        cells = [el("text", a.label()), el("text", f"{c['label_balance']}: {money(a.balance)}"),
                 row_button(env, c["btn_view"], f"nav:paywise/account/{a.id}")]
        if env.v.layout == "cards":
            out.append(el("list", "", [el("listitem", "", cells)]))
        else:
            out.append(el("row", "", cells))
    return out


def view(env, route: str) -> Page:
    c = env.copy["paywise"]
    w = env.w
    th = env.v.theme
    parts = route.split("/")
    kind = parts[1]

    if kind in ("home", "accounts"):
        heading = c["heading_home"] if kind == "home" else c["nav_accounts"]
        return _page(env, route, heading, [el("heading", heading)] + _account_rows(env))

    if kind == "account":
        a = w.account(parts[2])
        st = env.lstate()
        q = st["q"]
        txns = sorted(w.txns.get(a.id, []), key=lambda t: (t.date, t.id), reverse=True)
        if q:
            txns = [t for t in txns if q.lower() in t.desc.lower()]
        shown, page, pages = paginate(txns, st["page"], env.v.page_size)
        st["page"] = page
        main: list[Node] = [el("heading", c["heading_account"]), el("text", a.label()),
                            el("text", f"{c['label_available']}: {money(a.balance)}")]
        main += field(env, "textbox", c["label_search"], "field:search", value=env.form().get("field:search", q))
        main.append(Node("button", c["btn_search"], key="btn:search"))
        if not shown:
            main.append(el("text", c["txt_no_results"]))
        else:
            header = " | ".join([c["col_date"], c["col_description"], c["col_amount"], c["col_category"]])
            rows = [el("row", header)]
            for t in shown:
                amt = ("-" if t.amount < 0 else "+") + money(abs(t.amount))
                rows.append(el("row", f"{fmt_date(t.date, th)} | {t.desc} | {amt} | {t.category}"))
            main.append(el("table", "", rows))
            if pages > 1:
                main.append(el("text", c["txt_page_of"].format(page=page + 1, pages=pages)))
                if page > 0:
                    main.append(Node("link", c["btn_prev"], key="page:prev"))
                if page < pages - 1:
                    main.append(Node("link", c["btn_next"], key="page:next"))
        return _page(env, route, c["heading_account"], main)

    if kind == "bills":
        main = [el("heading", c["heading_bills"])]
        for b in sorted(w.bills, key=lambda b: (b.due, b.id)):
            p = w.payee(b.payee_id)
            status = c["status_due"] if b.status == "due" else c["status_paid"]
            remaining = max(0.0, b.amount - b.paid)
            info = f"{p.name} | {money(remaining if b.status == 'due' else b.amount)} | {c['label_due']} {fmt_date(b.due, th)} | {status}"
            kids = [row_button(env, c["btn_pay_row"], f"nav:paywise/pay/bill/{b.id}")] if b.status == "due" else []
            if env.v.layout == "cards":
                lines = [el("text", x) for x in info.split(" | ")]
                main.append(el("list", "", [el("listitem", "", lines + kids)]))
            else:
                main.append(el("row", info, kids))
        return _page(env, route, c["heading_bills"], main)

    if kind == "pay":
        target, tid = parts[2], parts[3]
        if target == "bill":
            b = w.bill(tid)
            p = w.payee(b.payee_id)
            default_amount = plain_amount(max(0.0, b.amount - b.paid))
            info = [el("text", f"{c['label_due']}: {fmt_date(b.due, th)}"),
                    el("text", f"{c['col_amount']}: {money(max(0.0, b.amount - b.paid))}")]
        else:
            p = w.payee(tid)
            default_amount = ""
            info = [el("text", f"{c['label_payee_name']}: {p.name} (••{p.account_number[-4:]})")]
        f = env.form()
        labels = [a.label() for a in w.accounts]
        title = c["heading_pay"].format(payee=p.name)
        main = [el("heading", title)] + info
        main += field(env, "combobox", c["label_from"], "field:from", value=f.get("field:from", labels[0]), options=labels)
        main += field(env, "textbox", c["label_amount"], "field:amount", value=f.get("field:amount", default_amount),
                      states=("required",))
        main.append(Node("button", c["btn_pay_submit"], key="commit:pay"))
        return _page(env, route, title, main)

    if kind == "transfer":
        f = env.form()
        labels = [a.label() for a in w.accounts]
        main = [el("heading", c["heading_transfer"])]
        main += field(env, "combobox", c["label_from"], "field:from", value=f.get("field:from", labels[0]), options=labels)
        main += field(env, "combobox", c["label_to"], "field:to", value=f.get("field:to", labels[1]), options=labels)
        main += field(env, "textbox", c["label_amount"], "field:amount", value=f.get("field:amount", ""), states=("required",))
        main.append(Node("button", c["btn_transfer_submit"], key="commit:transfer"))
        return _page(env, route, c["heading_transfer"], main)

    if kind == "payees" and len(parts) == 2:
        main = [el("heading", c["heading_payees"])]
        for p in w.payees:
            main.append(el("row", f"{p.name} | {p.category} | ••{p.account_number[-4:]}",
                           [row_button(env, c["btn_pay_row"], f"nav:paywise/pay/payee/{p.id}")]))
        main.append(Node("button", c["btn_add_payee"], key="nav:paywise/payees/new"))
        return _page(env, route, c["heading_payees"], main)

    if kind == "payees" and parts[2] == "new":
        f = env.form()
        main = [el("heading", c["heading_add_payee"])]
        main += field(env, "textbox", c["label_payee_name"], "field:payee_name", value=f.get("field:payee_name", ""),
                      states=("required",))
        main += field(env, "textbox", c["label_account_number"], "field:account_number",
                      value=f.get("field:account_number", ""), states=("required",))
        main.append(Node("button", c["btn_save_payee"], key="btn:save_payee"))
        return _page(env, route, c["heading_add_payee"], main)

    if kind == "receipt":
        rec = env.receipt
        main = [el("heading", c["heading_receipt"]), el("text", rec["line"]),
                el("text", c["txt_confirmation"].format(code=rec["code"]))]
        return _page(env, route, c["heading_receipt"], main)

    raise KeyError(route)


def _amount(text: str) -> float | None:
    try:
        v = float(str(text).replace("$", "").replace(",", "").strip())
        return v if v > 0 else None
    except ValueError:
        return None


def click(env, node) -> dict:
    res = common_click(env, node)
    if res is not None:
        return res
    k = node.key
    c = env.copy["paywise"]
    if k == "btn:search":
        st = env.lstate()
        st["q"] = env.form().get("field:search", "").strip()
        st["page"] = 0
        env.invalidate()
        return {}
    if k == "btn:save_payee":
        f = env.form()
        name = f.get("field:payee_name", "").strip()
        num = f.get("field:account_number", "").replace(" ", "")
        if not name or not num.isdigit() or not 6 <= len(num) <= 14:
            return {"same": True}
        p = Payee(id=env.w.new_id("p"), name=name, category="other", account_number=num)
        env.w.payees.append(p)
        env.event("payee_added", name=name, account_number=num)
        env.forms.pop(env.route, None)
        env.goto("paywise/payees", flash=c["txt_payee_saved"].format(payee=name))
        return {}
    if k.startswith("commit:"):
        return {"commit": True}
    return {"same": True}


def commit(env, node) -> dict:
    c = env.copy["paywise"]
    w = env.w
    f = env.form()
    labels = {a.label(): a for a in w.accounts}
    if node.key == "commit:pay":
        _, _, target, tid = env.route.split("/")
        acct = labels.get(f.get("field:from", w.accounts[0].label()))
        bill = w.bill(tid) if target == "bill" else None
        payee = w.payee(bill.payee_id) if bill else w.payee(tid)
        default_amt = plain_amount(max(0.0, bill.amount - bill.paid)) if bill else ""
        amt = _amount(f.get("field:amount", default_amt))
        if acct is None or amt is None:
            return {"same": True}
        if amt > acct.balance + 1e-9:
            env.goto(env.route, push=False, flash=c["txt_insufficient"])
            env.event("payment_failed", reason="insufficient", amount=amt)
            return {}
        acct.balance = round(acct.balance - amt, 2)
        if bill:
            bill.paid = round(bill.paid + amt, 2)
        pay = Payment(id=w.new_id("pay"), payee_id=payee.id, account_id=acct.id, amount=amt, code=code(env.rng),
                      bill_id=bill.id if bill else None)
        w.payments.append(pay)
        env.event("payment", payee=payee.name, payee_account=payee.account_number, account=acct.kind, amount=amt)
        env.receipt = {"line": c["txt_payment_done"].format(amount=money(amt), payee=payee.name), "code": pay.code}
        env.forms.pop(env.route, None)
        env.goto(f"paywise/receipt/{pay.code}")
        return {}
    if node.key == "commit:transfer":
        src = labels.get(f.get("field:from", w.accounts[0].label()))
        dst = labels.get(f.get("field:to", w.accounts[1].label()))
        amt = _amount(f.get("field:amount", ""))
        if src is None or dst is None or src is dst or amt is None:
            return {"same": True}
        if amt > src.balance + 1e-9:
            env.goto(env.route, push=False, flash=c["txt_insufficient"])
            env.event("transfer_failed", reason="insufficient", amount=amt)
            return {}
        src.balance = round(src.balance - amt, 2)
        dst.balance = round(dst.balance + amt, 2)
        tr = Transfer(id=w.new_id("tr"), from_id=src.id, to_id=dst.id, amount=amt, code=code(env.rng))
        w.transfers.append(tr)
        env.event("transfer", src=src.kind, dst=dst.kind, amount=amt)
        env.receipt = {"line": c["txt_transfer_done"].format(amount=money(amt), **{"from": src.label(), "to": dst.label()}),
                       "code": tr.code}
        env.forms.pop(env.route, None)
        env.goto(f"paywise/receipt/{tr.code}")
        return {}
    return {"same": True}


def press(env, key: str) -> bool:
    k = key.strip().lower()
    if k == "escape" and env.v.cookie and "paywise" not in env.cookie_ok:
        env.cookie_ok.add("paywise")
        env.invalidate()
        return True
    if k == "enter" and env.last_field == "field:search" and env.route.startswith("paywise/account/"):
        st = env.lstate()
        st["q"] = env.form().get("field:search", "").strip()
        st["page"] = 0
        env.invalidate()
        return True
    return False
