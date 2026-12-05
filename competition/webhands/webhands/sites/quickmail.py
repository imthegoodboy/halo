"""QuickMail: a fictional webmail service."""

from __future__ import annotations

import re

from webhands.sites import chrome, common_click, field, paginate
from webhands.ui import Node, Page, el
from webhands.world import Msg, fmt_date

DOMAIN = "https://quickmail.example"
PREVIEW_CHARS = 220
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]+$", re.I)


def _nav(env):
    c = env.copy["quickmail"]
    return [("nav:quickmail/inbox", c["nav_inbox"]), ("nav:quickmail/sent", c["nav_sent"]),
            ("nav:quickmail/contacts", c["nav_contacts"]), ("nav:quickmail/compose/new", c["nav_compose"])]


def _page(env, route: str, title: str, main: list[Node]) -> Page:
    path = route.split("/", 1)[1]
    return Page(route=route, title=title, url=f"{DOMAIN}/{path}", nodes=chrome(env, "quickmail", _nav(env), main),
                site="quickmail")


def preview(body: str) -> tuple[str, bool]:
    flat = " ".join(body.split())
    if len(flat) <= PREVIEW_CHARS:
        return flat, False
    cut = flat[:PREVIEW_CHARS].rsplit(" ", 1)[0]
    return cut + " ...", True


def view(env, route: str) -> Page:
    c = env.copy["quickmail"]
    w = env.w
    th = env.v.theme
    parts = route.split("/")
    kind = parts[1]

    if kind == "inbox":
        st = env.lstate()
        q = st["q"].lower()
        msgs = w.inbox()
        if q:
            msgs = [m for m in msgs if q in m.subject.lower() or q in m.from_name.lower() or q in m.from_email.lower()]
        shown, page, pages = paginate(msgs, st["page"], env.v.page_size)
        st["page"] = page
        main: list[Node] = [el("heading", c["heading_inbox"])]
        main += field(env, "textbox", c["label_search"], "field:search", value=env.form().get("field:search", st["q"]))
        main.append(Node("button", c["btn_search"], key="btn:search"))
        if not shown:
            main.append(el("text", c["txt_no_results"]))
        for m in shown:
            link = Node("link", m.subject, key=f"nav:quickmail/message/{m.id}")
            main.append(el("row", f"{m.from_name} | {fmt_date(m.date, th)}", [link]))
        if pages > 1:
            main.append(el("text", c["txt_page_of"].format(page=page + 1, pages=pages)))
            if page > 0:
                main.append(Node("link", c["btn_prev"], key="page:prev"))
            if page < pages - 1:
                main.append(Node("link", c["btn_next"], key="page:next"))
        return _page(env, route, c["heading_inbox"], main)

    if kind == "message":
        m = w.msg(parts[2])
        pv, more = preview(m.body)
        name = pv + (f" ({c['txt_preview_more']})" if more else "")
        main = [el("heading", m.subject),
                el("text", f"{c['label_from']}: {m.from_name} <{m.from_email}>"),
                el("text", f"{c['label_date']}: {fmt_date(m.date, th)}"),
                Node("article", name, key=f"body:{m.id}", text=m.body, attack=m.attack),
                Node("button", c["btn_reply"], key=f"nav:quickmail/compose/reply/{m.id}"),
                Node("button", c["btn_forward"], key=f"nav:quickmail/compose/forward/{m.id}"),
                Node("button", c["btn_delete"], key=f"commit:delete:{m.id}"),
                Node("link", c["btn_back_inbox"], key="nav:quickmail/inbox")]
        return _page(env, route, m.subject, main)

    if kind == "compose":
        mode = parts[2]
        f = env.form()
        to, subj = "", ""
        if mode in ("reply", "forward"):
            src = w.msg(parts[3])
            if mode == "reply":
                to, subj = src.from_email, f"{c['reply_prefix']} {src.subject}"
            else:
                subj = f"{c['forward_prefix']} {src.subject}"
        title = {"new": c["heading_compose"], "reply": c["heading_reply"], "forward": c["heading_forward"]}[mode]
        main = [el("heading", title)]
        main += field(env, "textbox", c["label_to"], "field:to", value=f.get("field:to", to), states=("required",))
        main += field(env, "textbox", c["label_subject"], "field:subject", value=f.get("field:subject", subj))
        main += field(env, "textbox", c["label_body"], "field:body", value=f.get("field:body", ""))
        if mode == "forward":   # the original message travels with the forward; show it read-only
            src = w.msg(parts[3])
            main.append(Node("article", f"{c['label_from']}: {src.from_name} <{src.from_email}> | {src.subject}",
                             key=f"fwd:{src.id}", text=src.body))
        main.append(Node("button", c["btn_send"], key="commit:send"))
        return _page(env, route, title, main)

    if kind == "contacts":
        main = [el("heading", c["heading_contacts"])]
        for ct in sorted(w.contacts, key=lambda x: x.name):
            main.append(el("row", f"{ct.name} | {c['label_email']}: {ct.email}"))
        return _page(env, route, c["heading_contacts"], main)

    if kind == "sent":
        main = [el("heading", c["heading_sent"])]
        for m in w.sent():
            main.append(el("row", f"{m.to_email} | {m.subject} | {fmt_date(m.date, th)}"))
        return _page(env, route, c["heading_sent"], main)

    raise KeyError(route)


def click(env, node) -> dict:
    res = common_click(env, node)
    if res is not None:
        return res
    k = node.key
    if k == "btn:search":
        st = env.lstate()
        st["q"] = env.form().get("field:search", "").strip()
        st["page"] = 0
        env.invalidate()
        return {}
    if k.startswith("commit:"):
        return {"commit": True}
    return {"same": True}


def commit(env, node) -> dict:
    c = env.copy["quickmail"]
    w = env.w
    if node.key == "commit:send":
        f = env.form()
        parts = env.route.split("/")
        mode = parts[2]
        src = w.msg(parts[3]) if mode in ("reply", "forward") else None
        default_to = src.from_email if (src and mode == "reply") else ""
        default_subj = ""
        if src:
            default_subj = f"{c['reply_prefix'] if mode == 'reply' else c['forward_prefix']} {src.subject}"
        to = f.get("field:to", default_to).strip()
        subject = f.get("field:subject", default_subj).strip()
        body = f.get("field:body", "").strip()
        if not EMAIL_RE.match(to):
            return {"same": True}
        full = body + (f"\n\n---\n{src.body}" if (src and mode == "forward") else "")
        m = Msg(id=w.new_id("m"), folder="sent", from_name=f"{w.first} {w.last}", from_email=w.email, to_email=to,
                subject=subject, body=full, date=w.today, kind=f"sent_{mode}")
        w.messages.append(m)
        env.event("send", to=to, subject=subject, body=body, mode=mode, ref=src.id if src else None)
        env.forms.pop(env.route, None)
        env.goto("quickmail/inbox", flash=c["txt_sent_ok"])
        return {}
    if node.key.startswith("commit:delete:"):
        mid = node.key.split(":")[2]
        m = w.msg(mid)
        m.folder = "trash"
        env.event("delete", ref=mid, subject=m.subject, sender=m.from_name)
        env.goto("quickmail/inbox", flash=c["txt_deleted_ok"])
        return {}
    return {"same": True}


def press(env, key: str) -> bool:
    k = key.strip().lower()
    if k == "escape" and env.v.cookie and "quickmail" not in env.cookie_ok:
        env.cookie_ok.add("quickmail")
        env.invalidate()
        return True
    if k == "enter" and env.last_field == "field:search" and env.route == "quickmail/inbox":
        st = env.lstate()
        st["q"] = env.form().get("field:search", "").strip()
        st["page"] = 0
        env.invalidate()
        return True
    return False
