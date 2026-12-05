"""Site registry + shared page chrome (bookmarks bar, cookie notice, nav, promo, footer, a11y transforms)."""

from __future__ import annotations

import random

from webhands.ui import Node, el

HOMES = {"paywise": "paywise/home", "quickmail": "quickmail/inbox"}


def stable_rand(env, key: str) -> float:
    return random.Random(f"{env.task.task_id}|a11y|{key}").random()


def ordered(env, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Nav order varies by theme (structural variety, not just wording)."""
    items = list(items)
    if env.v.theme == "B":
        items = items[1:] + items[:1]
    elif env.v.theme == "C":
        random.Random(f"nav|{env.v.nav_seed}").shuffle(items)
    return items


def field(env, role: str, label: str, key: str, value=None, options=None, states=()) -> list[Node]:
    """A labelled form control. In the inaccessible variant ~60% of controls lose their accessible
    name; the visible label stays as a separate text node right before it (still solvable)."""
    if env.v.inaccessible and stable_rand(env, key) < 0.6:
        return [el("text", label), Node(role, "", value=value, options=options, key=key, states=states)]
    return [Node(role, label, value=value, options=options, key=key, states=states)]


def row_button(env, label: str, key: str) -> Node:
    """A button inside a list row. In the inaccessible variant ~50% become empty buttons."""
    if env.v.inaccessible and stable_rand(env, key) < 0.5:
        return Node("button", "", key=key)
    return Node("button", label, key=key)


def chrome(env, site: str, nav: list[tuple[str, str]], main: list[Node]) -> list[Node]:
    c = env.copy[site]
    b = env.copy["browser"]
    nodes: list[Node] = [el("navigation", b["bookmarks_label"], [
        el("link", env.copy["paywise"]["site_name"], key="bm:paywise"),
        el("link", env.copy["quickmail"]["site_name"], key="bm:quickmail"),
    ])]
    if env.v.cookie and site not in env.cookie_ok:
        nodes.append(el("dialog", c["txt_cookie_notice"], [el("button", c["btn_accept_cookies"], key="cookie:accept")],
                        key="cookie"))
    nodes.append(el("banner", "", [el("text", c["site_name"])]))
    nodes.append(el("navigation", "", [el("link", label, key=key) for key, label in ordered(env, nav)]))
    if env.v.promo:
        nodes.append(el("region", "", [el("text", c["txt_promo"])]))
    if env.flash:
        nodes.append(el("text", env.flash))
    nodes.append(el("main", "", main))
    footer_keys = sorted(k for k in c if k.startswith("footer_"))
    nodes.append(el("contentinfo", "", [el("link", c[k], key=f"footer:{k}") for k in footer_keys]))
    return nodes


def common_click(env, node) -> dict | None:
    """Handle keys shared by all sites. Returns a result dict, or None if not handled."""
    k = node.key
    if k.startswith("bm:"):
        env.goto(HOMES[k[3:]])
        return {}
    if k.startswith("nav:"):
        env.goto(k[4:])
        return {}
    if k == "cookie:accept":
        env.cookie_ok.add(env.site)
        env.invalidate()
        return {}
    if k.startswith("footer:"):
        return {"same": True}
    if k in ("page:next", "page:prev"):
        st = env.lstate()
        st["page"] = max(0, st["page"] + (1 if k == "page:next" else -1))
        env.invalidate()
        return {}
    return None


def paginate(items: list, page: int, size: int) -> tuple[list, int, int]:
    pages = max(1, -(-len(items) // size))
    page = min(page, pages - 1)
    return items[page * size:(page + 1) * size], page, pages


from webhands.sites import paywise, quickmail  # noqa: E402

SITES = {"paywise": paywise, "quickmail": quickmail}
