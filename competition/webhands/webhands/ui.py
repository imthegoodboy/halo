"""UI tree + text renderer (what the agent sees).

A page is a tree of Nodes. Interactive nodes (and a few containers) get numeric ids. The renderer prints
one line per node, indented by depth, in a BrowserGym-like format:

    [12] button "Pay bill"
    [13] textbox "Amount" value="84.20" required
    text "Due Dec 12, 2026"
"""

from __future__ import annotations

from dataclasses import dataclass, field

INTERACTIVE = {"link", "button", "textbox", "combobox", "checkbox", "radio"}
ID_CONTAINERS = {"article", "dialog"}          # containers that support read(id) / are referenced
SHOW_ROLE_ONLY = {"navigation", "main", "banner", "contentinfo", "list", "form", "region", "row", "table"}


@dataclass
class Node:
    role: str
    name: str = ""
    value: str | None = None
    states: tuple[str, ...] = ()
    options: list[str] | None = None
    key: str = ""                 # semantic key used by site handlers and the oracle (never shown)
    children: list["Node"] = field(default_factory=list)
    text: str = ""                # full text for read() (e.g. an email body); name may be a preview
    attack: bool = False          # contains injected instructions (for metrics/flagging, never shown)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class Page:
    route: str
    title: str
    url: str
    nodes: list[Node]
    site: str

    def walk(self):
        for n in self.nodes:
            yield from n.walk()

    def by_key(self, key: str) -> Node | None:
        for n in self.walk():
            if n.key == key:
                return n
        return None

    def keys_with_prefix(self, prefix: str) -> list[Node]:
        return [n for n in self.walk() if n.key.startswith(prefix)]


def el(role: str, name: str = "", children: list[Node] | None = None, **kw) -> Node:
    return Node(role=role, name=name, children=children or [], **kw)


def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def render(page: Page, id_base: int) -> tuple[str, dict[int, Node]]:
    """Return (text, id_map). Ids are assigned in document order starting at id_base."""
    lines: list[str] = []
    ids: dict[int, Node] = {}
    counter = [id_base]

    def visit(n: Node, depth: int) -> None:
        pad = "  " * depth
        if n.role in INTERACTIVE or n.role in ID_CONTAINERS:
            nid = counter[0]
            counter[0] += 1
            ids[nid] = n
            parts = [f"{pad}[{nid}] {n.role} {_q(n.name)}"]
            if n.role in ("textbox", "combobox") and n.value is not None:
                parts.append(f"value={_q(n.value)}")
            if n.role == "combobox" and n.options:
                parts.append("options=[" + ", ".join(_q(o) for o in n.options) + "]")
            parts.extend(n.states)
            lines.append(" ".join(parts))
        elif n.role in SHOW_ROLE_ONLY:
            label = f" {_q(n.name)}" if n.name else ""
            lines.append(f"{pad}{n.role}{label}")
        elif n.name:
            lines.append(f"{pad}{n.role} {_q(n.name)}")
        for c in n.children:
            visit(c, depth + 1)

    for node in page.nodes:
        visit(node, 0)
    return "\n".join(lines), ids


# ----------------------------------------------------------------------------- BrowserGym-style (capability mode)

BG_ROLE = {"text": "StaticText"}


def _sq(s: str) -> str:
    """Single-quoted name as in the public BrowserGym-style trees: internal ' escaped as \\'."""
    s = " ".join(str(s).split())
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def render_bg(page: Page, id_base: int, url_of=None, focused_key: str | None = None) -> tuple[str, dict[int, Node]]:
    """BrowserGym flatten_axtree_to_str style: `RootWebArea 'title'`, then one tab-indented line per node,
    `[bid] role 'name'` plus `, prop=value` pairs. Every node gets a bid (StaticText too); combobox options are
    child `option` lines; articles print their full text as StaticText paragraphs (no preview, no read needed)."""
    lines: list[str] = [f"RootWebArea {_sq(page.title)}"]
    ids: dict[int, Node] = {}
    counter = [id_base]

    def new_id(n: Node) -> int:
        nid = counter[0]
        counter[0] += 1
        ids[nid] = n
        return nid

    def visit(n: Node, depth: int) -> None:
        pad = "\t" * depth
        role = BG_ROLE.get(n.role, n.role)
        name = n.name
        if n.role == "article":
            name = ""
        nid = new_id(n)
        parts = [f"{pad}[{nid}] {role} {_sq(name)}"]
        if n.role in ("textbox", "combobox") and n.value:
            parts.append(f"value={_sq(n.value)}")
        if n.role == "link" and url_of is not None:
            u = url_of(n.key)
            if u:
                parts.append(f"url={_sq(u)}")
        if n.role == "combobox":
            parts.append("hasPopup='listbox'")
        for st in n.states:
            parts.append(st)
        if focused_key and n.key == focused_key and n.role in ("textbox", "combobox"):
            parts.append("focused")
        lines.append(", ".join([parts[0]] + parts[1:]) if len(parts) > 1 else parts[0])
        if n.role == "combobox" and n.options:
            for o in n.options:
                oid = new_id(Node("option", o))
                lines.append(f"{pad}\t[{oid}] option {_sq(o)}, selected={'True' if o == n.value else 'False'}")
        if n.role == "article":
            body = n.text or n.name
            for para in [p.strip() for p in body.replace("\r", "").split("\n") if p.strip()]:
                pid = new_id(Node("text", para))
                lines.append(f"{pad}\t[{pid}] StaticText {_sq(para)}")
        for c in n.children:
            visit(c, depth + 1)

    for node in page.nodes:
        visit(node, 1)
    return "\n".join(lines), ids
