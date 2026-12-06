"""The organization as the interviews describe it: reporting lines, work handed between roles, approvals.

Built in code from the latest profiles (a consolidated role when there is one, otherwise each interview),
without calling Claude. Roles are matched by title after normalizing the spelling ("מנהל/ת הרכש" and
"מנהל רכש" are the same role). Titles that still do not match a role can be linked by the manager (aliases).
"""

import re
from dataclasses import dataclass, field

from .report import ReportView, build_view
from .schema import RoleProfile

_GENDER = re.compile(r"/(?:ית|ת|ה|ים|ות)\b")
_PUNCT = re.compile(r"[^\w\s]")
_APPROVER = re.compile(r"\s+[–—-]\s+|:\s+")


def norm(title: str) -> str:
    """A key for a role title: gender slashes, punctuation and the definite article do not matter."""
    t = _GENDER.sub("", title or "")
    t = _PUNCT.sub(" ", t)
    words = [w[1:] if w.startswith("ה") and len(w) > 3 else w for w in t.split()]
    return " ".join(words)


@dataclass
class Source:
    """One description of a role: a consolidated role, or a single interview's profile."""

    title: str
    profile: RoleProfile
    interview_ids: list[int]
    role_id: int | None = None
    validated: bool = False


@dataclass
class Node:
    key: str
    title: str
    interviewed: bool
    sources: list[Source] = field(default_factory=list)
    parent: str | None = None
    dotted: list[str] = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)
    expected_reports: list[tuple[str, int | None]] = field(default_factory=list)  # declared but not interviewed

    @property
    def profile(self) -> RoleProfile | None:
        return self.sources[0].profile if self.sources else None

    @property
    def interview_ids(self) -> list[int]:
        return sorted({i for s in self.sources for i in s.interview_ids})

    @property
    def role_id(self) -> int | None:
        return next((s.role_id for s in self.sources if s.role_id), None)

    @property
    def view(self) -> ReportView | None:
        return build_view(self.profile) if self.profile else None

    @property
    def hours(self) -> float:
        return self.view.total_hours if self.profile else 0.0

    @property
    def hours_saved(self) -> float:
        return self.view.hours_saved if self.profile else 0.0


@dataclass
class Flow:
    source: str  # node keys
    target: str
    tasks: list[str]


@dataclass
class Approver:
    key: str
    items: list[tuple[str, str]]  # (requesting role key, what is approved)

    @property
    def roles(self) -> int:
        return len({r for r, _ in self.items})


@dataclass
class OrgView:
    nodes: dict[str, Node]
    roots: list[Node]
    flows: list[Flow]
    approvers: list[Approver]
    unknown_approvals: list[tuple[str, str]]  # (role key, item) with no approver named
    issues: list[str]
    unmatched: list[str]  # keys of roles named in the profiles but not interviewed
    suggestions: dict[str, str] = field(default_factory=dict)  # unmatched key -> interviewed key it probably is

    def title(self, key: str) -> str:
        return self.nodes[key].title if key in self.nodes else key

    @property
    def interviewed(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.interviewed]

    @property
    def location_rows(self) -> list[tuple["Node", ReportView]]:
        """Interviewed roles with a location assessment, the most movable hours first."""
        rows = [(n, v) for n in self.interviewed if (v := n.view) and v.location_known]
        return sorted(rows, key=lambda r: (-r[1].location_hours["remote_ok"], r[0].title))

    @property
    def interview_count(self) -> int:
        return len({i for n in self.interviewed for i in n.interview_ids})


def split_approval(item: str) -> tuple[str, str]:
    """'שינוי מחיר בהזמנה – מנהל/ת רכש' -> ('שינוי מחיר בהזמנה', 'מנהל/ת רכש'); no approver -> (item, '')."""
    parts = _APPROVER.split(item.strip())
    if len(parts) < 2:
        return item.strip(), ""
    return " – ".join(parts[:-1]).strip(), parts[-1].strip(" .")


def build(sources: list[Source], aliases: dict[str, str] | None = None) -> OrgView:
    aliases = aliases or {}

    def key(title: str) -> str:
        k = norm(title)
        return aliases.get(k, k)

    nodes: dict[str, Node] = {}

    def node(title: str, interviewed: bool) -> Node:
        k = key(title)
        if k not in nodes:
            nodes[k] = Node(key=k, title=title.strip(), interviewed=interviewed)
        elif interviewed and not nodes[k].interviewed:
            nodes[k].interviewed, nodes[k].title = True, title.strip()
        return nodes[k]

    issues: list[str] = []
    # consolidated roles first, then validated profiles: the first source of a node is its main description
    for s in sorted(sources, key=lambda s: (s.role_id is None, not s.validated)):
        node(s.title, True).sources.append(s)

    for n in list(nodes.values()):
        if not n.interviewed:
            continue
        managers = {key(s.profile.org.reports_to): s.profile.org.reports_to for s in n.sources if s.profile.org.reports_to}
        if len(managers) > 1:
            issues.append(f"{n.title}: הראיונות מציינים מנהלים שונים ({', '.join(managers.values())}).")
        org = n.profile.org
        if org.reports_to:
            n.parent = node(org.reports_to, False).key
        n.dotted = [node(d, False).key for d in org.dotted_line_to]

    # declared direct reports: link interviewed roles, keep the rest as expected reports
    for n in list(nodes.values()):
        if not n.interviewed:
            continue
        for g in n.profile.org.direct_reports:
            k = key(g.role)
            child = nodes.get(k)
            if child and child.interviewed:
                if child.parent is None:
                    child.parent = n.key
                elif child.parent != n.key:
                    issues.append(
                        f"{n.title} מונה את {child.title} בין הכפופים, אבל לפי {child.title} הדיווח הוא ל{nodes[child.parent].title}."
                    )
            else:
                n.expected_reports.append((g.role, g.count))

    for n in nodes.values():
        if n.parent and n.parent in nodes:
            parent = nodes[n.parent]
            declared = {key(g.role) for g in parent.profile.org.direct_reports} if parent.interviewed else set()
            if parent.interviewed and parent.profile.org.direct_reports and n.key not in declared:
                issues.append(f"{n.title} מדווח/ת ל{parent.title}, אבל {parent.title} לא מונה את התפקיד בין הכפופים.")

    # the tree: break any cycle, so every node is reached once
    def ancestors(n: Node) -> list[str]:
        seen, k = [], n.parent
        while k and k in nodes and k not in seen:
            seen.append(k)
            k = nodes[k].parent
        return seen

    for n in nodes.values():
        if n.parent == n.key or n.key in ancestors(n):
            issues.append(f"מבנה הדיווח של {n.title} חוזר אל עצמו.")
            n.parent = None
    # the chart holds the interviewed roles and the managers above them; customers, departments that only
    # receive work, and approvers outside the chain are listed below it, not drawn
    charted = {k for n in nodes.values() if n.interviewed for k in [n.key, *ancestors(n)]}
    for n in nodes.values():
        if n.key in charted and n.parent in charted:
            nodes[n.parent].children.append(n)
    for n in nodes.values():
        n.children.sort(key=lambda c: (not c.interviewed, c.title))
    roots = sorted(
        (nodes[k] for k in charted if nodes[k].parent not in charted), key=lambda n: (-_size(n), n.title)
    )

    # work handed between roles: task outputs and who receives them
    handed: dict[tuple[str, str], list[str]] = {}
    for n in [n for n in nodes.values() if n.interviewed]:
        for t in n.profile.tasks:
            for r in t.recipients:
                target = node(r, False).key
                if target != n.key:
                    handed.setdefault((n.key, target), []).append(t.name)
    flows = [Flow(a, b, sorted(set(tasks))) for (a, b), tasks in handed.items()]
    # handoffs between interviewed roles first: both sides of those can be checked
    flows.sort(key=lambda f: (not nodes[f.target].interviewed, nodes[f.source].title, nodes[f.target].title))

    # approvals, grouped by who approves
    by_approver: dict[str, list[tuple[str, str]]] = {}
    unknown: list[tuple[str, str]] = []
    for n in [n for n in nodes.values() if n.interviewed]:
        for item in n.profile.org.needs_approval:
            what, who = split_approval(item)
            if who:
                by_approver.setdefault(node(who, False).key, []).append((n.key, what))
            else:
                unknown.append((n.key, what))
    approvers = sorted(
        (Approver(k, items) for k, items in by_approver.items()), key=lambda a: (-len(a.items), nodes[a.key].title)
    )

    unmatched = sorted((k for k, n in nodes.items() if not n.interviewed), key=lambda k: nodes[k].title)
    return OrgView(nodes, roots, flows, approvers, unknown, issues, unmatched, _suggest(unmatched, nodes))


def _suggest(unmatched: list[str], nodes: dict[str, Node]) -> dict[str, str]:
    """'מנהל רכש' is probably the interviewed 'מנהל רכש ולוגיסטיקה': all its words are in exactly one role."""
    known = [n for n in nodes.values() if n.interviewed]
    out = {}
    for k in unmatched:
        words = set(k.split())
        if len(words) < 2:
            continue  # one word ("מחסן") matches too much
        found = [n.key for n in known if words <= set(n.key.split()) or set(n.key.split()) <= words]
        if len(found) == 1:
            out[k] = found[0]
    return out


def _size(n: Node) -> int:
    return 1 + sum(_size(c) for c in n.children)
