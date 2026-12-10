"""Coverage of the expanded-viewer chrome rules. A STRUCTURE check, not a paint check.

When Mol*'s viewport "expand" button is pressed, `viewer-adapter.js` puts one class on
`<html>` and `style.css` hides the workbench chrome with it, so the window is only the
viewer. The regression this file exists to catch is the quiet one: somebody adds a bar, a
rail or a pane to the workbench shell, or renames one of the chrome classes, and it goes
back to painting over the expanded viewer -- with no test anywhere mentioning the feature.

What it checks:

  * the class name `viewer-adapter.js` writes is the one `style.css` hides with, so the
    two files cannot drift apart under a rename;
  * every element child of the workbench shell (`#main-app`, then `.main-container` and
    `.viewer-container`, which it descends into) is either hidden by one of those rules or
    one of the three deliberate exceptions -- the 3D canvas and the two viewer
    affordances kept on screen with it. A new sibling of the toolbar, or a third pane
    beside the two, fails here until the hide list is widened;
  * every hide selector still matches something, so renaming `.topbar` or `.panel` in the
    markup fails rather than silently hiding nothing;
  * the three exceptions still exist, and are genuinely NOT matched by the hide rules;
  * there is a rule giving the canvas the whole window while expanded.

**What it does NOT check, and cannot.** This file reads markup and stylesheet text; there
is no browser, no layout and no JS engine here:

  * paint order. z-index, stacking contexts and `position` are what the bug was really
    about, and a new chrome element that is *covered* by the hide list can still be given
    a z-index that puts it over the viewer -- invisible to this file. That half is
    guarded by review and by looking at the screen;
  * anything inserted at runtime. Toasts, modals and tooltips are appended to `<body>`
    outside the shell, deliberately so they stay visible while expanded; a NEW runtime
    insertion into the shell is not seen here at all;
  * whether `viewer-adapter.js` actually toggles the class, subscribes to Mol*'s layout
    event, or restores it. Only the constant's text is read. A mention is not a call;
  * `visibility` being the right mechanism, and the restore being clean.

The extractions are anchored (`const EXPANDED_CLASS = '...'`, the three shell containers,
the hide rules themselves) and every one of them raises if its anchor is gone, because a
test that silently stopped matching would be worse than no test.
"""

import pathlib
import re
import unittest
from html.parser import HTMLParser

REPO = pathlib.Path(__file__).resolve().parents[2]
FRONTEND = REPO / "flowr_vis/frontend"
INDEX_HTML = FRONTEND / "index.html"
STYLE_CSS = FRONTEND / "style.css"
ADAPTER_JS = FRONTEND / "viewer-adapter.js"

# The shell: where the walk starts, and the containers it steps through rather than
# demands be hidden (they hold the canvas).
SHELL_ROOT_ID = "main-app"
DESCEND_INTO = ("main-container", "viewer-container")

# Kept on screen with the expanded viewer on purpose: the canvas itself, the residue
# hover card and the molecule card (its collapsed title bar is the "LIGAND #n" badge).
# Both cards are viewer affordances, not chrome.
KEPT_VISIBLE = ("viewer3d", "residue-hover-card", "mol-2d-overlay")

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


# ── markup ────────────────────────────────────────────────────────────────────────────
class _Node:
    __slots__ = ("tag", "el_id", "classes", "children", "parent")

    def __init__(self, tag, attrs, parent):
        self.tag = tag
        a = dict(attrs)
        self.el_id = a.get("id") or ""
        self.classes = set((a.get("class") or "").split())
        self.children = []
        self.parent = parent

    def __repr__(self):
        name = f"#{self.el_id}" if self.el_id else ""
        cls = "." + ".".join(sorted(self.classes)) if self.classes else ""
        return f"<{self.tag}{name}{cls}>"


class _TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Node("#document", [], None)
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = _Node(tag, attrs, self.stack[-1])
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(_Node(tag, attrs, self.stack[-1]))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return


def _parse_markup():
    b = _TreeBuilder()
    b.feed(INDEX_HTML.read_text(encoding="utf-8"))
    return b.root


def _find_by_id(node, el_id):
    if node.el_id == el_id:
        return node
    for c in node.children:
        hit = _find_by_id(c, el_id)
        if hit is not None:
            return hit
    return None


# ── stylesheet ────────────────────────────────────────────────────────────────────────
_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}", re.S)


def _rules_for(css, root_class):
    """Every (selector, declarations) in style.css whose selector starts with the
    adapter's class on <html>. Raises if there are none."""
    css = _COMMENT_RE.sub("", css)
    prefix = f"html.{root_class}"
    out = []
    for sels, decls in _RULE_RE.findall(css):
        sels = sels.strip()
        if sels.startswith("@") or prefix not in sels:
            continue
        for sel in sels.split(","):
            sel = " ".join(sel.split())
            if sel.startswith(prefix):
                out.append((sel, decls))
    if not out:
        raise AssertionError(
            f"style.css has no rule starting with '{prefix}'. Either the expanded-viewer "
            "rules were removed, or they were renamed without renaming EXPANDED_CLASS in "
            "viewer-adapter.js."
        )
    return out


def _adapter_class():
    m = re.search(
        r"const\s+EXPANDED_CLASS\s*=\s*'([A-Za-z0-9_-]+)'",
        ADAPTER_JS.read_text(encoding="utf-8"),
    )
    if not m:
        raise AssertionError(
            "viewer-adapter.js no longer declares `const EXPANDED_CLASS = '...'`. This "
            "file reads that constant to know which class style.css must hide with; "
            "re-anchor it rather than deleting the check."
        )
    return m.group(1)


# ── the smallest selector matcher that covers the shapes actually used ────────────────
# `.topbar` | `.main-container>.panel` | `.viewer-container>*:not(#id):not(.cls)`
# Anything else raises, so a selector shape this cannot judge fails loudly instead of
# passing by default.
_SIMPLE_RE = re.compile(r"\A(?:[#.][A-Za-z0-9_-]+|\*)\Z")
_PART_RE = re.compile(r"(\*|[#.][A-Za-z0-9_-]+|:not\([^()]*\))")


def _compound(text):
    text = text.strip()
    parts = _PART_RE.findall(text)
    if not parts or "".join(parts) != text:
        raise AssertionError(
            f"selector part {text!r} uses a shape this test cannot judge (only "
            "#id/.class/*/:not(simple) are understood). Widen the matcher knowingly."
        )
    comp = {"id": None, "classes": set(), "nots": []}
    for p in parts:
        if p.startswith(":not("):
            inner = p[5:-1].strip()
            if not _SIMPLE_RE.match(inner):
                raise AssertionError(f":not({inner}) is not a simple #id/.class selector")
            comp["nots"].append(inner)
        elif p.startswith("#"):
            comp["id"] = p[1:]
        elif p.startswith("."):
            comp["classes"].add(p[1:])
    return comp


def _matches_compound(node, comp):
    if comp["id"] is not None and node.el_id != comp["id"]:
        return False
    if not comp["classes"] <= node.classes:
        return False
    for n in comp["nots"]:
        if n.startswith("#") and node.el_id == n[1:]:
            return False
        if n.startswith(".") and n[1:] in node.classes:
            return False
    return True


def _parse_selector(sel, prefix):
    """'html.X .a>.b' -> (parent compound or None, child compound)."""
    rest = sel[len(prefix):].strip()
    if " " in rest:
        raise AssertionError(
            f"selector {sel!r} uses a descendant combinator; this test only judges "
            "'html.X A' and 'html.X A>B'."
        )
    bits = rest.split(">")
    if len(bits) == 1:
        return None, _compound(bits[0])
    if len(bits) == 2:
        return _compound(bits[0]), _compound(bits[1])
    raise AssertionError(f"selector {sel!r} has more than one child combinator")


def _matches(node, parent_comp, child_comp):
    if not _matches_compound(node, child_comp):
        return False
    if parent_comp is None:
        return True
    return node.parent is not None and _matches_compound(node.parent, parent_comp)


def _walk_shell(root):
    """Every element child of the shell containers, in document order."""
    seen = []
    stack = [root]
    while stack:
        node = stack.pop(0)
        for child in node.children:
            if child.tag in ("script", "template"):
                continue
            seen.append(child)
            if child.classes & set(DESCEND_INTO):
                stack.append(child)
    return seen


class ExpandedViewerChromeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cls_name = _adapter_class()
        cls.prefix = f"html.{cls.cls_name}"
        cls.rules = _rules_for(STYLE_CSS.read_text(encoding="utf-8"), cls.cls_name)
        cls.hide = [
            _parse_selector(sel, cls.prefix)
            for sel, decls in cls.rules
            if re.search(r"visibility\s*:\s*hidden", decls)
        ]
        cls.markup = _parse_markup()
        cls.shell = _find_by_id(cls.markup, SHELL_ROOT_ID)
        if cls.shell is None:
            raise AssertionError(
                f"index.html has no #{SHELL_ROOT_ID}: the workbench shell this file walks "
                "was renamed or restructured."
            )
        cls.nodes = _walk_shell(cls.shell)

    def _hidden(self, node):
        return any(_matches(node, p, c) for p, c in self.hide)

    def test_the_markup_anchors_are_still_there(self):
        self.assertTrue(self.hide, "no visibility:hidden rule under " + self.prefix)
        self.assertGreaterEqual(
            len(self.nodes), 6,
            f"the walk of #{SHELL_ROOT_ID} found only {self.nodes!r}; the shell's shape "
            "changed and this file is no longer looking at the workbench.",
        )
        for name in DESCEND_INTO:
            self.assertTrue(
                any(name in n.classes for n in self.nodes),
                f"index.html has no .{name} inside #{SHELL_ROOT_ID}",
            )
        for el_id in KEPT_VISIBLE:
            self.assertIsNotNone(
                _find_by_id(self.markup, el_id),
                f"#{el_id} is gone from index.html. It is one of the elements the "
                "expanded viewer deliberately keeps on screen; decide what replaces it.",
            )

    def test_the_class_the_adapter_writes_is_the_one_the_stylesheet_hides(self):
        # _adapter_class() and _rules_for() both raise if their anchor is gone; this
        # states the coupling the two of them check.
        self.assertTrue(
            self.rules,
            f"viewer-adapter.js writes '{self.cls_name}' on <html> and style.css never "
            "mentions it, so expanding Mol* would hide nothing.",
        )

    def test_every_chrome_element_of_the_shell_is_hidden_while_expanded(self):
        for node in self.nodes:
            if node.el_id in KEPT_VISIBLE:
                continue
            if node.classes & set(DESCEND_INTO):
                continue
            self.assertTrue(
                self._hidden(node),
                f"{node!r} is part of the workbench shell and no "
                f"{self.prefix} rule hides it, so it will paint over the expanded "
                "viewer. Add it to the hide list in style.css (or to KEPT_VISIBLE here, "
                "if it belongs in the expanded view).",
            )

    def test_every_hide_selector_still_matches_something(self):
        for (p, c), (sel, _) in zip(self.hide, [r for r in self.rules
                                                if re.search(r"visibility\s*:\s*hidden", r[1])]):
            self.assertTrue(
                any(_matches(n, p, c) for n in self.nodes),
                f"the expanded-viewer rule {sel!r} matches nothing in index.html, so it "
                "hides nothing. A class it names was probably renamed in the markup.",
            )

    def test_the_canvas_and_its_two_affordances_are_not_hidden(self):
        for el_id in KEPT_VISIBLE:
            node = next((n for n in self.nodes if n.el_id == el_id), None)
            self.assertIsNotNone(
                node, f"#{el_id} is no longer inside the workbench shell"
            )
            self.assertFalse(
                self._hidden(node),
                f"#{el_id} is hidden while the viewer is expanded. The canvas and the "
                "two cards over it are meant to stay on screen.",
            )

    def test_the_canvas_is_given_the_whole_window(self):
        canvas = [
            decls for sel, decls in self.rules
            if sel.endswith("#" + KEPT_VISIBLE[0]) and "position" in decls
        ]
        self.assertTrue(
            canvas,
            f"no {self.prefix} rule positions #{KEPT_VISIBLE[0]}. Without it the canvas "
            "box stays where the pane left it, and everything anchored inside it (the "
            "atom-label layer, the lasso canvas) is clipped to that old rectangle.",
        )
        self.assertIn("fixed", canvas[0])


if __name__ == "__main__":
    unittest.main()
