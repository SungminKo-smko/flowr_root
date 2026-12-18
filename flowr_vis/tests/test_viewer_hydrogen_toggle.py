"""The viewer boundary and the Hide H button's wiring. A NAME check, not a behaviour one.

Two things here, both of them cross-file couplings that nothing else in the suite looks
at, and both of them fail silently in the browser rather than loudly:

  * **every `state.viewer.<verb>` app.js calls is exposed by viewer-adapter.js.** The
    adapter is the only thing in the app allowed to talk to Mol*, and several of these
    calls are written `state.viewer?.verb?.(...)` so that an older adapter does not throw
    -- which means a renamed or deleted verb does not throw either. It just stops doing
    anything, and the button that calls it goes quietly dead. That is what this catches;

  * **the Hide H button is wired and does not read like the two "Remove Hs" buttons.**
    The app has three hydrogen controls and only one of them is a display filter: the
    other two rewrite the molecule (the reference one over the server, at
    /ligand-remove-hs). A toolbar button that came to read "Remove Hs" would be the
    defect this feature was written to avoid, so the labels are required to stay
    distinct, and the handler is required to exist.

**What it does NOT check, and cannot.** There is no browser and no JS engine here:

  * that Mol* honours `ignoreHydrogens` at all, that hiding survives a model reload, or
    that a hidden hydrogen stops being pickable. All three were verified by driving a
    real Chromium against the real adapter; none of it is reachable from this file;
  * that the handler does the right thing, or is called. A name is not a call;
  * anything about the panel buttons' own behaviour, the server endpoints behind them,
    or what a session saves.

The extractions are anchored (`const own = {` in the adapter, `id="btn-hide-h"` in the
markup) and raise if the anchor is gone, because a check that silently stopped matching
would be worse than none.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
FRONTEND = REPO / "flowr_vis/frontend"
APP_JS = FRONTEND / "app.js"
ADAPTER_JS = FRONTEND / "viewer-adapter.js"
INDEX_HTML = FRONTEND / "index.html"

TOGGLE_ID = "btn-hide-h"
# The hydrogen controls that are NOT display filters: they change the molecule.
EDIT_BUTTON_IDS = ("btn-remove-hs", "btn-add-hs", "btn-gen-remove-hs", "btn-gen-add-hs")


def _public_surface():
    """The keys of the adapter's `own = {...}` object: its whole public API."""
    src = ADAPTER_JS.read_text(encoding="utf-8")
    start = src.find("const own = {")
    if start < 0:
        raise AssertionError(
            "viewer-adapter.js no longer has `const own = {`, the object this file reads "
            "the public verb set from. Re-anchor it rather than deleting the check."
        )
    depth, i = 0, start
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    body = src[start:i + 1]
    # Comments first: a verb introduced by a comment line is not preceded by the comma
    # the key pattern keys off.
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = re.sub(r"(?m)//.*$", "", body)
    # Keys of the nested literals inside (SurfaceType's, and the {on, off} pair
    # setHoverable builds) come along too. Harmless: the check only asks that
    # everything app.js calls is present, never that nothing else is.
    keys = set(re.findall(r"(?:^\s*|,\s*)([A-Za-z_$][\w$]*)\s*:", body, re.M))
    keys |= set(re.findall(r"get\s+([A-Za-z_$][\w$]*)\s*\(", body))
    if len(keys) < 15:
        raise AssertionError(f"only {len(keys)} verbs parsed out of `own`: {sorted(keys)}")
    return keys


def _verbs_called():
    """Every `state.viewer.x` / `state.viewer?.x?.` in app.js."""
    app = APP_JS.read_text(encoding="utf-8")
    verbs = set(re.findall(r"\bstate\.viewer\s*\??\.\s*([A-Za-z_$][\w$]*)", app))
    if len(verbs) < 10:
        raise AssertionError(f"only {len(verbs)} viewer calls found in app.js: {verbs}")
    return verbs


def _button(el_id):
    """The markup of one <button id=...>, or None."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    m = re.search(r"<button\b[^>]*\bid=\"" + re.escape(el_id) + r"\"[^>]*>(.*?)</button>",
                  html, re.S)
    return m.group(0) if m else None


def _label(markup):
    """A button's visible text: its markup with tags and comments stripped."""
    inner = re.sub(r"\A<button\b[^>]*>|</button>\Z", "", markup, flags=re.S)
    inner = re.sub(r"<!--.*?-->|<[^>]+>", " ", inner, flags=re.S)
    return " ".join(inner.split())


class ViewerHydrogenToggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.surface = _public_surface()
        cls.called = _verbs_called()
        cls.toggle = _button(TOGGLE_ID)

    def test_every_viewer_verb_app_js_calls_is_exposed_by_the_adapter(self):
        missing = sorted(self.called - self.surface)
        self.assertFalse(
            missing,
            f"app.js calls state.viewer.{{{', '.join(missing)}}}, which viewer-adapter.js "
            "does not expose. Several of these calls are optional-chained, so this does "
            "not throw in the browser -- the control that depends on it simply stops "
            "working.",
        )

    def test_the_hydrogen_toggle_is_wired(self):
        self.assertIsNotNone(
            self.toggle,
            f'index.html has no <button id="{TOGGLE_ID}">: the viewer\'s hydrogen '
            "display toggle is gone.",
        )
        m = re.search(r'onclick="([A-Za-z_$][\w$]*)\(', self.toggle)
        self.assertIsNotNone(m, f"#{TOGGLE_ID} has no onclick handler")
        handler = m.group(1)
        app = APP_JS.read_text(encoding="utf-8")
        # re.search, not assertRegex: a failure there prints the whole 12k-line file.
        self.assertTrue(
            re.search(r"^(?:async\s+)?function\s+" + re.escape(handler) + r"\s*\(",
                      app, re.M),
            f"#{TOGGLE_ID} calls {handler}(), which app.js does not define.",
        )
        for verb in ("setHideHydrogens", "getHideHydrogens"):
            self.assertIn(
                verb, self.surface,
                f"viewer-adapter.js no longer exposes {verb}; the toggle has nothing to "
                "drive. (app.js calls it optionally, so this would fail silently.)",
            )

    def test_the_view_toggle_does_not_read_like_the_edit_buttons(self):
        view_label = _label(self.toggle).casefold()
        self.assertTrue(view_label, f"#{TOGGLE_ID} has no visible label")
        for el_id in EDIT_BUTTON_IDS:
            markup = _button(el_id)
            self.assertIsNotNone(
                markup,
                f"#{el_id} is gone. It is one of the hydrogen controls that EDIT the "
                "molecule; this file compares the viewer's display toggle against them, "
                "so decide what replaced it.",
            )
            self.assertNotEqual(
                view_label, _label(markup).casefold(),
                f'#{TOGGLE_ID} and #{el_id} both read "{_label(markup)}". One only '
                "changes what is drawn and the other rewrites the molecule; two "
                "controls that read the same is the confusion this feature avoided.",
            )
        self.assertNotIn(
            "remove", view_label,
            f'#{TOGGLE_ID} reads "{_label(self.toggle)}". "Remove" is the verb the '
            "destructive hydrogen buttons use; the view filter removes nothing.",
        )


if __name__ == "__main__":
    unittest.main()
