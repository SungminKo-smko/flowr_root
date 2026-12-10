"""Name-level bookkeeping for the saved session in app.js. NOT a behaviour guard.

Read this before trusting it. This file compares **sets of names** between
`_buildSessionPayload()`, `_SETTING_DOM_WRITERS`, the functions that read each saved block, and
`index.html`. That is all it can do honestly: there is no JavaScript parser available
here, only regular expressions over the source, so anything that depends on what the code
*does* is out of reach.

What it checks:

  * every key `_buildSessionPayload()` writes under `settings:` has a `_SETTING_DOM_WRITERS` entry,
    and every entry has a key somebody saves;
  * every key under `settings:`, `generation:`, `viewState:`, `protein:`, `ligand:`,
    `workflow:` and `activeLearning:` is named by the function that restores that block
    -- so a value cannot be added to the file and silently dropped on restore. This is a
    name match, not a call: a read-back that is commented out, or named only in prose,
    still satisfies it;
  * the set of top-level `session` keys is fixed, because nothing else looks at those;
  * every `_SESSION_GEN_PARAMS` element id exists in `index.html`.

**What it does NOT check, and cannot.** None of this is covered, and a change that breaks
any of it will leave this file green:

  * ordering -- that `onModeChange()` runs before `_applySavedSettingsToDom()`, or at all.
    An earlier version of this file asserted that from the source text; it was deleted
    because it could not tell a call from a mention (a comment, a `setTimeout`, a wrapped
    or aliased call, a one-character selector typo that makes the surrounding `if` never
    run) and it rejected correct code, including the defensive form of the very fix it was
    meant to protect.
  * runtime behaviour of any kind: whether a writer runs, writes the element it names, or
    is invoked at all (`.forEach(write => write(settings))` losing its argument is
    invisible here), and whether a value survives to the request payload.
  * values, defaults, ranges and types.
  * which controls the request reads. A scan of `getElementById` inside
    `startGeneration()` was deleted too: of twelve ways to feed a control into the
    payload it caught one, and it missed the pattern this very file uses most --
    `state.X` set by a change listener, which is how `anisotropicPrior`,
    `refLigandComPrior` and `numHeavyAtoms` reach the payload.

So: the original bug class ("screen and request disagree after a restore") is **not**
guarded by this file. It is guarded by review. What is pinned here is the clerical half
-- a saved key with no reader, a writer with no key -- which is cheap to check and does
go wrong.

The extractions are anchored on app.js's own layout (`const NAME = [`, a key at a known
indent, a top-level `}`). A test that silently stopped matching would be worse than no
test, so every extraction -- the writers table, the saved blocks and the function bodies
alike -- raises if its anchor is gone or if the region it captured has run on past its
end, and SOURCE_ANCHORS gives the smallest number of items each must still find.
"""

import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_JS = REPO / "flowr_vis/frontend/app.js"
INDEX_HTML = REPO / "flowr_vis/frontend/index.html"

# Fixed on purpose: top-level keys get no reader check of any kind, so the set itself is
# the check. A new one that the generation request payload reads is a *setting* -- it
# wants a _SETTING_DOM_WRITERS entry, as priorPlacedCenter has, and a read in
# restoreSession(). Nothing here can verify either; the point is to make the author look.
EXPECTED_TOP_LEVEL_KEYS = {
    "version",
    "savedAt",
    "savedBy",
    "workflow",
    "protein",
    "ligand",
    "generation",
    "settings",
    "viewState",
    "generationParams",
    "originalLigand",
    "priorCloud",
    "priorPlacedCenter",
    "activeLearning",
}

# One row per nested block of the saved session: (key in `session`, the indent its keys
# sit at inside _buildSessionPayload(), the function that reads it back, the access forms that
# count as naming key K). "Named by" is the whole claim -- not "used correctly".
# A row's reader may be a TUPLE of signatures, whose bodies are concatenated before
# the "is it named?" check. `generation` needs that: the rule for which ligand list a
# session puts on screen was extracted into _sessionCurrentResults() so that it could
# be tested on its own and so that it could state, in one place, that it must match
# POST /api/session/restore exactly. It reads `gen?.generatedResults`, so restoreSession()
# no longer names that key itself.
NESTED_BLOCKS = [
    ("generation", 12,
     ("async function restoreSession(", "function _sessionCurrentResults("),
     ["session.generation?.{k}", "session.generation.{k}", "gen?.{k}"]),
    ("viewState", 12, "function _restoreViewState(", ["vs.{k}"]),
    ("protein", 12, "function _restoreProteinUI(", ["protein.{k}"]),
    ("ligand", 12, "function _restoreLigandUI(", ["ligand.{k}"]),
    ("workflow", 12, "async function restoreSession(",
     ["session.workflow?.{k}", "session.workflow.{k}"]),
    ("activeLearning", 12, "async function restoreSession(",
     ["session.activeLearning?.{k}"]),
]

# {anchor name: the smallest number of items its extraction must still find}
SOURCE_ANCHORS = {
    "_SESSION_GEN_PARAMS ids": 18,
    "_SETTING_DOM_WRITERS keys": 8,
    "_buildSessionPayload settings keys": 7,
    "_buildSessionPayload top-level keys": 14,
}

# A line that starts one of these in column 1 cannot be inside the blocks we extract, so
# finding one means an end anchor was missed and the block ran on into later code.
RUN_ON_RE = re.compile(r"^(?:const|let|var|function|async function|class)\s")


def _names(body, access):
    """Is `access` present as a whole name, not as part of a longer one?

    A plain substring test is not enough, at either end: `ligand.smilesNoH`
    contains `ligand.smiles`, so deleting the read of `smiles` left this file
    green, and `oldligand.refAffinity` contains `ligand.refAffinity`, so a
    renamed object satisfied it. The name has to start and end where it does --
    neither neighbouring character may continue an identifier or a lookup. All
    `access` values are `object.key` or `object?.key` chains, never a leading
    dot, so the left-hand guard is safe to apply unconditionally.
    """
    pattern = r"(?<![A-Za-z0-9_$.])" + re.escape(access) + r"(?![A-Za-z0-9_$])"
    return re.search(pattern, body) is not None


def _lines():
    """app.js as right-stripped lines: a stray trailing space must not defeat an anchor."""
    return [ln.rstrip() for ln in APP_JS.read_text().splitlines()]


def _block(start_re, end_re, *, anchor, after=0, forbid_re=None):
    """The lines strictly between the first `start_re` at/after `after` and its `end_re`.

    Raises rather than returning an empty or run-on block: an anchor that stopped
    matching must break the test, not quietly pass it. End anchors are prefix patterns
    (no `$`), so a trailing comment such as `}; // end of table` cannot slip past them.
    `forbid_re` is a second run-on detector for the caller's own structure -- a sibling
    key at the parent's indent, say -- on top of the top-level declaration check.
    """
    lines = _lines()
    start = next(
        (i for i in range(after, len(lines)) if re.match(start_re, lines[i])), None
    )
    if start is None:
        raise AssertionError(
            f"anchor gone: {anchor} -- no line matching {start_re!r} in {APP_JS}. "
            "app.js was restructured; re-anchor this test before trusting it."
        )
    end = next(
        (i for i in range(start + 1, len(lines)) if re.match(end_re, lines[i])), None
    )
    if end is None:
        raise AssertionError(
            f"anchor gone: {anchor} -- found {start_re!r} at line {start + 1} but no "
            f"closing {end_re!r} after it in {APP_JS}."
        )
    body = lines[start + 1 : end]
    run_on = [ln for ln in body if RUN_ON_RE.match(ln)]
    if not run_on and forbid_re is not None:
        run_on = [ln for ln in body if re.match(forbid_re, ln)]
    if run_on:
        raise AssertionError(
            f"anchor gone: {anchor} -- the block from line {start + 1} to {end + 1} "
            f"contains a top-level declaration ({run_on[0]!r}), so {end_re!r} matched "
            "something later than the real end and the block has run on."
        )
    return body, start


def _function_body(signature_prefix, anchor):
    """A top-level function's body: from its signature line to the next `}` in column 1.

    Run-on matters as much here as in _block: indent a function's closing brace by one
    space and the body silently swallows the next function, after which a read-back can
    be deleted and the "is it named?" checks still pass on the neighbour's text. So the
    body may not contain the start of another top-level declaration.
    """
    lines = _lines()
    start = next(
        (i for i, ln in enumerate(lines) if ln.startswith(signature_prefix)), None
    )
    if start is None:
        raise AssertionError(
            f"anchor gone: {anchor} -- no line starting {signature_prefix!r} in {APP_JS}"
        )
    end = next(
        (i for i in range(start + 1, len(lines)) if re.match(r"^\}", lines[i])), None
    )
    if end is None:
        raise AssertionError(
            f"anchor gone: {anchor} -- no closing `}}` in column 1 after line {start + 1}"
        )
    run_on = [ln for ln in lines[start + 1 : end] if RUN_ON_RE.match(ln)]
    if run_on:
        raise AssertionError(
            f"anchor gone: {anchor} -- the body from line {start + 1} to {end + 1} "
            f"contains a top-level declaration ({run_on[0]!r}), so the closing brace "
            "was missed and the body has run on into later code."
        )
    return lines[start : end + 1]


def _session_gen_param_ids():
    block, _ = _block(
        r"^const _SESSION_GEN_PARAMS = \[",
        r"^\];",
        anchor="_SESSION_GEN_PARAMS ids",
    )
    return re.findall(r"id: '([^']+)'", "\n".join(block))


def _setting_dom_writer_keys():
    block, _ = _block(
        r"^const _SETTING_DOM_WRITERS = \{",
        r"^\};",
        anchor="_SETTING_DOM_WRITERS keys",
    )
    text = "\n".join(block)
    # One writer per entry, starting at four spaces: `key: () =>` / `key: (settings) =>`.
    return re.findall(r"^    (\w+): \(", text, re.MULTILINE), text


def _saved_session_keys():
    """(top-level keys of the `session` literal, {block name: its keys})."""
    save_fn = next(
        (
            i
            for i, ln in enumerate(_lines())
            if ln.startswith("function _buildSessionPayload()")
        ),
        None,
    )
    if save_fn is None:
        raise AssertionError(
            f"anchor gone: the session payload builder is not declared as "
            f"`function _buildSessionPayload()` in {APP_JS}. saveSession() used to "
            f"hold the literal itself; it was extracted so that saving a file and "
            f"re-registering a forgotten job build the same object."
        )
    block, start = _block(
        r"^    const session = \{",
        r"^    \};",
        anchor="_buildSessionPayload top-level keys",
        after=save_fn,
    )
    top = re.findall(r"^        (\w+):", "\n".join(block), re.MULTILINE)

    blocks = {}
    for name, indent in [("settings", 12)] + [(n, i) for n, i, _r, _f in NESTED_BLOCKS]:
        if name in blocks:
            continue
        # `protein:`/`ligand:` open with a ternary (`state.X ? {`) and close with
        # `} : null,`, the rest with a plain `{` and `},` -- hence `\}[^{]*,`, which
        # also tolerates a trailing comment. forbid_re catches the other failure: an
        # end anchor that matched a LATER sibling's close, so the block swallowed the
        # keys in between (which is exactly what a stricter `^        \},` did here).
        inner, _ = _block(
            rf"^        {name}: .*\{{",
            r"^        \}[^{]*,",
            anchor=f"_buildSessionPayload {name} keys",
            after=start,
            forbid_re=r"^        \w+:",
        )
        blocks[name] = re.findall(
            rf"^{' ' * indent}(\w+):", "\n".join(inner), re.MULTILINE
        )
    return top, blocks


class SourceAnchorTests(unittest.TestCase):
    """If app.js is restructured, these fail before the contract tests pass vacuously."""

    def test_every_anchor_still_finds_its_items(self):
        top, blocks = _saved_session_keys()
        counts = {
            "_SESSION_GEN_PARAMS ids": len(_session_gen_param_ids()),
            "_SETTING_DOM_WRITERS keys": len(_setting_dom_writer_keys()[0]),
            "_buildSessionPayload settings keys": len(blocks["settings"]),
            "_buildSessionPayload top-level keys": len(top),
        }
        for anchor, minimum in SOURCE_ANCHORS.items():
            with self.subTest(anchor=anchor):
                self.assertGreaterEqual(
                    counts[anchor],
                    minimum,
                    f"{anchor}: found {counts[anchor]}, expected at least {minimum}. "
                    "Either the list really shrank (lower the number and say why) or "
                    "the regex stopped matching app.js's layout.",
                )

    def test_every_nested_block_was_found_with_keys(self):
        _, blocks = _saved_session_keys()
        for name, _indent, _reader, _forms in NESTED_BLOCKS:
            with self.subTest(block=name):
                self.assertGreater(
                    len(blocks[name]),
                    1,
                    f"_buildSessionPayload()'s `{name}:` block yielded {blocks[name]} -- the "
                    "indent anchor probably stopped matching.",
                )

    def test_the_extracted_names_are_the_known_ones(self):
        """A spot check that the regexes read names, not noise."""
        self.assertIn("n-samples", _session_gen_param_ids())
        self.assertIn("fixedAtoms", _setting_dom_writer_keys()[0])
        top, blocks = _saved_session_keys()
        self.assertIn("generationParams", top)
        self.assertIn("seed", blocks["settings"])
        self.assertIn("genMode", blocks["generation"])


class SavedKeyBookkeepingTests(unittest.TestCase):
    def test_every_saved_setting_has_a_dom_writer(self):
        """A saved setting with no writer leaves a stale control on screen."""
        _, blocks = _saved_session_keys()
        writers, _ = _setting_dom_writer_keys()
        missing = sorted(set(blocks["settings"]) - set(writers))
        self.assertEqual(
            missing,
            [],
            f"session.settings keys with no _SETTING_DOM_WRITERS entry: {missing}. "
            "Restoring such a session leaves the control showing whatever was there "
            "before while the next request sends the saved value.",
        )

    def test_every_dom_writer_has_a_key_to_write(self):
        """A writer for a key nobody saves is dead code that reads as coverage."""
        top, blocks = _saved_session_keys()
        writers, _ = _setting_dom_writer_keys()
        orphans = sorted(set(writers) - set(blocks["settings"]) - set(top))
        self.assertEqual(
            orphans,
            [],
            f"_SETTING_DOM_WRITERS entries for keys _buildSessionPayload() does not write: "
            f"{orphans}. A writer whose key was renamed or dropped never runs on real "
            "data, but still makes the key-level checks here look satisfied.",
        )

    def test_every_saved_setting_is_read_back(self):
        """The third copy: restoreSession()'s `state.X = session.settings.X` lines.

        Forget one and the writer and the request payload agree on the default, so the
        screen is consistent and the saved value is simply gone. A setting with no mirror
        in `state` (the seed) is named by its writer instead; either counts.
        """
        _, blocks = _saved_session_keys()
        restore = "\n".join(
            _function_body("async function restoreSession(", "restoreSession body")
        )
        _, writers_text = _setting_dom_writer_keys()
        for key in blocks["settings"]:
            with self.subTest(setting=key):
                into_state = (
                    _names(restore, f"session.settings?.{key}")
                    or _names(restore, f"session.settings.{key}")
                )
                from_file = _names(writers_text, f"settings.{key}")
                self.assertTrue(
                    into_state or from_file,
                    f'session.settings.{key} is saved but never named on the way back: '
                    f'no "session.settings?.{key}" in restoreSession() and no '
                    f'"settings.{key}" in _SETTING_DOM_WRITERS.',
                )

    def test_every_nested_saved_value_is_read_back(self):
        """The same rule for the blocks beside `settings:`, which have no writer table."""
        _, blocks = _saved_session_keys()
        for name, _indent, reader, forms in NESTED_BLOCKS:
            readers = (reader,) if isinstance(reader, str) else reader
            body = "\n".join(
                ln
                for sig in readers
                for ln in _function_body(sig, f"{name} reader {sig!r}")
            )
            for key in blocks[name]:
                with self.subTest(block=name, key=key):
                    self.assertTrue(
                        any(_names(body, form.format(k=key)) for form in forms),
                        f"session.{name}.{key} is saved but {readers!r} never names it "
                        f"(looked for {[f.format(k=key) for f in forms]}). It would be "
                        "written to the file and dropped on restore.",
                    )

    def test_the_top_level_saved_keys_are_the_fixed_set(self):
        top, _ = _saved_session_keys()
        self.assertEqual(
            set(top),
            EXPECTED_TOP_LEVEL_KEYS,
            "_buildSessionPayload()'s top-level keys changed. A new one that the generation "
            "request payload reads is a setting: give it a _SETTING_DOM_WRITERS entry "
            "(as priorPlacedCenter has) and a read in restoreSession(), then add it to "
            "EXPECTED_TOP_LEVEL_KEYS.",
        )

    def test_every_saved_control_id_exists_in_the_markup(self):
        """A descriptor id that matches no element saves its fallback for ever."""
        html = INDEX_HTML.read_text()
        for el_id in _session_gen_param_ids():
            with self.subTest(element=el_id):
                self.assertRegex(
                    html,
                    rf'id="{re.escape(el_id)}"',
                    f'_SESSION_GEN_PARAMS has id "{el_id}", which index.html does not '
                    "define: _collectGenParams() would save the fallback instead of the "
                    "value on screen.",
                )


if __name__ == "__main__":
    unittest.main()
