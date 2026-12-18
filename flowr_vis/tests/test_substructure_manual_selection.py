"""The worker must hand the generator's real fixed set to the substructure filter.

When the user hand-picks atoms in a conditional mode, ``_run_flowr_generation`` /
``_run_flowr_generation_mol`` set ``interpolant.custom_replace_indices`` and the
auto-derived mask is discarded. ``gen_util.filter_substructure`` used to receive nothing
about that selection and re-derived the mask itself, so it required back exactly the part
the user asked to be replaced -- "Very low substructure match rate (0.0%)".

Two things are pinned here:

* ``_atoms_held_fixed``'s polarity. ``custom_replace_indices`` lists atoms to REPLACE and
  the filter wants the complement; inverting it reproduces the bug exactly.
* that every ``filter_substructure`` call in worker.py passes ``fixed_atom_indices``, and
  that both generation functions compute it. A model-free test cannot execute those call
  sites, so they are read from worker.py's AST -- the same approach as
  ``test_worker_growing.py``.

``worker.py`` imports its siblings by bare name, so it is importable only with
``flowr_vis/`` on the path and with the ``vis`` extra; the AST tests need neither.
"""

import ast
import sys
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import worker
except ImportError as exc:  # fastapi and friends live behind `uv sync --extra vis`
    worker = None
    _IMPORT_ERROR = str(exc)

WORKER_TREE = ast.parse((_VIS_DIR / "worker.py").read_text())

_GEN_FUNCTIONS = ("_run_flowr_generation", "_run_flowr_generation_mol")


def _calls_named(tree, name):
    """Every call in `tree` to `name` or `<something>.name`."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == name:
            found.append(node)
        elif isinstance(func, ast.Name) and func.id == name:
            found.append(node)
    return found


def _function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in worker.py")


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class AtomsHeldFixedTests(unittest.TestCase):
    """The one place the replace/keep inversion happens."""

    def test_it_returns_the_complement_of_the_replace_set(self):
        self.assertEqual([3, 4], worker._atoms_held_fixed([0, 1, 2, 5], 6))

    def test_it_is_not_the_replace_set_itself(self):
        # The mistake that reproduces the 0%-match bug: the filter would then demand
        # back precisely the atoms the user marked for replacement.
        replace = [0, 1, 2, 3, 4, 5]
        self.assertNotEqual(replace, worker._atoms_held_fixed(replace, 10))
        self.assertEqual([6, 7, 8, 9], worker._atoms_held_fixed(replace, 10))

    def test_replacing_everything_leaves_nothing_fixed(self):
        # An empty result is meaningful, not a failure: nothing is required of the
        # generated molecules. check_substructure_match accepts on an empty selection.
        self.assertEqual([], worker._atoms_held_fixed(range(6), 6))

    def test_replacing_nothing_fixes_everything(self):
        self.assertEqual([0, 1, 2], worker._atoms_held_fixed([], 3))

    def test_duplicates_and_disorder_do_not_matter(self):
        self.assertEqual([1, 3], worker._atoms_held_fixed([4, 0, 2, 0, 4], 5))

    def test_the_result_is_sorted_and_within_the_reference(self):
        held = worker._atoms_held_fixed([7, 1], 5)
        self.assertEqual(sorted(held), held)
        self.assertTrue(all(0 <= i < 5 for i in held))


class FilterCallSiteTests(unittest.TestCase):
    """Read worker.py: a model-free test cannot reach these lines at runtime."""

    def test_every_substructure_filter_call_passes_the_fixed_atoms(self):
        calls = _calls_named(WORKER_TREE, "filter_substructure")
        self.assertTrue(calls, "no filter_substructure call found in worker.py")
        for call in calls:
            keywords = [kw.arg for kw in call.keywords]
            self.assertIn(
                "fixed_atom_indices",
                keywords,
                f"worker.py line {call.lineno}: filter_substructure without "
                "fixed_atom_indices re-derives the auto mask and rejects everything a "
                "hand-picked selection produced",
            )

    def test_both_generation_paths_compute_the_fixed_set(self):
        for name in _GEN_FUNCTIONS:
            with self.subTest(function=name):
                self.assertTrue(
                    _calls_named(_function(WORKER_TREE, name), "_atoms_held_fixed"),
                    f"{name} never inverts the user's selection for the filter",
                )

    def test_the_fixed_set_is_inverted_from_the_same_list_the_interpolant_got(self):
        # Both must read `fixed_atoms`; handing the filter anything else would let the
        # two masks drift apart again.
        for name in _GEN_FUNCTIONS:
            with self.subTest(function=name):
                call = _calls_named(_function(WORKER_TREE, name), "_atoms_held_fixed")[0]
                self.assertEqual(
                    "fixed_atoms",
                    getattr(call.args[0], "id", None),
                    f"{name}: _atoms_held_fixed must invert the same list that becomes "
                    "interpolant.custom_replace_indices",
                )

    def test_the_fixed_set_is_only_used_when_the_user_overrode_the_mask(self):
        # With no manual selection the auto-mask path must be reached unchanged, which
        # means `None` -- so the computation has to sit behind _user_overrides_mask.
        for name in _GEN_FUNCTIONS:
            with self.subTest(function=name):
                func = _function(WORKER_TREE, name)
                guards = [
                    node
                    for node in ast.walk(func)
                    if isinstance(node, ast.IfExp)
                    and _calls_named(node.body, "_atoms_held_fixed")
                ]
                self.assertTrue(
                    guards,
                    f"{name}: _atoms_held_fixed is not behind a conditional",
                )
                names = {
                    n.id for g in guards for n in ast.walk(g.test) if isinstance(n, ast.Name)
                }
                self.assertIn("_user_overrides_mask", names)


if __name__ == "__main__":
    unittest.main()
