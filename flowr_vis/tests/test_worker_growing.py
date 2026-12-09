"""The LBDD worker must hand the growth centre and the ring choice to FLOWR.

Both are one-line omissions that cost nothing to make and nothing visible at runtime:

* the growth centre only reaches the model's coordinate frame if the worker calls
  ``set_prior_center`` -- otherwise growing ignores where the user pointed;
* ``filter_substructure`` silently checks ring system 0 unless it is given the index the
  prior was built with, so core growing on any other ring throws every molecule away
  ("No valid molecules generated").

Keeping the growth distance costs a rigid translation of the whole result
(``interpolate.py`` ``_zero_com_fragment_growing_prior``). ``GrowingTranslationTests``
below pins the worker undoing it as the molecules are decoded, which is what puts the
kept scaffold back on the uploaded ligand -- in the viewer, which draws that ligand next
to the results, and in the exported SDF. Back on it to within the model's final-step
prediction error, not exactly: see ``worker._mol_growing_translations`` for why and by
how much. The prior cloud is left exactly where the user put it.

The helpers' own behaviour is tested directly against priors a real interpolant builds;
the call sites, which a model-free test cannot execute, are pinned by reading worker.py's
AST.

``worker.py`` imports its siblings by bare name, so it is importable only with
``flowr_vis/`` on the path, and it needs the ``vis`` extra. Both are handled at import
time here, and the module is skipped rather than failed when the extra is absent.
"""

import ast
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from flowr.gen.tests.test_load_util_mol import (
    COORD_SCALE,
    GROWTH_OFFSET,
    _LigandFixture,
)

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import worker
except ImportError as exc:  # fastapi and friends live behind `uv sync --extra vis`
    worker = None
    _IMPORT_ERROR = str(exc)

WORKER_TREE = ast.parse((_VIS_DIR / "worker.py").read_text())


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


class _FakeInterpolant:
    def __init__(self):
        self.calls = []

    def set_prior_center(self, center, ref_com, coord_scale):
        self.calls.append((center, ref_com, coord_scale))


class _Decoded:
    """A decoded molecule, as far as the translation helper is concerned."""

    def __init__(self, n_atoms):
        self._n_atoms = n_atoms

    def GetNumAtoms(self):  # noqa: N802 - RDKit's name
        return self._n_atoms


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class PriorCentreTests(unittest.TestCase):
    def centre_file(self, line="C 10.0 20.0 30.0"):
        folder = Path(tempfile.mkdtemp())
        path = folder / "center.xyz"
        path.write_text(f"1\ncentre\n{line}\n")
        return str(path)

    def test_the_centre_and_the_reference_com_reach_the_interpolant(self):
        interpolant = _FakeInterpolant()
        worker._set_mol_prior_center(
            interpolant, self.centre_file(), [1.0, 2.0, 3.0], 2.5, "lig.sdf"
        )
        self.assertEqual(1, len(interpolant.calls))
        center, ref_com, scale = interpolant.calls[0]
        self.assertEqual([10.0, 20.0, 30.0], list(center))
        self.assertEqual([1.0, 2.0, 3.0], list(ref_com))
        self.assertEqual(2.5, scale)

    def test_an_unknown_reference_com_fails_loudly(self):
        # Proceeding would use the centre in raw file coordinates, tens of angstrom
        # from the centred ligand, and grow nowhere near where the user pointed.
        interpolant = _FakeInterpolant()
        with self.assertRaises(RuntimeError) as caught:
            worker._set_mol_prior_center(
                interpolant, self.centre_file(), None, 2.5, "lig.sdf"
            )
        self.assertIn("centre of mass", str(caught.exception))
        self.assertIn("lig.sdf", str(caught.exception))
        self.assertEqual([], interpolant.calls)


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class GrowingTranslationTests(_LigandFixture):
    """Every returned molecule must keep the input ligand's own coordinates."""

    def priors(
        self,
        grow_size=7,
        centre=True,
        mode="fragment_growing",
        n_mols=4,
        **extra,
    ):
        """`n_mols` priors from a real interpolant, as one generation batch would be."""
        random.seed(0)
        torch.manual_seed(0)
        interpolant, molecules = self.setup_mode(mode, grow_size=grow_size, **extra)
        if centre:
            ref_com = self.reference.mean(0)
            interpolant.set_prior_center(
                (ref_com + GROWTH_OFFSET).numpy(), ref_com.numpy(), COORD_SCALE
            )
        return interpolant, interpolant.interpolate(molecules * n_mols)[0]

    @staticmethod
    def batch(priors):
        """The priors collated and padded the way `datamodules._batch_to_dict` does."""
        width = max(prior.seq_length for prior in priors)
        coords = torch.zeros(len(priors), width, 3)
        mask = torch.zeros(len(priors), width, dtype=torch.long)
        fragment_mask = torch.zeros(len(priors), width, dtype=torch.long)
        for i, prior in enumerate(priors):
            n_atoms = prior.seq_length
            coords[i, :n_atoms] = prior.coords
            mask[i, :n_atoms] = 1
            fragment_mask[i, :n_atoms] = prior.fragment_mask.long()
        return {"coords": coords, "mask": mask, "fragment_mask": fragment_mask}

    def translations(self, interpolant, priors, decoded=None):
        return worker._mol_growing_translations(
            interpolant,
            self.batch(priors),
            decoded or [_Decoded(prior.seq_length) for prior in priors],
            COORD_SCALE,
        )

    def placed_kept_atoms(self, prior, shift):
        """Where a kept atom ends up in the viewer, with a perfect predictor.

        The sampling loop pins the kept fragment to its prior position after every
        step, so the prior's own kept coordinates (scaled back up by `coord_scale`)
        stand in here for what the decoder returns; the worker then adds the reference
        CoM and this shift. The real run returns the final corrector prediction instead
        -- `generate_molecules` does not forward `final_inpaint` -- so it lands within
        the model's final-step error of this, not on it. What these tests check is the
        translation, not the model.
        """
        kept = prior.fragment_mask.bool()
        return (
            prior.coords[kept].numpy() * COORD_SCALE
            + self.reference.mean(0).numpy()
            + shift
        )

    def assert_every_kept_fragment_is_the_input(self, priors, shifts, atol=2e-3):
        self.assertEqual(len(priors), len(shifts))
        for i, (prior, shift) in enumerate(zip(priors, shifts)):
            np.testing.assert_allclose(
                self.placed_kept_atoms(prior, shift),
                self.reference.numpy(),
                atol=atol,
                err_msg=f"molecule {i} does not overlay the input ligand",
            )

    def test_the_kept_atoms_of_every_molecule_land_on_the_input_ligand(self):
        # Only the worker's half: this would still pass if interpolate.py's re-centring
        # were deleted. The re-centring itself is guarded in
        # flowr/gen/tests/test_load_util_mol.py: LoadUtilMolTests
        # .test_the_growing_prior_is_centred_for_the_ligand_only_decoder and
        # .test_the_growth_offset_survives_the_integration_steps.
        interpolant, priors = self.priors()
        self.assert_every_kept_fragment_is_the_input(
            priors, self.translations(interpolant, priors)
        )

    def test_without_the_translation_the_kept_atoms_miss_the_input(self):
        # What the viewer showed before: a second copy of the scaffold, 1-4 A off the
        # uploaded ligand it is supposed to be identical to.
        _, priors = self.priors(grow_size=20)
        offset = np.abs(
            self.placed_kept_atoms(priors[0], np.zeros(3)) - self.reference.numpy()
        ).max()
        self.assertGreater(offset, 0.5)

    def test_sample_mol_sizes_is_handled_per_molecule(self):
        # The grow size varies molecule by molecule, so one nominal shift for the batch
        # would be wrong for nearly all of them.
        interpolant, priors = self.priors(
            grow_size=20, n_mols=8, sample_mol_sizes=True
        )
        grown = {
            int((~prior.fragment_mask.bool()).sum().item()) for prior in priors
        }
        self.assertGreater(len(grown), 1, "sample_mol_sizes did not vary the grow size")
        shifts = self.translations(interpolant, priors)
        self.assertGreater(
            len({tuple(np.round(shift, 6)) for shift in shifts}),
            1,
            "the per-molecule shifts are all the same",
        )
        self.assert_every_kept_fragment_is_the_input(priors, shifts)

    def test_no_translation_without_a_growth_centre(self):
        # Nothing was re-centred, so nothing may move.
        interpolant, priors = self.priors(centre=False)
        self.assertIsNone(self.translations(interpolant, priors))

    def test_no_translation_without_a_grow_size(self):
        # No grow size means a kept sub-fragment, which interpolate.py leaves in its
        # own frame; moving it by this formula would be moving it wrongly.
        interpolant, priors = self.priors(grow_size=None)
        self.assertIsNone(self.translations(interpolant, priors))

    def test_no_translation_for_a_centre_armed_outside_fragment_growing(self):
        # Defence in depth, not a statement about core growing as users reach it: the
        # worker never arms a centre in this mode (`_set_mol_prior_center` is gated on
        # `gen_mode == "fragment_growing"`), so this combination is hand-built here.
        # Armed anyway, the mode ignores the centre and keeps its own frame, and the
        # cross-check against the prior's own translation refuses every row.
        interpolant, priors = self.priors(grow_size=20, mode="core_growing")
        for shift in self.translations(interpolant, priors):
            np.testing.assert_array_equal(np.zeros(3), shift)

    def test_a_molecule_with_more_atoms_than_its_prior_is_left_alone(self):
        interpolant, priors = self.priors()
        decoded = [_Decoded(prior.seq_length) for prior in priors]
        decoded[1] = _Decoded(priors[1].seq_length + 1)
        shifts = self.translations(interpolant, priors, decoded=decoded)
        np.testing.assert_array_equal(np.zeros(3), shifts[1])
        self.assertTrue(np.any(shifts[0]), "the other molecules must still move")

    def test_atoms_dropped_while_decoding_do_not_stop_the_translation(self):
        # Atoms decoded as NOATOM are dropped from the mol; the translation belongs to
        # the prior, not to the atoms that survived it.
        interpolant, priors = self.priors()
        decoded = [_Decoded(prior.seq_length - 1) for prior in priors]
        shifts = self.translations(interpolant, priors, decoded=decoded)
        self.assert_every_kept_fragment_is_the_input(priors, shifts)


class CallSiteTests(unittest.TestCase):
    def test_the_ligand_only_run_sets_the_prior_centre(self):
        calls = _calls_named(
            _function(WORKER_TREE, "_run_flowr_generation_mol"),
            "_set_mol_prior_center",
        )
        self.assertEqual(1, len(calls))

    def test_the_prior_centre_is_set_before_any_sampling(self):
        # Counting the call is not enough: set after the dataloader is built, or after
        # the first batch, the centre would be ignored for the molecules already drawn.
        run = _function(WORKER_TREE, "_run_flowr_generation_mol")
        centre = _calls_named(run, "_set_mol_prior_center")[0]
        for later in ("get_dataloader", "generate_molecules"):
            calls = _calls_named(run, later)
            self.assertTrue(
                calls, f"no {later} call found in _run_flowr_generation_mol"
            )
            self.assertLess(
                centre.lineno,
                min(call.lineno for call in calls),
                f"_set_mol_prior_center must run before {later}",
            )

    def test_the_ligand_only_run_translates_its_results(self):
        calls = _calls_named(
            _function(WORKER_TREE, "_run_flowr_generation_mol"),
            "_mol_growing_translations",
        )
        self.assertEqual(1, len(calls))

    def test_the_results_are_translated_as_they_are_decoded(self):
        # The shift has to be applied to the coordinates, i.e. before the first filter
        # reads them; the only place that holds both the prior batch and the mols is
        # the decode loop that already shifts them back to the reference CoM.
        run = _function(WORKER_TREE, "_run_flowr_generation_mol")
        translate = _calls_named(run, "_mol_growing_translations")[0]
        positions = _calls_named(run, "SetAtomPosition")
        self.assertTrue(positions, "no SetAtomPosition call found")
        self.assertLess(translate.lineno, min(call.lineno for call in positions))

    def test_the_pocket_run_does_not_translate_its_results(self):
        # With a pocket the prior keeps the complex's frame, so there is nothing to
        # undo; translating would be the bug this fix removes, in reverse.
        self.assertEqual(
            [],
            _calls_named(
                _function(WORKER_TREE, "_run_flowr_generation"),
                "_mol_growing_translations",
            ),
        )

    def test_no_run_moves_its_prior_cloud(self):
        # The cloud is the record of where the user clicked, in the input file's frame.
        # Moving it was the display-side workaround this fix replaces, and it leaked
        # into the next run through the frontend's placement handle.
        for name in ("_run_flowr_generation", "_run_flowr_generation_mol"):
            self.assertEqual(
                [], _calls_named(_function(WORKER_TREE, name), "_shift_prior_cloud")
            )

    def test_every_substructure_filter_call_passes_the_ring_system_index(self):
        calls = _calls_named(WORKER_TREE, "filter_substructure")
        self.assertTrue(calls, "no filter_substructure call found in worker.py")
        for call in calls:
            keywords = [kw.arg for kw in call.keywords]
            self.assertIn(
                "ring_system_index",
                keywords,
                f"worker.py line {call.lineno}: filter_substructure without "
                "ring_system_index defaults to ring 0 and rejects everything the "
                "prior kept",
            )


if __name__ == "__main__":
    unittest.main()
