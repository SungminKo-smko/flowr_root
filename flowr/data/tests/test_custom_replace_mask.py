"""Contract for ``custom_replace_indices`` on the interpolants.

When atoms are picked in the UI in a mode other than ``substructure_inpainting``, the
generation entrypoint sets ``custom_replace_indices`` on the interpolant instead of
switching mode, so the mode's own prior (anisotropic covariance, ref-ligand CoM shift) is
preserved and only the mask changes. Before this attribute was read anywhere, that
selection was silently discarded.

These tests cover the override itself, which lives in
``_determine_modes_and_extract_masks``. Everything downstream takes the resulting mask as
an argument (``fixed_indices``, ``N_variable``, ``_compute_anisotropic_covariance``,
``_get_ref_com_shift``) and none of it re-derives the scaffold, so the mask is the whole
of the contract.

The override sits on ``GeometricInterpolant``, which ``ComplexInterpolant`` inherits, so
one implementation serves both the pocket-conditioned (SBDD) and ligand-only (LBDD)
generation paths -- the worker sets the attribute on either. That sharing is pinned below.

The method reads only plain attributes off ``self``, so it is exercised against a stub
rather than a constructed interpolant: building a real one would drag in a prior sampler
and a vocabulary that have nothing to do with masking.
"""

import unittest
from types import SimpleNamespace

import torch
from rdkit import Chem

from flowr.data.interpolate import ComplexInterpolant, GeometricInterpolant

# "True = keep fixed, False = generate", per the method's own docstring.
_extract_masks = GeometricInterpolant._determine_modes_and_extract_masks

SMILES = "c1ccc(CCO)cc1C(=O)N"


def _stub(**overrides):
    """The attribute surface the method touches, all modes off."""
    attrs = dict(
        inference=True,
        mixed_uncond_inpaint=False,
        scaffold_hopping=False,
        scaffold_elaboration=False,
        linker_inpainting=False,
        core_growing=False,
        fragment_growing=False,
        fragment_inpainting=False,
        substructure_inpainting=False,
        graph_inpainting=False,
        graph_inpainting_prob=0.0,
        substructure=None,
        grow_size=None,
        max_fragment_cuts=1,
        fragment_modes=None,
        ring_system_index=0,
        custom_replace_indices=None,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _mol():
    """A molecule with a scaffold and a side chain, so the auto mask is not trivial."""
    mol = Chem.MolFromSmiles(SMILES)
    assert mol is not None
    return mol


def _run(stub):
    mol = _mol()
    to_mols = [SimpleNamespace(seq_length=mol.GetNumAtoms())]
    return _extract_masks(stub, to_mols, [mol], None), mol.GetNumAtoms()


class AutoMaskBaselineTests(unittest.TestCase):
    def test_scaffold_hopping_without_a_selection_keeps_the_extracted_mask(self):
        results, n_atoms = _run(_stub(scaffold_hopping=True))
        mode, mask, is_local = results[0]
        self.assertEqual("scaffold_hopping", mode)
        self.assertFalse(is_local)
        self.assertEqual(n_atoms, mask.numel())
        # The point of the baseline: RDKit picked a real, partial mask. If this were
        # all-True or all-False the override tests below would prove nothing.
        self.assertTrue(bool(mask.any()))
        self.assertFalse(bool(mask.all()))


class OverrideTests(unittest.TestCase):
    def test_a_selection_replaces_the_extracted_mask(self):
        picked = [0, 1, 2]
        results, n_atoms = _run(
            _stub(scaffold_hopping=True, custom_replace_indices=picked)
        )
        mode, mask, is_local = results[0]

        self.assertEqual("scaffold_hopping", mode)  # mode is untouched: prior survives
        self.assertFalse(is_local)
        expected = torch.ones(n_atoms, dtype=torch.bool)
        expected[torch.tensor(picked)] = False
        self.assertTrue(torch.equal(expected, mask))

    def test_the_override_differs_from_what_extraction_would_have_given(self):
        # Guards against a selection that happens to match the auto mask making the
        # test above pass for the wrong reason.
        auto = _run(_stub(scaffold_hopping=True))[0][0][1]
        over = _run(_stub(scaffold_hopping=True, custom_replace_indices=[0, 1, 2]))[0][
            0
        ][1]
        self.assertFalse(torch.equal(auto, over))

    def test_every_global_mode_honours_the_selection(self):
        for mode_flag in (
            "scaffold_hopping",
            "scaffold_elaboration",
            "linker_inpainting",
            "core_growing",
        ):
            with self.subTest(mode=mode_flag):
                results, n_atoms = _run(
                    _stub(**{mode_flag: True}, custom_replace_indices=[4])
                )
                _, mask, _ = results[0]
                expected = torch.ones(n_atoms, dtype=torch.bool)
                expected[4] = False
                self.assertTrue(torch.equal(expected, mask))

    def test_an_empty_selection_is_a_no_op(self):
        auto = _run(_stub(scaffold_hopping=True))[0][0][1]
        for empty in ([], None):
            with self.subTest(value=empty):
                mask = _run(
                    _stub(scaffold_hopping=True, custom_replace_indices=empty)
                )[0][0][1]
                self.assertTrue(torch.equal(auto, mask))


class SharedAcrossWorkflowsTests(unittest.TestCase):
    def test_the_pocket_interpolant_inherits_the_same_implementation(self):
        # The worker sets custom_replace_indices on the ComplexInterpolant for SBDD and
        # on the GeometricInterpolant for LBDD. If these ever diverged, one of the two
        # workflows would go back to silently discarding the selection.
        self.assertIs(
            GeometricInterpolant._determine_modes_and_extract_masks,
            ComplexInterpolant._determine_modes_and_extract_masks,
        )


class LocalModeTests(unittest.TestCase):
    def test_substructure_inpainting_is_left_to_its_own_query(self):
        # In a local mode the selection already arrives as ``substructure``. Letting
        # the override win here would apply it twice, and without the inversion that
        # local modes depend on -- i.e. it would fix exactly the atoms the user asked
        # to regenerate.
        results, n_atoms = _run(
            _stub(
                substructure_inpainting=True,
                substructure=[[0, 1]],
                custom_replace_indices=[7, 8, 9],
            )
        )
        mode, mask, is_local = results[0]
        self.assertEqual("substructure_inpainting", mode)
        self.assertTrue(is_local)

        # Inverted for local modes: the queried atoms are the ones regenerated.
        expected = torch.zeros(n_atoms, dtype=torch.bool)
        expected[torch.tensor([0, 1])] = True
        self.assertTrue(torch.equal(~expected, mask))


class OutOfRangeTests(unittest.TestCase):
    def test_out_of_range_indices_are_dropped_and_reported(self):
        # A selection made against a different hydrogen treatment would otherwise
        # index past the end, or silently fix the wrong atoms.
        results, n_atoms = _run(
            _stub(scaffold_hopping=True, custom_replace_indices=[1, 10_000, -3])
        )
        _, mask, _ = results[0]
        expected = torch.ones(n_atoms, dtype=torch.bool)
        expected[1] = False
        self.assertTrue(torch.equal(expected, mask))

    def test_a_wholly_out_of_range_selection_falls_back_to_extraction(self):
        auto = _run(_stub(scaffold_hopping=True))[0][0][1]
        mask = _run(
            _stub(scaffold_hopping=True, custom_replace_indices=[500, 501])
        )[0][0][1]
        self.assertTrue(torch.equal(auto, mask))


if __name__ == "__main__":
    unittest.main()
