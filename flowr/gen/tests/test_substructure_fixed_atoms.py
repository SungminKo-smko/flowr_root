"""The substructure filter must check the mask the generator actually used.

In a conditional mode the user can hand-pick atoms in FLOWR.ui. The interpolant then
takes that selection as ``custom_replace_indices`` and discards the auto-derived mask
wholesale (``flowr/data/interpolate.py`` ``_get_inpainting_masks``), but
``check_substructure_match`` re-derived the expected fixed set from the reference for
every mode. The two therefore asked for different substructures, and because the auto
mask keeps every ring atom, inverting it demands every ring atom back with matching
aromaticity -- so a selection that touched any ring rejected everything
(``0/55 matched``, reported 2026-12-17).

``fixed_atom_indices`` is the channel for the generator's real fixed set. These tests pin

* its polarity -- it names the atoms to KEEP, never the ones to replace, and swapping the
  two reproduces the bug;
* that it overrides the per-mode extraction rather than intersecting with it;
* that omitting it, or passing ``None``, leaves every mode byte-for-byte as it was;
* that an index off the reference's numbering is refused loudly instead of silently
  checking the wrong atoms, which would be indistinguishable from the original bug.

Matching is topological (``HasSubstructMatch``), so these molecules need no conformers.
"""

import random
import unittest

import torch
from rdkit import Chem

from flowr.gen.utils import check_substructure_match, filter_substructure

# Phenylacetic acid. ``extract_scaffold_elaboration(invert_mask=True)`` keeps the whole
# aromatic ring (atoms 0-5) and offers the acid arm (6-9) for replacement.
REF_SMILES = "c1ccccc1CC(=O)O"
RING_ATOMS = [0, 1, 2, 3, 4, 5]
ACID_ARM_ATOMS = [6, 7, 8, 9]

# Keeps the acid arm, replaces the aromatic ring with a saturated one. This is what a
# user who marked the ring for replacement asks for -- and exactly what the auto mask
# forbids.
SATURATED_RING = "OC(=O)CC1CCCCC1"
# Keeps the aromatic ring, replaces the acid arm: what the auto mask asks for.
RING_KEPT = "c1ccccc1CC(=O)OC"
# Keeps neither.
NEITHER = "c1ccc(CCO)nc1"


def _ref():
    mol = Chem.MolFromSmiles(REF_SMILES)
    assert mol is not None and mol.GetNumAtoms() == 10
    return mol


def _gen(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


class ManualSelectionTests(unittest.TestCase):
    """A hand-picked selection reaches the filter and decides the match."""

    def test_the_molecule_that_kept_the_users_complement_passes(self):
        # User marked the ring for replacement -> only the acid arm must come back.
        self.assertTrue(
            check_substructure_match(
                _gen(SATURATED_RING),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=ACID_ARM_ATOMS,
            )
        )

    def test_the_molecule_that_lost_a_kept_atom_fails(self):
        self.assertFalse(
            check_substructure_match(
                _gen(NEITHER),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=ACID_ARM_ATOMS,
            )
        )

    def test_the_selection_overrides_the_auto_mask(self):
        # The regression itself: with the ring marked for replacement the saturated
        # analogue is what was asked for, yet the auto mask (which keeps the ring, with
        # its aromaticity) rejects it. Same molecule, same mode, both answers.
        gen, ref = _gen(SATURATED_RING), _ref()
        self.assertFalse(
            check_substructure_match(gen, ref, "scaffold_elaboration"),
            "the auto mask is expected to reject this -- that is the bug being fixed",
        )
        self.assertTrue(
            check_substructure_match(
                gen, ref, "scaffold_elaboration", fixed_atom_indices=ACID_ARM_ATOMS
            )
        )

    def test_polarity_is_the_atoms_kept_not_the_atoms_replaced(self):
        # Handing over the replace set instead of its complement is the one-character
        # mistake that reproduces the original symptom, so it must flip both answers.
        gen, ref = _gen(SATURATED_RING), _ref()
        self.assertTrue(
            check_substructure_match(
                gen, ref, "scaffold_elaboration", fixed_atom_indices=ACID_ARM_ATOMS
            )
        )
        self.assertFalse(
            check_substructure_match(
                gen, ref, "scaffold_elaboration", fixed_atom_indices=RING_ATOMS
            ),
            "passing the REPLACE set must not pass: it demands the ring back",
        )

    def test_selecting_every_atom_requires_nothing(self):
        # Complement of "replace everything" is empty: there is no substructure left to
        # require, so nothing may be thrown away. Not the same as None, which would fall
        # back to the auto mask and reject the lot.
        for smiles in (SATURATED_RING, RING_KEPT, NEITHER):
            with self.subTest(smiles=smiles):
                self.assertTrue(
                    check_substructure_match(
                        _gen(smiles), _ref(), "scaffold_elaboration",
                        fixed_atom_indices=[],
                    )
                )

    def test_the_mode_is_not_consulted_when_the_selection_is_given(self):
        # The selection replaces the whole per-mode chain, so even a mode that would
        # raise (unknown) or need a query (substructure_inpainting without one) is fine.
        for mode in ("scaffold_hopping", "linker_inpainting", "substructure_inpainting"):
            with self.subTest(mode=mode):
                self.assertTrue(
                    check_substructure_match(
                        _gen(SATURATED_RING), _ref(), mode,
                        fixed_atom_indices=ACID_ARM_ATOMS,
                    )
                )


class AtomNumberingTests(unittest.TestCase):
    """The indices are on the reference's own numbering, and that is checked."""

    def test_an_index_past_the_reference_is_refused(self):
        # The reference the filter matches against is the ligand after remove_hs. A
        # selection made with hydrogens included runs past its last index; dropping
        # those quietly would fix a different set of atoms and look like the 0% bug.
        with self.assertRaises(ValueError) as caught:
            check_substructure_match(
                _gen(SATURATED_RING),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=[6, 7, 8, 9, 17],
            )
        self.assertIn("numbering", str(caught.exception))

    def test_a_negative_index_is_refused(self):
        with self.assertRaises(ValueError):
            check_substructure_match(
                _gen(SATURATED_RING),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=[-1, 6],
            )

    def test_removing_hs_keeps_the_heavy_atom_order(self):
        # Why the worker may hand the interpolant's indices straight to the filter: the
        # reference it matches against went through Chem.RemoveHs, which renumbers but
        # does not reorder the heavy atoms.
        with_hs = Chem.AddHs(_ref())
        no_hs = Chem.RemoveHs(with_hs)
        self.assertEqual(
            [a.GetSymbol() for a in _ref().GetAtoms()],
            [a.GetSymbol() for a in no_hs.GetAtoms()],
        )
        self.assertEqual(_ref().GetNumAtoms(), no_hs.GetNumAtoms())


class AutoMaskUnchangedTests(unittest.TestCase):
    """With no selection the per-mode extraction must behave exactly as before."""

    def test_scaffold_elaboration_still_demands_the_ring(self):
        ref = _ref()
        self.assertTrue(check_substructure_match(_gen(RING_KEPT), ref, "scaffold_elaboration"))
        self.assertFalse(
            check_substructure_match(_gen(SATURATED_RING), ref, "scaffold_elaboration")
        )
        self.assertFalse(check_substructure_match(_gen(NEITHER), ref, "scaffold_elaboration"))

    def test_passing_none_is_the_same_as_not_passing_it(self):
        # Outcome includes raising: linker_inpainting finds no linker in this reference
        # and must still raise with the argument defaulted.
        def outcome(smiles, mode, **kwargs):
            # fragment_inpainting's auto mask picks a fragment with random.choice
            # (interpolate.py extract_fragments), so both calls must start from the
            # same RNG state for the comparison to mean anything.
            random.seed(0)
            try:
                return check_substructure_match(_gen(smiles), _ref(), mode, **kwargs)
            except Exception as exc:  # noqa: BLE001 -- the type is the outcome
                return type(exc).__name__

        for mode in (
            "scaffold_hopping",
            "scaffold_elaboration",
            "linker_inpainting",
            "core_growing",
            "fragment_inpainting",
            "fragment_growing",
        ):
            for smiles in (RING_KEPT, SATURATED_RING, NEITHER):
                with self.subTest(mode=mode, smiles=smiles):
                    self.assertEqual(
                        outcome(smiles, mode),
                        outcome(smiles, mode, fixed_atom_indices=None),
                    )

    def test_substructure_inpainting_still_needs_its_query(self):
        with self.assertRaises(ValueError):
            check_substructure_match(
                _gen(RING_KEPT), _ref(), "substructure_inpainting"
            )

    def test_an_unknown_mode_still_raises(self):
        with self.assertRaises(ValueError):
            check_substructure_match(_gen(RING_KEPT), _ref(), "no_such_mode")


class FilterSubstructurePassthroughTests(unittest.TestCase):
    """``filter_substructure`` forwards the selection to every molecule it checks."""

    def test_the_selection_decides_which_molecules_survive(self):
        gens = [_gen(SATURATED_RING), _gen(RING_KEPT), _gen(NEITHER)]
        refs = [_ref()] * 3
        kept = filter_substructure(
            gens,
            refs,
            inpainting_mode="scaffold_elaboration",
            fixed_atom_indices=ACID_ARM_ATOMS,
        )
        self.assertEqual(
            [Chem.MolToSmiles(m) for m in kept],
            [Chem.MolToSmiles(_gen(SATURATED_RING)), Chem.MolToSmiles(_gen(RING_KEPT))],
        )

    def test_without_the_selection_the_auto_mask_still_decides(self):
        gens = [_gen(SATURATED_RING), _gen(RING_KEPT), _gen(NEITHER)]
        refs = [_ref()] * 3
        kept = filter_substructure(
            gens, refs, inpainting_mode="scaffold_elaboration"
        )
        self.assertEqual(
            [Chem.MolToSmiles(m) for m in kept],
            [Chem.MolToSmiles(_gen(RING_KEPT))],
        )


class ExpectedMaskShapeTests(unittest.TestCase):
    """The mask built from the selection is a plain boolean mask over the reference."""

    def test_duplicate_and_unsorted_indices_are_tolerated(self):
        self.assertTrue(
            check_substructure_match(
                _gen(SATURATED_RING),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=[9, 6, 7, 6, 8],
            )
        )

    def test_a_tensor_of_indices_works_too(self):
        self.assertTrue(
            check_substructure_match(
                _gen(SATURATED_RING),
                _ref(),
                "scaffold_elaboration",
                fixed_atom_indices=torch.tensor(ACID_ARM_ATOMS),
            )
        )


if __name__ == "__main__":
    unittest.main()
