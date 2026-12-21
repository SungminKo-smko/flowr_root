"""Pin the lockstep pairing between generated molecules and their references.

``_run_flowr_generation`` builds ``ref_ligs_batch`` index-aligned with the batch as
generated, then runs ``gen_ligs_batch`` through two ``smolRD.sanitize_list`` passes that
DROP molecules and renumber the survivors. ``worker._sanitize_keeping_refs`` carries the
references through those same passes, so the list handed to ``filter_substructure`` is
still row-for-row the references the survivors came from, rather than a prefix.

Two things make that worth a test:

* ``sanitize_list`` has an inconsistent return contract -- normally a
  ``(mols, refs)`` pair, but a bare ``[]`` at two early returns
  (``flowr/util/rdkit.py:1048`` and ``:1098``) when nothing survives. An all-invalid
  batch is a normal state for the sampling loop, so the naive unpack raises there.
* alignment is only preserved because ``sanitize_list`` drops in place without
  reordering, and because ``check_substructure_match`` is topological
  (``HasSubstructMatch``, ``flowr/gen/utils.py:422``) and never reads a conformer.

Both are checked below against the real ``sanitize_list``.
"""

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


# Row j's reference has j + 6 heavy atoms, so the reference a survivor ends up next to
# identifies the row it came from.
_REF_SMILES = [
    "CCCCCC",  # row 0, 6 atoms
    "CCCCCCC",  # row 1, 7 atoms
    "CCCCCCCC",  # row 2, 8 atoms
    "CCCCCCCCC",  # row 3, 9 atoms
    "CCCCCCCCCC",  # row 4, 10 atoms
]

# Row 1 is dropped by the validity pass (disconnected), row 3 by the uniqueness pass
# (a repeat of row 0), so rows 0, 2 and 4 survive and the survivors are renumbered.
_GEN_SMILES = [
    "Cc1ccccc1",  # row 0
    "CCO.CCO",  # row 1 -> dropped, not connected
    "CCCC",  # row 2
    "Cc1ccccc1",  # row 3 -> dropped, duplicate of row 0
    "CCN",  # row 4
]

_SURVIVING_ROWS = (0, 2, 4)


def _mols(smiles_list):
    from rdkit import Chem

    return [Chem.MolFromSmiles(smi) for smi in smiles_list]


@unittest.skipIf(worker is None, "flowr_vis worker not importable (needs --extra vis)")
class TestRefPairingSurvivesTheFilters(unittest.TestCase):
    """The pairing the substructure filter relies on, end to end over both passes."""

    def _run_both_passes(self, gen_mols, ref_mols):
        """The exact pair of calls `_run_flowr_generation` makes."""
        gen_mols, ref_mols = worker._sanitize_keeping_refs(
            gen_mols, ref_mols, filter_uniqueness=False, sanitize=True
        )
        return worker._sanitize_keeping_refs(
            gen_mols, ref_mols, filter_uniqueness=True, sanitize=False
        )

    def test_each_survivor_keeps_its_own_reference(self):
        from rdkit import Chem

        gen, refs = self._run_both_passes(_mols(_GEN_SMILES), _mols(_REF_SMILES))
        expected_gen = _mols([_GEN_SMILES[i] for i in _SURVIVING_ROWS])

        self.assertEqual(
            [Chem.MolToSmiles(m) for m in gen],
            [Chem.MolToSmiles(m) for m in expected_gen],
        )
        self.assertEqual(
            [m.GetNumAtoms() for m in refs],
            [i + 6 for i in _SURVIVING_ROWS],
            "A survivor is sitting next to another row's reference: the validity and "
            "uniqueness passes renumbered the generated molecules without taking the "
            "references with them.",
        )
        self.assertEqual(len(gen), len(refs))

    def test_a_prefix_of_the_references_would_mispair_this_batch(self):
        """Guard the guard: the data above must actually discriminate."""
        gen, refs = self._run_both_passes(_mols(_GEN_SMILES), _mols(_REF_SMILES))
        prefix = _mols(_REF_SMILES)[: len(gen)]

        self.assertNotEqual(
            [m.GetNumAtoms() for m in prefix],
            [m.GetNumAtoms() for m in refs],
            "This fixture no longer distinguishes lockstep pairing from prefix "
            "pairing, so the test above proves nothing.",
        )

    def test_an_all_dropped_batch_yields_an_empty_pair(self):
        """`sanitize_list` returns a bare `[]` here, not a pair -- see module docstring.

        The sampling loop tolerates an empty batch and keeps going, so this state is
        reachable; without the guard in `_sanitize_keeping_refs` it is a ValueError.
        """
        import flowr.util.rdkit as smolRD

        all_invalid = ["CCO.CCO", "CC.CC", "c1ccccc1.O"]

        raw = smolRD.sanitize_list(
            _mols(all_invalid),
            ref_mols=_mols(_REF_SMILES[: len(all_invalid)]),
            filter_uniqueness=False,
            sanitize=True,
        )
        self.assertEqual(
            raw,
            [],
            "sanitize_list no longer short-circuits with a bare `[]` when everything "
            "is dropped; re-check the unpack guard in `_sanitize_keeping_refs`.",
        )
        with self.assertRaises(ValueError):
            _gen, _refs = raw  # the naive unpack, for the record

        gen, refs = self._run_both_passes(
            _mols(all_invalid), _mols(_REF_SMILES[: len(all_invalid)])
        )
        self.assertEqual(gen, [])
        self.assertEqual(refs, [])

    def test_references_stay_absent_when_substructure_filtering_is_off(self):
        """`ref_ligs_batch` is None in the common case; that path must not change."""
        from rdkit import Chem

        import flowr.util.rdkit as smolRD

        gen, refs = self._run_both_passes(_mols(_GEN_SMILES), None)
        self.assertIsNone(refs)

        expected = smolRD.sanitize_list(
            _mols(_GEN_SMILES), filter_uniqueness=False, sanitize=True
        )
        expected = smolRD.sanitize_list(
            expected, filter_uniqueness=True, sanitize=False
        )
        self.assertEqual(
            [Chem.MolToSmiles(m) for m in gen],
            [Chem.MolToSmiles(m) for m in expected],
        )

    def test_all_dropped_without_references_keeps_the_bare_list(self):
        gen, refs = self._run_both_passes(_mols(["CCO.CCO", "CC.CC"]), None)
        self.assertEqual(gen, [])
        self.assertIsNone(refs)


class TestSanitizeListOnlyDrops(unittest.TestCase):
    """The property the lockstep carry depends on: drop in place, never reorder."""

    @staticmethod
    def _mols():
        return _mols(
            [
                "c1ccccc1",  # benzene
                "CCO.CCO",  # disconnected -> dropped by `connected`
                "CCCC",  # butane
                "c1ccccc1",  # duplicate of benzene
            ]
        )

    def test_validity_pass_keeps_order_and_only_drops(self):
        from rdkit import Chem

        import flowr.util.rdkit as smolRD

        mols = self._mols()
        kept = smolRD.sanitize_list(mols, filter_uniqueness=False, sanitize=True)
        self.assertEqual(
            [Chem.MolToSmiles(m) for m in kept],
            ["c1ccccc1", "CCCC", "c1ccccc1"],
            "sanitize_list must drop in place without reordering the survivors.",
        )

    def test_uniqueness_pass_keeps_the_first_occurrence_in_order(self):
        from rdkit import Chem

        import flowr.util.rdkit as smolRD

        mols = self._mols()
        kept = smolRD.sanitize_list(mols, filter_uniqueness=False, sanitize=True)
        kept = smolRD.sanitize_list(kept, filter_uniqueness=True, sanitize=False)
        self.assertEqual(
            [Chem.MolToSmiles(m) for m in kept],
            ["c1ccccc1", "CCCC"],
            "The uniqueness pass must keep the first occurrence and preserve order.",
        )


class TestSubstructureMatchIgnoresGeometry(unittest.TestCase):
    """The reference's pose never decides a match.

    The filter carves the reference by atom index and calls ``HasSubstructMatch``
    (``flowr/gen/utils.py:422``), so "same molecule, different coordinates" is inert and
    only atom ORDERING or identity could change a verdict. The ``original_ref_mol``
    fallback in ``_run_flowr_generation``, which replicates one reference to the
    survivors' length, leans on this.
    """

    @staticmethod
    def _with_conformer(smiles, offset):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        AllChem.Compute2DCoords(mol)
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (pos.x + offset, pos.y + offset, pos.z + offset))
        return mol

    def test_two_poses_of_the_same_reference_give_the_same_verdict(self):
        from flowr.gen.utils import check_substructure_match

        here = self._with_conformer("c1ccccc1", 0.0)
        far_away = self._with_conformer("c1ccccc1", 25.0)

        import numpy as np

        self.assertGreater(
            float(
                np.abs(
                    here.GetConformer().GetPositions()
                    - far_away.GetConformer().GetPositions()
                ).max()
            ),
            1.0,
            "the two references must actually differ in geometry",
        )

        for gen_smiles, expected in (("Cc1ccccc1", True), ("C1CCCCC1", False)):
            from rdkit import Chem

            gen = Chem.MolFromSmiles(gen_smiles)
            verdicts = {
                check_substructure_match(
                    gen, ref, "fragment_growing", fixed_atom_indices=None
                )
                for ref in (here, far_away)
            }
            self.assertEqual(
                verdicts,
                {expected},
                f"{gen_smiles}: the reference's pose changed the verdict, so the pose "
                "a reference carries would have to be paired exactly too.",
            )


if __name__ == "__main__":
    unittest.main()
