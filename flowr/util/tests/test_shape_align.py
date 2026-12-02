"""Contract for the RDKit shape overlay that stands in for the OpenEye ROCS functions.

`flowr/util/sampling/openeye.py` cannot be imported without a commercial licence, so
`shape_align.py` reimplements its two overlay entry points on `rdkit.Chem.rdShapeAlign`.
Pinned here are the parts a caller can rely on, as opposed to the scores themselves, which
are RDKit's and are deliberately NOT claimed to equal OpenEye's:

* the returned dict keys, which are what makes it a drop-in for the OpenEye version;
* that every list has one entry per input, `None` where alignment failed -- the OpenEye
  versions silently dropped failures from some lists but not others, so lengths there could
  disagree and a score could not be matched back to its molecule;
* that the query is left alone and the aligned molecule keeps its atom order, which is what
  makes the OpenEye versions' `cast_RDKit` coordinate remapping unnecessary here.

Molecules are built from SMILES with a fixed embedding seed rather than read from
`examples/`, so the test needs no data files.
"""

import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from flowr.util.sampling.shape_align import ROCS_color_overlap, ROCS_shape_overlap

SHAPE_KEYS = {
    "tanimoto_color_shape_overlap",
    "tanimoto_shape_overlap",
    "ROCS",
    "mol_aligned",
}
COLOR_KEYS = {"tanimoto_color_shape_overlap", "ROCS", "mol_aligned"}


def _embed(smiles: str, seed: int = 0xF100) -> Chem.Mol:
    """A molecule with one reproducible 3D conformer."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0, smiles
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


def _moved(mol: Chem.Mol, angle: float = 0.8, shift=(7.0, -3.0, 2.0)) -> Chem.Mol:
    """The same molecule, rigidly rotated about z and translated away."""
    rot = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i, pos in enumerate(mol.GetConformer().GetPositions() @ rot.T + np.asarray(shift)):
        conf.SetAtomPosition(i, Point3D(*pos))
    return out


def _rmsd(a: Chem.Mol, b: Chem.Mol) -> float:
    """Straight per-atom RMSD; both molecules share an atom order here."""
    delta = a.GetConformer().GetPositions() - b.GetConformer().GetPositions()
    return float(np.sqrt((delta**2).sum(axis=1).mean()))


class ReturnShapeTests(unittest.TestCase):
    def setUp(self):
        self.ref = _embed("c1ccccc1CCO")
        self.query = _moved(self.ref)

    def test_the_shape_variant_returns_the_openeye_key_set(self):
        self.assertEqual(SHAPE_KEYS, set(ROCS_shape_overlap([self.query], self.ref)))

    def test_the_color_variant_returns_the_openeye_key_set(self):
        self.assertEqual(COLOR_KEYS, set(ROCS_color_overlap([self.query], self.ref)))

    def test_every_list_has_one_entry_per_input(self):
        queries = [self.query, _moved(self.ref, angle=2.1)]
        for res in (
            ROCS_shape_overlap(queries, self.ref),
            ROCS_color_overlap(queries, self.ref),
        ):
            for key, values in res.items():
                self.assertEqual(len(queries), len(values), key)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.ref = _embed("c1ccccc1CCO")
        self.query = _moved(self.ref)

    def test_a_rigidly_moved_copy_is_brought_back_onto_the_reference(self):
        self.assertGreater(_rmsd(self.ref, self.query), 5.0)  # it really did move
        res = ROCS_shape_overlap([self.query], self.ref)
        self.assertAlmostEqual(1.0, res["tanimoto_shape_overlap"][0], places=2)
        self.assertLess(_rmsd(self.ref, res["mol_aligned"][0]), 0.1)

    def test_the_query_molecule_is_not_modified(self):
        before = self.query.GetConformer().GetPositions().copy()
        ROCS_shape_overlap([self.query], self.ref)
        after = self.query.GetConformer().GetPositions()
        self.assertTrue(np.allclose(before, after))

    def test_the_aligned_molecule_keeps_the_query_atom_order(self):
        aligned = ROCS_shape_overlap([self.query], self.ref)["mol_aligned"][0]
        self.assertEqual(
            [a.GetSymbol() for a in self.query.GetAtoms()],
            [a.GetSymbol() for a in aligned.GetAtoms()],
        )
        self.assertEqual(Chem.MolToSmiles(self.query), Chem.MolToSmiles(aligned))

    def test_a_different_molecule_scores_below_an_identical_one(self):
        other = _embed("c1ccccc1")  # benzene: same ring, no ethanol arm
        res = ROCS_shape_overlap([self.query, other], self.ref)
        self.assertLess(
            res["tanimoto_shape_overlap"][1], res["tanimoto_shape_overlap"][0]
        )


class ScoreCompositionTests(unittest.TestCase):
    def setUp(self):
        self.ref = _embed("c1ccccc1CCO")
        self.query = _moved(self.ref)

    def test_the_shape_variant_carries_no_color_term(self):
        # RDKit returns a color score of 0 when the optimiser weights shape only, so the
        # combo column collapses onto the shape column. Documented, not incidental.
        res = ROCS_shape_overlap([self.query], self.ref)
        self.assertEqual(
            res["tanimoto_shape_overlap"][0], res["tanimoto_color_shape_overlap"][0]
        )

    def test_the_color_variant_sums_both_terms_like_tanimoto_combo(self):
        # Shape and color are each a Tanimoto in [0, 1], so their sum lives in [0, 2] --
        # the range of OE's GetTanimotoCombo(). An identical molecule maxes both.
        res = ROCS_color_overlap([self.query], self.ref)
        combo = res["tanimoto_color_shape_overlap"][0]
        self.assertGreater(combo, 1.0)
        self.assertLessEqual(combo, 2.0 + 1e-6)

    def test_the_rocs_column_is_the_coordinate_only_score(self):
        from flowr.util.sampling.oe_utils import get_ROCS_mols

        res = ROCS_shape_overlap([self.query], self.ref)
        expected = float(get_ROCS_mols(self.ref, res["mol_aligned"][0]).item())
        self.assertAlmostEqual(expected, res["ROCS"][0], places=6)


class FailureTests(unittest.TestCase):
    def test_a_query_without_a_conformer_yields_none_without_dropping_it(self):
        ref = _embed("c1ccccc1CCO")
        flat = Chem.MolFromSmiles("CCO")  # parsed, never embedded
        self.assertEqual(0, flat.GetNumConformers())

        with self.assertLogs("flowr.util.sampling.shape_align", level="WARNING"):
            res = ROCS_shape_overlap([_moved(ref), flat], ref)

        for key, values in res.items():
            self.assertEqual(2, len(values), key)
            self.assertIsNone(values[1], key)
            self.assertIsNotNone(values[0], key)

    def test_a_reference_without_a_conformer_is_an_error_not_a_none_column(self):
        # A missing reference is not one bad molecule, it is a bad call: every score would
        # be None, so fail loudly instead.
        with self.assertRaises(ValueError):
            ROCS_shape_overlap([_embed("CCO")], Chem.MolFromSmiles("c1ccccc1CCO"))


if __name__ == "__main__":
    unittest.main()
