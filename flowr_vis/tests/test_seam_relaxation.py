"""The seam repair must move the new atoms, inside the pocket, and never the kept ones.

``_default_args`` turns ``final_inpaint`` on for the pocket path, which pins the kept
atoms back to their reference coordinates on the final corrector prediction too. That is
what makes the kept scaffold come back bit-identical -- and it is also what creates the
seam: the kept atoms sit in the reference frame while the new atoms are placed in the
model's own, so the bond bridging the two absorbs the mismatch. Measured on a paired A/B
run (GLUT3, scaffold elaboration, 16 kept atoms, 30 samples), 7 of 30 came back with a
kept<->new bond outside 1.1-1.8 A and PoseBusters' bond_lengths, bond_angles and
internal_steric_clash checks all got worse, while bonds inside the new part were
untouched.

``_relax_seam_around_fixed_atoms`` repairs that with an MMFF94s minimization in which
every kept heavy atom is an ``AddFixedPoint``. The first version of it built the force
field on the ligand alone, and that was wrong in a way no ligand-only test could see: the
intramolecular geometry came out perfect and the grown part folded into the protein wall
(ligand-protein minimum distance median 2.59 -> 1.52 A, 25 of 30 under 2.0 A, PoseBusters
validity 10/30 -> 1/30). The repair now minimizes the ligand inside a rigid pocket, with
``ignoreInterfragInteractions=False`` so the protein is actually in the energy: 0 of 91
seam bonds out of range, minimum distance median 2.62 A / worst 2.34 A, and PoseBusters
validity 27/29.

Because of that, the geometry tests here need a real pocket, and they build one -- from
the committed ``examples/ptp1b_protein.pdb`` and its reference ligand, with the protein's
own hydrogens stripped first so the exercised path is the one real uploads take
(``pocket_from_pdb(add_hydrogens=True)``, hydride protonation). There is deliberately no
stand-in pocket: a fake one would let every assertion below pass while proving nothing
about the thing that was actually broken. A machine that cannot even reach the fixture --
no committed example files -- skips those tests and says so. A fixture that *is* there and
still produces no pocket is a failure, not a skip: `_seam_pocket` returning None is itself
one of the bugs under test here (a `.cif` upload used to do exactly that), and letting it
skip would have turned this whole module green while the repair was dead.

The one property that must never bend is exact coordinate equality on the kept atoms: a
repair that nudges them, even by a float's worth, destroys the guarantee ``final_inpaint``
exists to give, and the damage is silent -- the molecule still looks fine. So the equality
here is tested with ``assertEqual`` on the raw doubles, not with a tolerance.

The two other properties pinned below are the halves of "better than nothing": something
must actually move (otherwise the helper is a no-op dressed up as a fix), and anything the
helper cannot trust -- no pocket, an out-of-range index, a molecule the force field will
not type -- must come back as the input object rather than as an exception thrown into the
generation loop.

``worker.py`` imports its siblings by bare name, so it is importable only with
``flowr_vis/`` on the path, and it needs the ``vis`` extra. Both are handled at import
time here, and the module is skipped rather than failed when the extra is absent.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import worker
except ImportError as exc:  # fastapi and friends live behind `uv sync --extra vis`
    worker = None
    _IMPORT_ERROR = str(exc)

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_PROTEIN = _EXAMPLES / "ptp1b_protein.pdb"
_LIGANDS = _EXAMPLES / "ptp1b_ligands.sdf"

# The pocket build is the slow part (~0.6 s), and the worker itself builds one per job, so
# the tests share one too.
_POCKET_CACHE: dict = {}


def _seam_molecule():
    """A benzene ring (kept) with a short chain hanging off it, pulled out of place.

    Stands in for a scaffold-elaboration result: atoms 0-5 are the aromatic core the
    generator pinned, 6-8 are the grown tail, and atom 8 is displaced far enough that the
    seam-side bond is plainly wrong. Hydrogens are stripped because that is what the
    worker's ``gen_ligs`` carry (``remove_hs`` is on for every released checkpoint).

    This one is free-floating, so it is only used by the tag tests and by the pass-through
    cases that never reach the force field. Anything that minimizes needs a molecule that
    sits in the pocket -- see ``_pocket_seam_molecule``.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    tail = mol.GetNumAtoms() - 1
    pos = conf.GetAtomPosition(tail)
    conf.SetAtomPosition(tail, Chem.rdGeometry.Point3D(pos.x + 1.4, pos.y, pos.z))
    return mol


# The aromatic core of `_seam_molecule`, which is the part a scaffold-elaboration run
# would hold fixed.
_KEPT = [0, 1, 2, 3, 4, 5]


def _reference_ligand():
    """The PTP1B reference ligand, hydrogen-free, in the protein's own frame."""
    supplier = Chem.SDMolSupplier(str(_LIGANDS), removeHs=False)
    return Chem.RemoveHs(supplier[0])


def _pocket_seam_molecule():
    """The reference ligand with its last three atoms treated as the grown part.

    A real seam needs a real site: this molecule is inside the pocket the tests build, so
    the minimization sees the protein terms that the ligand-only version of this repair
    was missing. The last atom is pushed 1.0 A off its bond so there is something for the
    force field to pull back, and the atoms before it are the kept scaffold.
    """
    mol = _reference_ligand()
    conf = mol.GetConformer()
    tail = mol.GetNumAtoms() - 1
    pos = conf.GetAtomPosition(tail)
    conf.SetAtomPosition(tail, Chem.rdGeometry.Point3D(pos.x + 1.0, pos.y, pos.z))
    return mol


def _pocket_kept_atoms(mol):
    return list(range(mol.GetNumAtoms() - 3))


def _build_pocket():
    """Build the shared pocket, or record why it could not be built.

    ``fatal`` separates "this machine cannot run the fixture" from "the fixture is here
    and the code under test broke it". Only the first may skip. Before that distinction
    existed, a regression that made `_seam_pocket` always return `None` -- exactly the
    `.cif` bug this file now covers -- turned every geometry test in this module green by
    skipping, which is the one outcome a safety-net test must never have.
    """
    _POCKET_CACHE["pocket"] = None
    _POCKET_CACHE["fatal"] = False
    if worker is None:
        _POCKET_CACHE["reason"] = "flowr_vis worker needs the `vis` extra"
        return
    if not _PROTEIN.is_file() or not _LIGANDS.is_file():
        _POCKET_CACHE["reason"] = (
            f"needs the committed example files {_PROTEIN} and {_LIGANDS}"
        )
        return
    work_dir = None
    try:
        import biotite.structure.io.pdb as pdb

        # The committed examples are already protonated, which is the one input hydride
        # refuses. Strip the hydrogens so the fixture exercises the protonation path a
        # real RCSB upload takes, rather than the fallback.
        work_dir = Path(tempfile.mkdtemp(prefix="flowr_seam_test_"))
        stripped = work_dir / "protein.pdb"
        pdb_in = pdb.PDBFile.read(str(_PROTEIN))
        structure = pdb.get_structure(pdb_in, model=1)
        structure = structure[structure.element != "H"]
        pdb_out = pdb.PDBFile()
        pdb.set_structure(pdb_out, structure)
        pdb_out.write(str(stripped))

        # `_seam_pocket` is given its own cache here; the module keeps the result.
        _POCKET_CACHE["pocket"] = worker._seam_pocket(
            {}, str(stripped), _reference_ligand()
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        _POCKET_CACHE["reason"] = f"could not prepare the protein fixture: {exc}"
        _POCKET_CACHE["fatal"] = True
        return
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
    if _POCKET_CACHE["pocket"] is None:
        # The example files are present and were converted fine, so this is not an
        # environment problem -- `_seam_pocket` itself refused the protein.
        _POCKET_CACHE["reason"] = (
            "the pocket could not be built from the example protein, which is here -- "
            "`_seam_pocket` returned None; see the worker log for the reason "
            "(if the prolif/MDAnalysis/hydride stack is genuinely missing, install it "
            "with `uv sync --extra cpu --extra dev`)"
        )
        _POCKET_CACHE["fatal"] = True


def _pocket_or_skip(case):
    if "pocket" not in _POCKET_CACHE:
        _build_pocket()
    pocket = _POCKET_CACHE["pocket"]
    if pocket is None:
        if _POCKET_CACHE.get("fatal"):
            case.fail(_POCKET_CACHE["reason"])
        case.skipTest(_POCKET_CACHE["reason"])
    return pocket


def _positions(mol):
    conf = mol.GetConformer()
    return [tuple(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class SeamRelaxationInPocketTests(unittest.TestCase):
    """The geometry half: needs the real pocket, skips with a reason without it."""

    def test_the_pinned_atoms_come_back_bit_identical(self):
        # Exact equality, not a tolerance: `final_inpaint` promises the kept scaffold is
        # the input's, byte for byte, and a repair that erodes that is not a repair.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        kept = _pocket_kept_atoms(mol)
        before = _positions(mol)
        relaxed = worker._relax_seam_around_fixed_atoms(mol, kept, pocket)
        after = _positions(relaxed)
        for idx in kept:
            self.assertEqual(before[idx], after[idx], f"pinned atom {idx} moved")

    def test_the_generated_atoms_actually_move(self):
        # The other half of the guarantee: if nothing moves, the helper is a no-op and the
        # seam is still broken. The tail atom was displaced by 1.0 A, so it has somewhere
        # to go.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        kept = _pocket_kept_atoms(mol)
        before = _positions(mol)
        relaxed = worker._relax_seam_around_fixed_atoms(mol, kept, pocket)
        after = _positions(relaxed)
        free = [i for i in range(mol.GetNumAtoms()) if i not in kept]
        self.assertTrue(
            any(before[i] != after[i] for i in free),
            "no generated atom moved, so the seam was not repaired",
        )

    def test_the_input_is_not_mutated_in_place(self):
        # Post-processing keeps `gen_ligs` and the PoseBusters pairing side by side, so
        # the helper has to hand back a new molecule rather than edit the caller's.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        before = _positions(mol)
        worker._relax_seam_around_fixed_atoms(mol, _pocket_kept_atoms(mol), pocket)
        self.assertEqual(before, _positions(mol))

    def test_the_result_carries_no_hydrogens(self):
        # The force field runs on an H-added copy, but everything downstream (properties,
        # PoseBusters, the SDF the UI gets) expects what `gen_ligs` carried: heavy atoms
        # only, in the input's numbering.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        relaxed = worker._relax_seam_around_fixed_atoms(
            mol, _pocket_kept_atoms(mol), pocket
        )
        self.assertEqual(mol.GetNumAtoms(), relaxed.GetNumAtoms())
        self.assertEqual(
            [a.GetAtomicNum() for a in mol.GetAtoms()],
            [a.GetAtomicNum() for a in relaxed.GetAtoms()],
        )
        self.assertEqual(
            0, sum(1 for a in relaxed.GetAtoms() if a.GetAtomicNum() == 1)
        )

    def test_coordinates_off_the_sdf_grid_are_still_repaired(self):
        # `gen_ligs` carry raw model output, not coordinates that have been through an
        # SDF. The force field is reached via `ligand_from_mol`, which round-trips through
        # one, and an SDF coordinate block is fixed at four decimals -- so every heavy atom
        # comes back rounded by up to 5e-5 A. Against the exact-equality guard that is
        # fatal: before the helper restored the input's own doubles, a molecule off the
        # 4-decimal grid was rejected with "a pinned atom moved (max 4.85e-05 A)" having
        # moved nothing, i.e. the repair silently did nothing for every real molecule. The
        # example ligand is read from an SDF and so is already on the grid, which is
        # exactly why this test pushes it off.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(
                i,
                Chem.rdGeometry.Point3D(
                    p.x + 1.234567e-4, p.y - 7.654321e-5, p.z + 3.21e-5
                ),
            )
        kept = _pocket_kept_atoms(mol)
        before = _positions(mol)
        relaxed = worker._relax_seam_around_fixed_atoms(mol, kept, pocket)
        self.assertIsNot(mol, relaxed, "the repair was discarded over SDF rounding")
        after = _positions(relaxed)
        for idx in kept:
            self.assertEqual(before[idx], after[idx], f"pinned atom {idx} moved")

    def test_an_out_of_range_index_returns_the_input_unchanged(self):
        # A mask that does not match the molecule would otherwise pin whichever atoms sit
        # at those positions -- the wrong ones. Skipping is the only safe answer, and it
        # must not raise: this runs inside the generation loop.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        relaxed = worker._relax_seam_around_fixed_atoms(
            mol, [0, 1, mol.GetNumAtoms()], pocket
        )
        self.assertIs(mol, relaxed)

    def test_a_molecule_the_force_field_cannot_type_returns_the_input_unchanged(self):
        # MMFF94s has no parameters for every element; the helper must fall back rather
        # than propagate the failure. A bare uranium atom is reliably untypeable.
        pocket = _pocket_or_skip(self)
        mol = Chem.MolFromSmiles("[U]CCO", sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(i) * 1.5, 0.0, 0.0))
        mol.AddConformer(conf)
        relaxed = worker._relax_seam_around_fixed_atoms(mol, [0], pocket)
        self.assertIs(mol, relaxed)

    def test_a_molecule_with_no_conformer_returns_the_input_unchanged(self):
        pocket = _pocket_or_skip(self)
        mol = Chem.MolFromSmiles("c1ccccc1CCO")
        self.assertIs(mol, worker._relax_seam_around_fixed_atoms(mol, _KEPT, pocket))

    def test_no_kept_atoms_is_a_no_op(self):
        # De novo and anything else without a pinned part has no seam.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        self.assertIs(mol, worker._relax_seam_around_fixed_atoms(mol, [], pocket))

    def test_an_all_pinned_molecule_is_a_no_op(self):
        # Nothing is free to move, so minimizing would only burn time.
        pocket = _pocket_or_skip(self)
        mol = _pocket_seam_molecule()
        everything = list(range(mol.GetNumAtoms()))
        self.assertIs(mol, worker._relax_seam_around_fixed_atoms(mol, everything, pocket))

    def test_the_prolif_round_trip_leaves_the_heavy_atom_numbering_alone(self):
        # The helper builds the force field on `ligand_from_mol(..., add_hydrogens=True)`
        # -- an SDF round trip plus `Chem.AddHs` -- but pins and reads back by the
        # *input's* indices. That is only sound while both of those append rather than
        # reorder. The helper checks it per molecule and bails if it ever stops holding;
        # this pins the assumption itself, so a regression shows up as a failure here and
        # not as a silently skipped repair.
        _pocket_or_skip(self)  # same optional stack
        from flowr.util.functional import ligand_from_mol

        mol = _pocket_seam_molecule()
        lig = ligand_from_mol(mol, add_hydrogens=True)
        self.assertIsNotNone(lig)
        self.assertGreater(lig.GetNumAtoms(), mol.GetNumAtoms())
        self.assertEqual(
            [a.GetAtomicNum() for a in mol.GetAtoms()],
            [
                lig.GetAtomWithIdx(i).GetAtomicNum()
                for i in range(mol.GetNumAtoms())
            ],
        )


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class SeamRelaxationWithoutAPocketTests(unittest.TestCase):
    """Everything that must hold before, or without, a pocket -- no optional stack."""

    def test_no_pocket_means_no_repair(self):
        # A pocket that could not be built is the one case where doing nothing is the
        # whole answer: relaxing the ligand on its own is what drove PoseBusters validity
        # to 1/30, so it is not a fallback.
        mol = _seam_molecule()
        self.assertIs(mol, worker._relax_seam_around_fixed_atoms(mol, _KEPT, None))

    def test_none_passes_straight_through(self):
        # `_generate_mols` yields None for a molecule it could not build.
        self.assertIsNone(worker._relax_seam_around_fixed_atoms(None, _KEPT, None))

    def test_a_missing_protein_disables_the_repair_once(self):
        # A failed build is cached like a successful one, so a job with a protein the
        # pocket builder cannot use pays for the attempt once rather than once per
        # molecule.
        cache: dict = {}
        self.assertIsNone(
            worker._seam_pocket(cache, "/nonexistent/protein.pdb", _seam_molecule())
        )
        self.assertIn("pocket", cache)
        # A second call does not retry -- not even with a protein that would work.
        self.assertIsNone(worker._seam_pocket(cache, str(_PROTEIN), _seam_molecule()))

    def test_no_protein_path_disables_the_repair(self):
        # LBDD jobs and anything else without an upload: there is nothing to build from.
        self.assertIsNone(worker._seam_pocket({}, None, _seam_molecule()))

    def test_the_iteration_budget_is_a_named_constant(self):
        # 50 was measured (identical geometry to 200 at 2.4x the speed); it is named so
        # raising it is a one-line change rather than a hunt through the helper.
        self.assertEqual(50, worker._SEAM_RELAX_MAX_ITS)


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class SeamFixedAtomTagTests(unittest.TestCase):
    """The kept set has to survive the filters between decode and post-processing.

    The relaxation runs in post-processing, after the substructure, property and
    diversity filters have had their say, but the mask that says which atoms were pinned
    only exists per batch. Those filters all *select* -- they return the same ``Chem.Mol``
    objects -- so the mask is written onto each molecule as a property at decode time and
    read back later. These tests pin the round trip and the shape assumptions, which is
    all a model-free test can reach.
    """

    def test_the_mask_round_trips_through_a_molecule_property(self):
        import torch

        mols = [_seam_molecule(), _seam_molecule()]
        mask = torch.zeros((2, mols[0].GetNumAtoms()), dtype=torch.long)
        mask[0, _KEPT] = 1
        mask[1, [0, 1]] = 1
        worker._tag_seam_fixed_atoms(mols, mask)
        self.assertEqual(_KEPT, worker._seam_fixed_atoms(mols[0]))
        self.assertEqual([0, 1], worker._seam_fixed_atoms(mols[1]))

    def test_an_untagged_molecule_reads_back_as_none(self):
        self.assertIsNone(worker._seam_fixed_atoms(_seam_molecule()))

    def test_a_de_novo_batch_carries_no_mask_and_tags_nothing(self):
        # `PocketComplexBatch.fragment_mask` returns `[]`, not a tensor, when no system
        # carries one. Tagging must not choke on that.
        mols = [_seam_molecule()]
        worker._tag_seam_fixed_atoms(mols, [])
        self.assertIsNone(worker._seam_fixed_atoms(mols[0]))
        worker._tag_seam_fixed_atoms(mols, None)
        self.assertIsNone(worker._seam_fixed_atoms(mols[0]))

    def test_a_none_molecule_in_the_batch_is_skipped(self):
        import torch

        mols = [None, _seam_molecule()]
        mask = torch.zeros((2, mols[1].GetNumAtoms()), dtype=torch.long)
        mask[1, _KEPT] = 1
        worker._tag_seam_fixed_atoms(mols, mask)
        self.assertEqual(_KEPT, worker._seam_fixed_atoms(mols[1]))

    def test_a_molecule_the_noatom_removal_renumbered_is_not_tagged(self):
        # `MolBuilder._remove_virtual_atoms` deletes every atom whose argmax is NOATOM and
        # compacts the survivors (`coords = coords[real_mask]`). In the interleaved modes
        # (scaffold hopping/elaboration, linker, substructure) one NOATOM decoded before a
        # kept atom shifts every later kept index down by one; the indices stay in range,
        # so nothing downstream notices and the repair pins -- and reports as "unchanged"
        # -- the wrong atoms. The mask row's own length cannot reveal that (it is padded
        # to the batch maximum and its sum is the kept count), so the ligand length comes
        # from `prior["lig_mask"]`, whose row sum is what `_extract_mols` sliced.
        import torch

        intact = _seam_molecule()
        n_lig = intact.GetNumAtoms()
        # Second molecule: one atom fewer, exactly as a dropped NOATOM leaves it.
        shortened = Chem.RWMol(_seam_molecule())
        shortened.RemoveAtom(n_lig - 1)
        shortened = shortened.GetMol()
        self.assertEqual(n_lig - 1, shortened.GetNumAtoms())

        mols = [intact, shortened]
        fragment_mask = torch.zeros((2, n_lig), dtype=torch.long)
        fragment_mask[0, _KEPT] = 1
        fragment_mask[1, _KEPT] = 1
        # A 40-residue pocket in front of the ligand, as the complex-length mask carries
        # it: the row sum, not the row width, is the ligand length.
        lig_mask = torch.zeros((2, 40 + n_lig), dtype=torch.long)
        lig_mask[:, 40:] = 1

        worker._tag_seam_fixed_atoms(mols, fragment_mask, lig_mask)
        self.assertEqual(
            _KEPT,
            worker._seam_fixed_atoms(intact),
            "the molecule that still matches its mask must be tagged",
        )
        self.assertIsNone(
            worker._seam_fixed_atoms(shortened),
            "a renumbered molecule must not be tagged -- in-range but misaligned "
            "indices pin the wrong atoms silently",
        )

    def test_the_length_guard_logs_once_for_the_batch(self):
        # Once per batch, not once per molecule: a batch where the model emits a NOATOM
        # usually emits several, and the worker log is the only place the user sees this.
        import torch

        mols = []
        for _ in range(3):
            rw = Chem.RWMol(_seam_molecule())
            rw.RemoveAtom(rw.GetNumAtoms() - 1)
            mols.append(rw.GetMol())
        n_lig = _seam_molecule().GetNumAtoms()
        fragment_mask = torch.zeros((3, n_lig), dtype=torch.long)
        fragment_mask[:, _KEPT] = 1
        lig_mask = torch.ones((3, n_lig), dtype=torch.long)

        with self.assertLogs(worker.logger, level="WARNING") as captured:
            worker._tag_seam_fixed_atoms(mols, fragment_mask, lig_mask)
        self.assertEqual(1, len(captured.records))
        self.assertTrue(all(worker._seam_fixed_atoms(m) is None for m in mols))


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class SeamRepairGateTests(unittest.TestCase):
    """The repair must run exactly where the pin happens -- no wider.

    ``fm_pocket._generate`` pins the final corrector prediction only when
    ``final_inpaint and self.inpainting_mode and self.inpainting_mode_inf == "fragment"``.
    The worker's gate used to be ``final_inpaint and get_conditional_mode(args) is not
    None``, which is two modes wider: ``fragment_inpainting`` and
    ``interaction_conditional`` are conditional modes that ``_mode_inf_map`` does not map
    to ``"fragment"``, so nothing is pinned, there is no seam, and the repair was pinning
    the model's own prediction -- about a second per molecule to "repair" nothing, and a
    ``pinned atoms unchanged`` figure that measured nothing.
    """

    @staticmethod
    def _model(gen_mode):
        """A stand-in carrying what `_run_flowr_generation` sets on the real model."""
        import types

        # Same table as `_run_flowr_generation`'s `_mode_inf_map`, read off the worker so
        # this test cannot disagree with it.
        mode_inf = _mode_inf_map_from_worker().get(gen_mode)
        return types.SimpleNamespace(
            inpainting_mode=True, inpainting_mode_inf=mode_inf
        )

    def test_the_six_pinned_modes_are_repaired(self):
        import types

        args = types.SimpleNamespace(final_inpaint=True)
        for mode in (
            "scaffold_hopping",
            "scaffold_elaboration",
            "linker_inpainting",
            "core_growing",
            "fragment_growing",
            "substructure_inpainting",
        ):
            with self.subTest(mode=mode):
                self.assertTrue(worker._seam_repair_applies(args, self._model(mode)))

    def test_the_two_unpinned_conditional_modes_are_not_repaired(self):
        # Both are returned by `gen_util.get_conditional_mode`, so the old
        # `inpainting_mode is not None` gate let them through.
        import types

        from flowr.gen import utils as gen_util

        args = types.SimpleNamespace(final_inpaint=True)
        for mode in ("fragment_inpainting", "interaction_conditional"):
            with self.subTest(mode=mode):
                # The mode really is one `get_conditional_mode` can return, i.e. the old
                # gate really did reach it.
                self.assertEqual(
                    mode,
                    gen_util.get_conditional_mode(
                        types.SimpleNamespace(**{mode: True})
                    ),
                )
                self.assertFalse(worker._seam_repair_applies(args, self._model(mode)))

    def test_the_pin_being_off_means_no_repair(self):
        import types

        args = types.SimpleNamespace(final_inpaint=False)
        self.assertFalse(
            worker._seam_repair_applies(args, self._model("scaffold_hopping"))
        )

    def test_de_novo_means_no_repair(self):
        import types

        args = types.SimpleNamespace(final_inpaint=True)
        model = types.SimpleNamespace(inpainting_mode=False, inpainting_mode_inf=None)
        self.assertFalse(worker._seam_repair_applies(args, model))

    def test_the_generation_loop_uses_this_predicate(self):
        # The gate itself is one line inside `_run_flowr_generation`, so this is what
        # keeps the tested predicate and the real gate the same thing.
        import inspect
        import re

        source = inspect.getsource(worker._run_flowr_generation)
        match = re.search(r"^\s*_relax_seam = (.+)$", source, re.MULTILINE)
        self.assertIsNotNone(match, "no `_relax_seam` assignment in the generation loop")
        self.assertIn("_seam_repair_applies", match.group(1))


def _mode_inf_map_from_worker():
    """`_run_flowr_generation`'s own `_mode_inf_map`, read out of its source.

    The map is a local, so there is nothing to import. Parsing it keeps the gate test
    honest: if someone adds a seventh mode to the map, it is covered here automatically
    rather than needing the list repeated for a fourth time.
    """
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(worker._run_flowr_generation)))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_mode_inf_map"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("no `_mode_inf_map` in `_run_flowr_generation`")


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class SeamPocketFromCifTests(unittest.TestCase):
    """An mmCIF upload must get the same pocket a PDB upload gets.

    The app accepts ``.pdb``, ``.cif`` and ``.mmcif`` and `server.py` stores the upload
    verbatim under its own extension, but `_seam_pocket` used to `shutil.copyfile` it to a
    file named ``protein.pdb``. mmCIF text under a ``.pdb`` name is not a PDB:
    ``Chem.MolFromPDBFile`` returns None, the outer handler caches that None, and the
    repair is off for the whole job behind a generic warning. Same protein: 713 atoms as
    ``.pdb``, nothing at all as ``.cif``.
    """

    def _protein_as(self, suffix):
        """The example protein, hydrogens stripped, written out as `suffix`."""
        import biotite.structure.io.pdb as pdb
        import biotite.structure.io.pdbx as pdbx

        if not _PROTEIN.is_file():
            self.skipTest(f"needs the committed example file {_PROTEIN}")
        work_dir = Path(tempfile.mkdtemp(prefix="flowr_seam_cif_test_"))
        self.addCleanup(shutil.rmtree, work_dir, True)
        pdb_in = pdb.PDBFile.read(str(_PROTEIN))
        structure = pdb.get_structure(pdb_in, model=1)
        structure = structure[structure.element != "H"]
        out = work_dir / f"protein{suffix}"
        if suffix == ".pdb":
            pdb_out = pdb.PDBFile()
            pdb.set_structure(pdb_out, structure)
            pdb_out.write(str(out))
        else:
            cif_out = pdbx.CIFFile()
            pdbx.set_structure(cif_out, structure)
            cif_out.write(str(out))
        return out

    def test_a_cif_upload_still_builds_a_pocket(self):
        if not _LIGANDS.is_file():
            self.skipTest(f"needs the committed example file {_LIGANDS}")
        from_pdb = worker._seam_pocket(
            {}, str(self._protein_as(".pdb")), _reference_ligand()
        )
        if from_pdb is None:
            self.fail(
                "the PDB control itself produced no pocket; see the worker log "
                "(the optional prolif/MDAnalysis/hydride stack may be missing)"
            )
        from_cif = worker._seam_pocket(
            {}, str(self._protein_as(".cif")), _reference_ligand()
        )
        self.assertIsNotNone(
            from_cif, "a .cif upload silently disabled the seam repair"
        )
        self.assertEqual(from_pdb.GetNumAtoms(), from_cif.GetNumAtoms())

    def test_an_mmcif_extension_is_converted_too(self):
        if not _LIGANDS.is_file():
            self.skipTest(f"needs the committed example file {_LIGANDS}")
        pocket = worker._seam_pocket(
            {}, str(self._protein_as(".mmcif")), _reference_ligand()
        )
        self.assertIsNotNone(pocket)
        self.assertGreater(pocket.GetNumAtoms(), 0)

    def test_unconvertible_cif_text_names_the_conversion_as_the_cause(self):
        # A failed conversion must still disable the repair quietly -- `_seam_pocket` is
        # called from the post-processing loop -- but the warning has to say *why*, which
        # the generic "could not build the pocket" never did.
        work_dir = Path(tempfile.mkdtemp(prefix="flowr_seam_cif_bad_"))
        self.addCleanup(shutil.rmtree, work_dir, True)
        bad = work_dir / "protein.cif"
        bad.write_text("this is not mmCIF at all\n")
        with self.assertLogs(worker.logger, level="WARNING") as captured:
            # The conversion is attempted before the ligand is read, so this needs no
            # example files at all.
            self.assertIsNone(worker._seam_pocket({}, str(bad), _seam_molecule()))
        self.assertTrue(
            any("mmCIF" in rec.getMessage() for rec in captured.records),
            f"the warning does not name CIF conversion: "
            f"{[r.getMessage() for r in captured.records]}",
        )


if __name__ == "__main__":
    unittest.main()
