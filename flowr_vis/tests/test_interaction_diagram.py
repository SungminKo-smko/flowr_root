"""2D interaction diagram without OpenEye: detection, layout, SVG safety, endpoint."""

import asyncio
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

_VIS_DIR = Path(__file__).resolve().parents[1]
_EXAMPLES = _VIS_DIR.parent / "examples"
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import interaction_diagram as diagram
    import prolif  # noqa: F401
    from rdkit import Chem
except ImportError:
    diagram = None

try:
    import server
except ImportError:  # needs the `vis` extra
    server = None


def _ligand(target, index=0):
    supplier = Chem.SDMolSupplier(
        str(_EXAMPLES / f"{target}_ligands.sdf"), removeHs=False
    )
    return supplier[index]


def _contacts(detection):
    return {
        (r.label, c.kind, c.donor)
        for r in detection.residues
        for c in r.contacts + r.hydrophobic
    }


CDK2_HINGE = {
    ("GLU81 A", "hbond", "ligand"),
    ("LEU83 A", "hbond", "ligand"),
    ("LEU83 A", "hbond", "residue"),
}


class _TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def rewrite(self, target, change):
        """Copy an example protein, passing each atom line through ``change``."""
        out = self.tmp / f"{target}.pdb"
        with open(_EXAMPLES / f"{target}_protein.pdb") as src, open(out, "w") as dst:
            for line in src:
                if line.startswith(("ATOM", "HETATM")):
                    line = change(line)
                elif line.startswith("END"):
                    continue  # so that tests can append atoms
                dst.write(line or "")
        return str(out)

    def without_hydrogens(self, target):
        # Charge columns are blanked too: crystal structures rarely have them.
        return self.rewrite(
            target, lambda x: None if x[76:78].strip() == "H" else x[:78] + "\n"
        )


@unittest.skipIf(diagram is None, "prolif / rdkit not installed")
class DetectionTest(_TempDirTest):
    def test_cdk2_hinge(self):
        found = diagram.detect_interactions(
            str(_EXAMPLES / "cdk2_protein.pdb"), _ligand("cdk2")
        )
        self.assertTrue(found.explicit_h)
        self.assertLessEqual(CDK2_HINGE, _contacts(found))

    def test_hinge_survives_missing_hydrogens(self):
        found = diagram.detect_interactions(
            self.without_hydrogens("cdk2"), _ligand("cdk2")
        )
        self.assertFalse(found.explicit_h)
        self.assertLessEqual(CDK2_HINGE, _contacts(found))
        tyk2 = diagram.detect_interactions(
            self.without_hydrogens("tyk2"), _ligand("tyk2")
        )
        self.assertIn(("VAL981 A", "hbond", "residue"), _contacts(tyk2))

    def test_ligand_without_hydrogens(self):
        found = diagram.detect_interactions(
            str(_EXAMPLES / "cdk2_protein.pdb"), Chem.RemoveHs(_ligand("cdk2"))
        )
        self.assertLessEqual(CDK2_HINGE, _contacts(found))

    def test_salt_bridges_with_and_without_hydrogens(self):
        expected = {
            "ptp1b": {"LYS120 A", "ARG221 A"},  # ligand acid, basic residues
            "bace": {"ASP93 A", "ASP289 A"},  # ligand amidine, acidic residues
        }
        for target, labels in expected.items():
            full = str(_EXAMPLES / f"{target}_protein.pdb")
            for path in (full, self.without_hydrogens(target)):
                with self.subTest(target=target, path=path):
                    found = diagram.detect_interactions(path, _ligand(target))
                    ionic = {r for r, kind, _ in _contacts(found) if kind == "ionic"}
                    self.assertEqual(ionic, labels)

    def to_cif(self, pdb_path):
        import biotite.structure.io.pdb as pdb
        import biotite.structure.io.pdbx as pdbx

        atoms = pdb.PDBFile.read(pdb_path).get_structure(
            model=1, altloc="all", extra_fields=["occupancy"]
        )
        cif = pdbx.CIFFile()
        pdbx.set_structure(cif, atoms)
        # biotite does not write alternate locations back.
        altlocs = [str(a).strip() or "." for a in atoms.altloc_id]
        cif.block["atom_site"]["label_alt_id"] = altlocs
        path = self.tmp / "protein.cif"
        cif.write(path)
        return str(path)

    def test_mmcif(self):
        path = self.to_cif(_EXAMPLES / "cdk2_protein.pdb")
        found = diagram.detect_interactions(path, _ligand("cdk2"))
        self.assertLessEqual(CDK2_HINGE, _contacts(found))

    def test_ligand_donors_that_can_turn(self):
        # AddHs alone points these hydrogens away from their partner.
        for target, index, label in (
            ("tyk2", 7, "TYR980 A"),  # hydroxyl
            ("ptp1b", 0, "GLN262 A"),  # secondary amine
        ):
            with self.subTest(target=target):
                path = str(_EXAMPLES / f"{target}_protein.pdb")
                bare = Chem.RemoveHs(_ligand(target, index))
                found = diagram.detect_interactions(path, bare)
                self.assertIn((label, "hbond", "ligand"), _contacts(found))
                self.assertTrue(self.hbond(found, label, "ligand").estimated)

    def test_hydrogens_from_the_file_are_kept(self):
        # Turn the hydroxyl hydrogen of the file away: the H-bond must go.
        from rdkit.Chem import rdMolTransforms

        ligand = _ligand("tyk2", 7)
        ((h, o, c, x),) = ligand.GetSubstructMatches(
            Chem.MolFromSmarts("[H]O[CX4;!$(C(O)O)]~[#6]"), maxMatches=1
        )
        path = str(_EXAMPLES / "tyk2_protein.pdb")
        wanted = ("TYR980 A", "hbond", "ligand")
        self.assertIn(wanted, _contacts(diagram.detect_interactions(path, ligand)))
        conformer = ligand.GetConformer()
        angle = rdMolTransforms.GetDihedralDeg(conformer, x, c, o, h)
        rdMolTransforms.SetDihedralDeg(conformer, x, c, o, h, angle + 180)
        found = diagram.detect_interactions(path, ligand)
        self.assertNotIn(wanted, _contacts(found))
        bonds = [c for x in found.residues for c in x.contacts if c.kind == "hbond"]
        self.assertFalse(any(c.estimated for c in bonds))

    def test_lone_ions_and_waters(self):
        ligand = _ligand("cdk2")
        x, y, z = ligand.GetConformer().GetPositions()[13] + np.array([0.0, 0.0, 2.9])
        for name, element, named in (
            *(("NH4", "N", True), (" OH", "O", True), ("  O", "O", True)),
            *(("SPC", "O", False), ("TP4", "O", False)),
        ):
            with self.subTest(name=name):
                path = self.without_hydrogens("cdk2")
                with open(path, "a") as handle:
                    handle.write(
                        f"HETATM 9999  {element:<3} {name} A 900    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}\n"
                    )
                found = diagram.detect_interactions(path, ligand)
                self.assertLessEqual(CDK2_HINGE, _contacts(found))
                label = [f"{name.strip()}900 A"] if named else []
                self.assertEqual(found.skipped, label)

    def test_prolif_failure_costs_one_residue_and_is_named(self):
        generate = prolif.Fingerprint.generate
        broken = []

        def flaky(self, lig, prot, residues=None, metadata=False):
            (residue,) = residues
            if prot[residue].resid.name == "PHE":
                broken.append(residue)
                raise ValueError("no nearby heavy atoms")
            return generate(self, lig, prot, residues=residues, metadata=metadata)

        with mock.patch.object(prolif.Fingerprint, "generate", flaky), self.assertLogs(
            diagram.logger, "WARNING"
        ):
            path = str(_EXAMPLES / "cdk2_protein.pdb")
            found = diagram.detect_interactions(path, _ligand("cdk2"))
            svg = diagram.render_interaction_diagram(path, _ligand("cdk2"))
        self.assertTrue(broken)
        self.assertLessEqual(CDK2_HINGE, _contacts(found))
        self.assertIn("PHE82 A", found.skipped)
        self.assertIn("Not analysed:", svg)

    def test_zinc_bound_sulfonamide_and_histidine(self):
        # HIS84 with a zinc on NE2, and methanesulfonamide nitrogen on that zinc.
        ring = {}

        def only_his84(line):
            if line[17:26] != "HIS A  84" or line[76:78].strip() == "H":
                return None
            ring[line[12:16].strip()] = np.array(
                [float(line[i : i + 8]) for i in (30, 38, 46)]
            )
            return line

        path = self.rewrite("cdk2", only_his84)
        out = ring["NE2"] - (ring["CD2"] + ring["CE1"]) / 2
        out /= np.linalg.norm(out)
        side = ring["CE1"] - ring["CD2"]
        side -= out * (side @ out)
        side /= np.linalg.norm(side)
        zinc = ring["NE2"] + 2.05 * out
        with open(path, "a") as handle:
            handle.write(
                "HETATM 9999 ZN    ZN A 301    {:8.3f}{:8.3f}{:8.3f}".format(*zinc)
                + "  1.00  0.00          ZN\n"
            )
        along = out * np.cos(np.radians(70)) + side * np.sin(np.radians(70))
        nitrogen = zinc + 1.95 * along
        for smiles in ("NS(C)(=O)=O", "[NH-]S(C)(=O)=O"):
            with self.subTest(smiles=smiles):
                ligand = Chem.MolFromSmiles(smiles)
                sulfur = nitrogen + 1.6 * along
                ortho = np.cross(along, [0.3, 0.5, 0.8])
                ortho /= np.linalg.norm(ortho)
                other = np.cross(along, ortho)
                turns = [np.radians(a) for a in (0, 120, 240)]
                tips = [
                    sulfur + 0.5 * along + 1.4 * (ortho * np.cos(t) + other * np.sin(t))
                    for t in turns
                ]
                conformer = Chem.Conformer(5)
                for i, xyz in enumerate([nitrogen, sulfur, *tips]):
                    conformer.SetAtomPosition(i, xyz.tolist())
                ligand.AddConformer(conformer)
                found = diagram.detect_interactions(path, ligand)
                metal = [r for r in found.residues if r.residue_class == "metal"]
                self.assertEqual(
                    [(c.kind, c.ligand_atoms) for c in metal[0].contacts],
                    [("metal", (0,))],
                )
                self.assertAlmostEqual(metal[0].contacts[0].distance, 1.95, 2)
                bonded = {r for r, kind, _ in _contacts(found) if kind == "hbond"}
                self.assertNotIn("HIS84 A", bonded)

        residues = diagram._read_protein(path)
        pocket, _ = diagram._build_pocket(
            residues, False, diagram._metal_sites(residues)
        )
        protonated = {
            a.GetPDBResidueInfo().GetName().strip()
            for a in pocket.GetAtoms()
            if a.GetSymbol() == "N" and diagram._has_h(a)
        }
        self.assertIn("ND1", protonated)
        self.assertNotIn("NE2", protonated)

    def test_alternate_location_by_occupancy(self):
        # LEU83: conformer A (10 %) is moved away, B (90 %) is the real one.
        def split(line):
            if line[17:26] != "LEU A  83":
                return line
            moved = f"{float(line[30:38]) + 3:8.3f}"
            return (
                f"{line[:16]}A{line[17:30]}{moved}{line[38:54]}  0.10{line[60:]}"
                f"{line[:16]}B{line[17:54]}  0.90{line[60:]}"
            )

        path = self.rewrite("cdk2", split)
        for source in (path, self.to_cif(path)):
            with self.subTest(source=source):
                found = diagram.detect_interactions(source, _ligand("cdk2"))
                self.assertLessEqual(CDK2_HINGE, _contacts(found))

    def test_alternate_location_is_one_choice_per_residue(self):
        def atom(name, altloc, res_name, x, occupancy):
            return (
                f"ATOM      1  {name:<3}{altloc}{res_name} A   5    {x:8.3f}"
                f"   0.000   0.000{occupancy:6.2f}  0.00           {name[0]}\n"
            )

        path = self.tmp / "alt.pdb"
        # B wins on average although A has the better CB; N is shared.
        path.write_text(
            atom("N", " ", "SER", 0, 1)
            + atom("CA", "A", "SER", 1, 0.3)
            + atom("CA", "B", "SER", 2, 0.7)
            + atom("CB", "A", "SER", 3, 0.55)
            + atom("CB", "B", "SER", 4, 0.45)
        )
        (residue,) = diagram._read_protein(str(path))
        self.assertEqual([a[2][0] for a in residue.atoms], [0, 2, 4])
        # Two residue types at one position.
        path.write_text(
            atom("CA", "A", "SER", 1, 0.4) + atom("CA", "B", "THR", 2, 0.6)
        )
        (residue,) = diagram._read_protein(str(path))
        self.assertEqual(residue.name, "THR")

    def hbond(self, found, label, donor):
        (contact,) = [
            c
            for r in found.residues
            for c in r.contacts
            if (r.label, c.kind, c.donor) == (label, "hbond", donor)
        ]
        return contact

    def formaldehyde(self, oxygen, outward):
        """C=O with its oxygen at ``oxygen``, pointing away along ``outward``."""
        ligand = Chem.MolFromSmiles("C=O")
        conformer = Chem.Conformer(2)
        conformer.SetAtomPosition(0, (oxygen + 1.22 * outward).tolist())
        conformer.SetAtomPosition(1, oxygen.tolist())
        ligand.AddConformer(conformer)
        return ligand

    def leucine(self):
        """A protein of LEU83 alone, with hydrogens, and its N, H and CA."""
        xyz = {}

        def keep(line):
            if line[17:26] != "LEU A  83":
                return None
            name = line[12:16].strip()
            xyz[name] = np.array([float(line[i : i + 8]) for i in (30, 38, 46)])
            return line

        return self.rewrite("cdk2", keep), xyz["N"], xyz["H"], xyz["CA"]

    def test_angle_limit_with_hydrogens_from_the_file(self):
        path, n, h, ca = self.leucine()
        unit = (h - n) / np.linalg.norm(h - n)
        side = (n - ca) - unit * ((n - ca) @ unit)
        side /= np.linalg.norm(side)
        for angle in (160, diagram.HBOND_MIN_ANGLE + 1, diagram.HBOND_MIN_ANGLE - 1):
            with self.subTest(angle=angle):
                turn = np.radians(180 - angle)
                way = unit * np.cos(turn) + side * np.sin(turn)
                found = diagram.detect_interactions(
                    path, self.formaldehyde(h + 2.0 * way, way)
                )
                if angle < diagram.HBOND_MIN_ANGLE:
                    self.assertNotIn(("LEU83 A", "hbond", "residue"), _contacts(found))
                else:
                    contact = self.hbond(found, "LEU83 A", "residue")
                    self.assertAlmostEqual(contact.angle, angle, 1)
                    self.assertFalse(contact.estimated)

    def arginine(self, angle):
        """ARG without hydrogens, and C=O 2.77 Å from NH2 at an in-plane ``angle``.

        This is ARG766 and progesterone O3 in 1A28: a short contact that is bent because
        the oxygen sits between the two N-H directions.
        """
        xyz = {}

        def keep(line):
            if line[17:26] != "ARG A 221" or line[76:78].strip() == "H":
                return None
            name = line[12:16].strip()
            xyz[name] = np.array([float(line[i : i + 8]) for i in (30, 38, 46)])
            return line[:78] + "\n"

        path = self.rewrite("ptp1b", keep)
        axis = xyz["NH2"] - xyz["CZ"]
        axis /= np.linalg.norm(axis)
        side = xyz["NH2"] - xyz["NH1"]
        side -= axis * (side @ axis)
        side /= np.linalg.norm(side)
        # The N-H away from NH1 is 60 degrees off the C-N axis; go back towards the axis
        # until D-H...A has the wanted value (law of sines in the triangle D, H, A).
        pair = np.radians(angle)
        at_acceptor = np.arcsin(np.sin(pair) * 1.0 / 2.77)
        turn = np.radians(60) - (np.pi - pair - at_acceptor)
        way = axis * np.cos(turn) + side * np.sin(turn)
        return path, self.formaldehyde(xyz["NH2"] + 2.77 * way, way)

    def test_bent_arginine_contact_without_hydrogens(self):
        found = diagram.detect_interactions(*self.arginine(118))
        contact = self.hbond(found, "ARG221 A", "residue")
        self.assertAlmostEqual(contact.distance, 2.77, 2)
        self.assertAlmostEqual(contact.angle, 118, delta=3)
        self.assertLess(contact.angle, 130)  # ProLIF's default would drop it
        self.assertTrue(contact.estimated)
        found = diagram.detect_interactions(*self.arginine(105))
        self.assertNotIn(("ARG221 A", "hbond", "residue"), _contacts(found))

    def test_phenol_hydrogen_stays_near_the_ring_plane(self):
        from rdkit.Chem import AllChem

        for smiles, flat in (("Oc1ccccc1", True), ("OC1CCCCC1", False)):
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            AllChem.EmbedMolecule(mol, randomSeed=1)
            mol = Chem.AddHs(Chem.RemoveHs(mol), addCoords=True)
            xyz, donor = mol.GetConformer().GetPositions(), mol.GetAtomWithIdx(0)
            (h,) = [n.GetIdx() for n in donor.GetNeighbors() if n.GetAtomicNum() == 1]
            normal = np.cross(xyz[2] - xyz[1], xyz[0] - xyz[1])
            side = np.cross(normal, xyz[0] - xyz[1])
            spread = []
            for (turned,) in diagram._turned_hydrogens(mol, donor, [h]):
                way = turned - xyz[0]
                up = way @ normal / np.linalg.norm(normal)
                spread.append(
                    np.degrees(np.arctan2(abs(up), abs(way @ side) / np.linalg.norm(side)))
                )
            with self.subTest(smiles=smiles):
                if flat:
                    self.assertAlmostEqual(max(spread), 30, delta=5)
                else:
                    self.assertGreater(max(spread), 80)

    def test_turning_donors_obey_the_same_limit(self):
        # Ammonium of the protein and hydroxyl of the ligand, without hydrogens.
        path, ligand = self.without_hydrogens("ptp1b"), _ligand("ptp1b")
        tyk2 = str(_EXAMPLES / "tyk2_protein.pdb"), Chem.RemoveHs(_ligand("tyk2", 7))
        for args, label, donor in (
            ((path, ligand), "LYS120 A", "residue"),
            (tyk2, "TYR980 A", "ligand"),
        ):
            with self.subTest(label=label):
                key = (label, "hbond", donor)
                bonds = [
                    c
                    for r in diagram.detect_interactions(*args).residues
                    for c in r.contacts
                    if (r.label, c.kind, c.donor) == key
                ]
                self.assertTrue(bonds)
                self.assertTrue(all(c.estimated for c in bonds))
                best = max(c.angle for c in bonds)
                with mock.patch.object(diagram, "HBOND_MIN_ANGLE", best + 0.1):
                    found = diagram.detect_interactions(*args)
                self.assertNotIn(key, _contacts(found))

    def test_errors_are_explained(self):
        empty = self.tmp / "empty.pdb"
        empty.write_text("REMARK nothing here\n")
        with self.assertRaisesRegex(diagram.DiagramError, "no readable atoms"):
            diagram.detect_interactions(str(empty), _ligand("cdk2"))
        broken = self.tmp / "broken.cif"
        broken.write_text("not a cif")
        with self.assertRaisesRegex(diagram.DiagramError, "could not be read"):
            diagram.detect_interactions(str(broken), _ligand("cdk2"))
        with self.assertRaisesRegex(diagram.DiagramError, "no 3D coordinates"):
            diagram.detect_interactions(
                str(_EXAMPLES / "cdk2_protein.pdb"), Chem.MolFromSmiles("CCO")
            )


@unittest.skipIf(diagram is None, "prolif / rdkit not installed")
class DrawingTest(_TempDirTest):
    def assertNoOverlap(self, layout):
        ink = diagram._ligand_ink(layout.drawing)
        boxes = [*layout.glyphs, *layout.names]
        for i, glyph in enumerate(boxes):
            gap = np.maximum(np.abs(ink - glyph.center) - glyph.half, 0)
            self.assertGreater(np.linalg.norm(gap, axis=1).min(), 10)
            for curve in layout.curves:
                gap = np.abs(curve.points - glyph.center) - glyph.half
                self.assertGreater(gap.max(axis=1).min(), 0)
            for other in boxes[:i]:
                apart = np.abs(glyph.center - other.center) - glyph.half - other.half
                self.assertGreater(apart.max(), 1.9, (glyph.residue, other.residue))

    def test_examples_do_not_overlap(self):
        for target in ("cdk2", "bace", "ptp1b", "tyk2"):
            with self.subTest(target=target):
                ligand = _ligand(target)
                found = diagram.detect_interactions(
                    str(_EXAMPLES / f"{target}_protein.pdb"), ligand
                )
                self.assertNoOverlap(diagram.layout_diagram(found, ligand))

    def test_twenty_residues_do_not_overlap(self):
        ligand = _ligand("cdk2")
        xyz = ligand.GetConformer().GetPositions()
        heavy = [a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum() > 1]
        residues = []
        for i in range(20):
            atom = heavy[i % 5]  # crowd one end of the ligand
            contact = diagram.Contact("hbond", (atom,), 3.0, "ligand", xyz[atom] + 2)
            residues.append(
                diagram.ResidueContacts(f"GLU{1000 + i} A", "acidic", [contact])
            )
        found = diagram.Detection(residues, [], True)
        self.assertNoOverlap(diagram.layout_diagram(found, ligand))

    def test_ring_fusion_stereocentres(self):
        # RDKit adds hydrogens to such centres for drawing, with new atom indices.
        from rdkit.Chem import AllChem

        center = _ligand("cdk2").GetConformer().GetPositions().mean(axis=0)
        for name, smiles in {
            "progesterone": "CC(=O)[C@H]1CC[C@H]2[C@@H]3CCC4=CC(=O)CC[C@]4(C)"
            "[C@H]3CC[C@]12C",
            "decalin": "O[C@H]1CC[C@H]2CCCC[C@@H]2C1",
            "penam": "CC1(C)S[C@@H]2[C@H](N)C(=O)N2[C@H]1C(=O)[O-]",
        }.items():
            with self.subTest(name=name):
                ligand = Chem.AddHs(Chem.MolFromSmiles(smiles))
                self.assertEqual(AllChem.EmbedMolecule(ligand, randomSeed=1), 0)
                conformer = ligand.GetConformer()
                shift = center - conformer.GetPositions().mean(axis=0)
                for i, xyz in enumerate(conformer.GetPositions()):
                    conformer.SetAtomPosition(i, (xyz + shift).tolist())
                svg = diagram.render_interaction_diagram(
                    str(_EXAMPLES / "cdk2_protein.pdb"), ligand
                )
                self.assertStatic(svg)

    def labels(self, protein, ligand):
        found = diagram.detect_interactions(protein, ligand)
        layout = diagram.layout_diagram(found, ligand)
        lines = diagram._contact_lines(layout.drawing, layout.glyphs)
        boxes = [*layout.glyphs, *layout.names]
        labels = diagram._place_labels(lines, boxes, layout.ink, layout.drawing)
        return lines, boxes, layout.ink, labels

    def test_every_hbond_is_labelled_and_labels_cover_nothing(self):
        for target, index in (("cdk2", 5), ("bace", 1), ("bace", 24), ("ptp1b", 16)):
            with self.subTest(target=target, index=index):
                lines, glyphs, ink, labels = self.labels(
                    str(_EXAMPLES / f"{target}_protein.pdb"), _ligand(target, index)
                )
                labelled = {id(label.line) for label in labels}
                for line in lines:
                    if line.contact.kind == "hbond":
                        self.assertIn(id(line), labelled)
                for i, label in enumerate(labels):
                    for box in (*glyphs, *labels[:i]):
                        apart = np.abs(label.center - box.center) - label.half - box.half
                        self.assertGreater(apart.max(), 0)
                    inside = (np.abs(ink - label.center) < label.half).all(axis=1)
                    self.assertFalse(inside.any())

    def test_label_is_the_angle_of_the_hydrogen_in_the_file(self):
        # cdk2 LEU83 N-H to the ligand, calculated here from the two files alone.
        atoms = {}
        with open(_EXAMPLES / "cdk2_protein.pdb") as handle:
            for line in handle:
                if line[17:26] == "LEU A  83":
                    atoms[line[12:16].strip()] = np.array(
                        [float(line[i : i + 8]) for i in (30, 38, 46)]
                    )
        ligand = _ligand("cdk2")
        found = diagram.detect_interactions(str(_EXAMPLES / "cdk2_protein.pdb"), ligand)
        (contact,) = [
            c
            for r in found.residues
            for c in r.contacts
            if (r.label, c.donor) == ("LEU83 A", "residue")
        ]
        acceptor = ligand.GetConformer().GetPositions()[contact.ligand_atoms[0]]
        a, b = atoms["N"] - atoms["H"], acceptor - atoms["H"]
        angle = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        distance = np.linalg.norm(acceptor - atoms["N"])
        expected = [f"{distance:.1f} Å", f"{angle:.0f}°"]
        self.assertEqual(diagram._measures(contact), expected)
        svg = diagram._compose_svg(found, diagram.layout_diagram(found, ligand))
        texts = [e.text for e in ET.fromstring(svg).iter() if e.tag.endswith("}text")]
        self.assertIn(expected, [texts[i : i + 2] for i in range(len(texts))])
        self.assertNotIn("~", svg)
        self.assertIn(f"{diagram.HBOND_MIN_ANGLE}°", svg[svg.index("donor–H") :])

    def test_estimated_angles_are_marked(self):
        svg = diagram.render_interaction_diagram(
            self.without_hydrogens("cdk2"), Chem.RemoveHs(_ligand("cdk2"))
        )
        texts = [e.text for e in ET.fromstring(svg).iter() if e.tag.endswith("}text")]
        angles = [t for t in texts if t.endswith("°")]
        self.assertTrue(angles)
        for text in angles:
            self.assertRegex(text, r"^~\d+°$")
        self.assertIn("~angle: hydrogen not in the file", " ".join(texts))

    def test_rounding_never_undercuts_the_limit(self):
        self.assertEqual(diagram.HBOND_MIN_ANGLE, int(diagram.HBOND_MIN_ANGLE))
        contact = diagram.Contact(
            "hbond", (0,), 3.0, "ligand", np.zeros(3), diagram.HBOND_MIN_ANGLE + 0.01
        )
        self.assertEqual(diagram._measures(contact)[1], f"{diagram.HBOND_MIN_ANGLE}°")

    def raw_hydrophobic(self, target, ligand):
        """{residue: ligand atoms} from distances alone, without ProLIF or our reader."""
        pattern = Chem.MolFromSmarts(
            "[c,s,Br,I,S&H0&v2,$([C;X2H0R0,X3H1R0,X4H2R0,X3H0,X4H1,X4H0])"
            ";+0;!$([#6]~[#7,#8,#9])]"
        )
        protein = Chem.MolFromPDBFile(
            str(_EXAMPLES / f"{target}_protein.pdb"), removeHs=False, sanitize=False
        )
        protein.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            protein,
            Chem.SANITIZE_SYMMRINGS
            | Chem.SANITIZE_KEKULIZE
            | Chem.SANITIZE_SETAROMATICITY,
            catchErrors=True,
        )
        sites = [i for (i,) in protein.GetSubstructMatches(pattern, maxMatches=100_000)]
        xyz = protein.GetConformer().GetPositions()[sites]
        result = {}
        for (atom,) in ligand.GetSubstructMatches(pattern):
            here = ligand.GetConformer().GetPositions()[atom]
            for j in np.flatnonzero(np.linalg.norm(xyz - here, axis=1) <= 4.5):
                info = protein.GetAtomWithIdx(sites[j]).GetPDBResidueInfo()
                name = f"{info.GetResidueName()}{info.GetResidueNumber()}"
                result.setdefault(f"{name} {info.GetChainId()}", set()).add(atom)
        return result

    def test_pocket_curves_run_along_the_touched_atoms(self):
        for target, index in (("cdk2", 0), ("bace", 2), ("ptp1b", 0), ("tyk2", 0)):
            with self.subTest(target=target):
                ligand = _ligand(target, index)
                found = diagram.detect_interactions(
                    str(_EXAMPLES / f"{target}_protein.pdb"), ligand
                )
                raw = self.raw_hydrophobic(target, ligand)
                self.assertTrue(raw)
                self.assertEqual(
                    raw,
                    {
                        r.label: {c.ligand_atoms[0] for c in r.hydrophobic}
                        for r in found.residues
                        if r.hydrophobic
                    },
                )
                layout = diagram.layout_diagram(found, ligand)
                atoms = np.array(list(layout.drawing.atom_xy))
                places = np.array(list(layout.drawing.atom_xy.values()))
                touched, beside = set().union(*raw.values()), set()
                for curve in layout.curves:
                    away = np.linalg.norm(curve.points[:, None] - places, axis=-1)
                    owner = atoms[away.argmin(axis=1)]
                    beside |= set(owner)
                    self.assertGreater(away.min(), 15)
                    # Past atoms without contact for less than a bond length at a time.
                    stretch = 0
                    for atom in owner:
                        stretch = 0 if atom in touched else stretch + diagram._CURVE_STEP
                        self.assertLess(stretch, diagram._BOND_PX)
                rings = [set(ring) for ring in Chem.GetSymmSSSR(ligand)]
                for members in raw.values():
                    near = members & beside
                    behind = set().union(*(r for r in rings if r & near))
                    self.assertLessEqual(members, near | behind)

    def test_every_hydrophobic_residue_is_named_at_a_curve(self):
        ligand = _ligand("ptp1b")
        found = diagram.detect_interactions(
            str(_EXAMPLES / "ptp1b_protein.pdb"), ligand
        )
        layout = diagram.layout_diagram(found, ligand)
        names = [n.residue.label for n in layout.names]
        self.assertCountEqual(names, [r.label for r in found.residues if r.hydrophobic])
        self.assertTrue(all(curve.residues for curve in layout.curves))
        # Residues with another interaction as well are shown both ways.
        outlined = [g.residue.label for g in layout.glyphs]
        self.assertCountEqual(outlined, [r.label for r in found.residues if r.contacts])
        self.assertLessEqual({"PHE182 A", "GLN262 A"}, set(names) & set(outlined))
        svg = diagram._compose_svg(found, layout)
        texts = [
            (e.text, e.get("fill"))
            for e in ET.fromstring(svg).iter()
            if e.tag.endswith("}text")
        ]
        self.assertEqual(texts.count(("PHE182 A", diagram._POCKET_GREEN)), 1)
        self.assertEqual(texts.count(("PHE182 A", diagram._INK)), 1)
        self.assertEqual(texts.count(("TYR46 A", diagram._POCKET_GREEN)), 1)
        self.assertNotIn(("TYR46 A", diagram._INK), texts)

    def test_overlapping_contacts_share_a_curve_and_opposite_sides_do_not(self):
        ligand = Chem.MolFromSmiles("c1ccccc1")
        angles = np.radians(np.arange(0, 360, 60))
        ring = np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1) * 1.39
        conformer = Chem.Conformer(6)
        for i, xyz in enumerate(ring):
            conformer.SetAtomPosition(i, xyz.tolist())
        ligand.AddConformer(conformer)

        def residue(name, atoms):
            contacts = [
                diagram.Contact("hydrophobic", (i,), 3.6, None, ring[i] * 3.6)
                for i in atoms
            ]
            return diagram.ResidueContacts(name, "hydrophobic", [], contacts)

        found = diagram.Detection(
            [residue("A1", (0, 1)), residue("B2", (1,)), residue("C3", (3, 4))], [], True
        )
        curves = diagram.layout_diagram(found, ligand).curves
        self.assertCountEqual(
            [(sorted(c.atoms), c.residues) for c in curves],
            [([0, 1], [0, 1]), ([3, 4], [2])],
        )

    def test_curves_only_for_hydrophobic_contacts(self):
        ligand = _ligand("cdk2")
        found = diagram.detect_interactions(str(_EXAMPLES / "cdk2_protein.pdb"), ligand)
        polar = diagram.Detection(
            [
                diagram.ResidueContacts(r.label, r.residue_class, r.contacts)
                for r in found.residues
                if r.contacts
            ],
            [],
            True,
        )
        svg = diagram._compose_svg(polar, diagram.layout_diagram(polar, ligand))
        self.assertNotIn(diagram._POCKET_GREEN, svg)
        self.assertNotIn("Hydrophobic contact", svg)
        greasy = diagram.Detection(
            [
                diagram.ResidueContacts(r.label, r.residue_class, [], r.hydrophobic)
                for r in found.residues
                if r.hydrophobic
            ],
            [],
            True,
        )
        layout = diagram.layout_diagram(greasy, ligand)
        self.assertTrue(layout.curves)
        self.assertEqual(layout.glyphs, [])
        svg = diagram._compose_svg(greasy, layout)
        self.assertStatic(svg)
        self.assertIn(">Hydrophobic contact (pocket)<", svg)
        for text in (">Residues<", ">H-bond", "Å, ≥"):
            self.assertNotIn(text, svg)

    def test_svg_is_static_and_lists_only_what_is_drawn(self):
        svg = diagram.render_interaction_diagram(
            str(_EXAMPLES / "cdk2_protein.pdb"), _ligand("cdk2")
        )
        self.assertStatic(svg)
        for text in ("GLU81 A", "LEU83 A", "H-bond", "Hydrophobic contact", "Acidic"):
            self.assertIn(f">{text}", svg)
        for text in ("Salt bridge", "π-stacking", "Basic", "Polar"):
            self.assertNotIn(f">{text}", svg)

    def assertStatic(self, svg):
        allowed = {
            *("svg", "title", "desc", "g", "path", "line", "rect", "circle"),
            *("ellipse", "polygon", "text"),
        }
        for element in ET.fromstring(svg).iter():
            self.assertIn(element.tag.split("}")[-1], allowed)
            for name, value in element.attrib.items():
                self.assertFalse(name.lower().startswith("on"), name)
                self.assertNotIn("href", name)
                self.assertNotIn("url(", value)

    def test_names_from_the_file_are_escaped(self):
        # LEU83 becomes residue "<b>" in chain "&", GLU81 gets a control character.
        def poison(line):
            if line[17:26] == "LEU A  83":
                return line[:17] + "<b>" + " &" + line[22:]
            if line[17:26] == "GLU A  81":
                return line[:21] + "\x01" + line[22:]
            return line

        svg = diagram.render_interaction_diagram(
            self.rewrite("cdk2", poison), _ligand("cdk2")
        )
        self.assertStatic(svg)
        self.assertNotIn("<b>", svg)
        texts = [e.text for e in ET.fromstring(svg).iter() if e.tag.endswith("}text")]
        self.assertIn("<b>83 &", texts)
        self.assertIn("GLU81 ?", texts)

    def test_mmcif_style_long_names_are_escaped(self):
        contact = diagram.Contact("hbond", (18,), 3.0, "ligand", np.zeros(3))
        pocket = diagram.Contact("hydrophobic", (0,), 4.0, None, np.zeros(3))
        evil = "</text><script>alert(1)</script>"
        found = diagram.Detection(
            [diagram.ResidueContacts(evil, "other", [contact], [pocket])], [evil], True
        )
        svg = diagram._compose_svg(
            found, diagram.layout_diagram(found, _ligand("cdk2"))
        )
        self.assertStatic(svg)
        texts = [e.text for e in ET.fromstring(svg).iter() if e.tag.endswith("}text")]
        self.assertEqual(texts.count(evil), 2)  # in its outline, and at the curve

    def test_atom_aliases_are_not_drawn(self):
        ligand = _ligand("cdk2")
        for key in ("molFileAlias", "atomLabel", "_displayLabel", "atomNote"):
            ligand.GetAtomWithIdx(0).SetProp(key, "<script>")
        self.assertEqual(
            diagram._draw_ligand(ligand).svg, diagram._draw_ligand(_ligand("cdk2")).svg
        )


@unittest.skipIf(diagram is None or server is None, "vis extra not installed")
class EndpointTest(_TempDirTest):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(server, "OPENEYE_AVAILABLE", False)
        patch.start()
        self.addCleanup(patch.stop)
        ligand = _ligand("cdk2")
        far = Chem.Mol(ligand)
        conformer = far.GetConformer()
        for i, xyz in enumerate(conformer.GetPositions()):
            conformer.SetAtomPosition(i, (xyz + 500).tolist())
        self.job = {
            "job_id": "abcd1234",
            "user": "tester",
            "protein_path": str(_EXAMPLES / "cdk2_protein.pdb"),
            "ligand_path": str(_EXAMPLES / "cdk2_ligands.sdf"),
            "results": [
                {"sdf": Chem.MolToMolBlock(ligand)},
                {"sdf": Chem.MolToMolBlock(far)},
                {"sdf": "garbage"},
            ],
        }
        server.JOBS["abcd1234"] = self.job
        self.addCleanup(server.JOBS.pop, "abcd1234", None)

    def get(self, index):
        request = SimpleNamespace(state=SimpleNamespace(user="tester"))
        return asyncio.run(server.interaction_diagram("abcd1234", request, index))

    def test_reference_and_generated(self):
        for index in (-1, 0):
            with self.subTest(index=index):
                response = self.get(index)
                self.assertEqual(response.media_type, "image/svg+xml")
                self.assertIn(b"LEU83 A", response.body)

    def test_no_interactions_is_not_a_picture(self):
        response = self.get(1)
        self.assertEqual(response.media_type, "application/json")
        self.assertIn(b'"status":"none"', response.body)

    def test_failures_are_errors(self):
        for index in (2, 3):  # unreadable SDF, index out of range
            with self.assertRaises(server.HTTPException) as caught:
                self.get(index)
            self.assertEqual(caught.exception.status_code, 400)
        with mock.patch.object(
            diagram, "render_interaction_diagram", side_effect=RuntimeError("/secret")
        ), self.assertLogs(server.logger, "ERROR"):
            with self.assertRaises(server.HTTPException) as caught:
                self.get(-1)
        self.assertEqual(caught.exception.status_code, 500)
        self.assertNotIn("/secret", caught.exception.detail)

    def post(self, sdf_data):
        request = SimpleNamespace(state=SimpleNamespace(user="tester"))
        body = server.InteractionDiagramRequest(sdf_data=sdf_data)
        return asyncio.run(
            server.interaction_diagram_for_ligand("abcd1234", body, request)
        )

    def test_posted_ligand_is_drawn_whatever_the_results_are(self):
        # /generate drops the results; a new run can put another ligand at that index.
        near, far = (r["sdf"] for r in self.job["results"][:2])
        del self.job["results"]
        self.assertIn(b"LEU83 A", self.post(near).body)
        self.job["results"] = [{"sdf": far}]
        self.assertIn(b"LEU83 A", self.post(near).body)

    def test_posted_ligand_is_validated(self):
        with self.assertRaises(server.HTTPException) as caught:
            self.post("garbage")
        self.assertEqual(caught.exception.status_code, 400)
        for bad in ("", "x" * 500_001):
            with self.assertRaises(ValueError):
                server.InteractionDiagramRequest(sdf_data=bad)

    def test_openeye_is_used_when_available(self):
        seen = []

        def openeye(protein_path, ligand_path):
            seen.append((ligand_path, Path(ligand_path).read_text()))
            return "<svg/>"

        sdf = self.job["results"][0]["sdf"]
        with mock.patch.object(server, "OPENEYE_AVAILABLE", True), mock.patch.object(
            server, "_generate_interaction_svg_oe", openeye
        ):
            for response in (self.get(-1), self.get(0), self.post(sdf)):
                self.assertEqual(response.body, b"<svg/>")
        self.assertEqual(seen[0][0], self.job["ligand_path"])
        self.assertEqual([text for _, text in seen[1:]], [sdf, sdf])
        for path, _ in seen[1:]:
            self.assertFalse(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
