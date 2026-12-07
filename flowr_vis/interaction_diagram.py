"""Static 2D protein-ligand interaction diagram (ProLIF + RDKit, no OpenEye).

``render_interaction_diagram(protein_path, ligand_mol)`` runs three steps:

1. *Detect*: cut the pocket out of the PDB/mmCIF file, build an RDKit molecule with
   formal charges, and let ProLIF find the interactions.
2. *Lay out*: draw the ligand in 2D with RDKit, project the 3D pose into that drawing,
   and put each residue near the atoms it touches, on the side it sits on in 3D.
   Hydrophobic contacts become open curves along the ligand outline (``_pocket_curves``)
   with the residue names beside them; a residue that also has another interaction is
   shown both ways.
3. *Write*: emit one self-contained SVG. It has no scripts, styles, ids, links or
   external references, and every string from an uploaded file is escaped.

The pocket is parsed by RDKit rather than MDAnalysis on purpose: partial CONECT records
(as in ``examples/cdk2_protein.pdb``) make MDAnalysis split residues, after which ProLIF
silently misses almost every contact. CONECT records are ignored here.

Known limits
------------
* Proteins without hydrogens get them from RDKit, with ASP/GLU/LYS/ARG charged and HIS
  neutral (hydrogen on NE2, or on ND1 if NE2 binds a metal).
* Hydrogens missing from the protein or ligand file are added. Where they can turn, every
  acceptor within reach is linked, so one hydroxyl may show two H-bonds. These are
  possible, not proven. Their angle is the best one the hydrogen can reach, marked "~".
  Hydrogens in the file are used exactly as they are.
* H-bonds are drawn up to ``HBOND_MAX_DISTANCE`` and down to ``HBOND_MIN_ANGLE``. That is
  more lenient than ProLIF's default angle; the angle is printed so it can be judged.
* Single-atom non-metal ions (Cl, NH4) are not analysed, only named under the diagram.
* Ligand charges are taken from the ligand file: a carboxylic acid drawn neutral gives
  hydrogen bonds, not a salt bridge.
* Bond orders of modified residues and cofactors are not in a PDB file. Only their
  backbone carbonyl and phosphate groups are restored.
* Waters and van der Waals contacts are left out.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class DiagramError(Exception):
    """The diagram cannot be made; ``str(exc)`` is written for the user."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


# ═══════════════════════════════════════════════════════════════════════════
#  Vocabulary
# ═══════════════════════════════════════════════════════════════════════════

# The SVG is shown through <img>, so it cannot read the app's CSS variables. These are
# the values of the style.css tokens and of CHART_SERIES in app.js.
_INK, _INK2, _INK3 = "#18212C", "#52606F", "#8592A1"
_SURFACE, _GROUND, _LINE = "#FFFFFF", "#EEF1F4", "#D5DBE3"
_MONO = "'IBM Plex Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace"


@dataclass(frozen=True)
class _LineStyle:
    label: str
    color: str
    dash: str
    width: float = 2.0


# Order = drawing priority and legend order. Hydrogen bond and salt bridge use the same
# colours as the 3D interaction lines (INTERACTION_COLORS in app.js).
LINE_STYLES: Dict[str, _LineStyle] = {
    "hbond": _LineStyle("H-bond (donor → acceptor)", "#2F45D3", "7 4"),
    "ionic": _LineStyle("Salt bridge", "#8B3A62", "12 3", 2.6),
    "metal": _LineStyle("Metal contact", "#6E6B3C", "3 2", 3.0),
    "halogen": _LineStyle("Halogen bond", "#85441A", "5 3 1 3"),
    "pistack": _LineStyle("π-stacking", "#1C6B5E", "2 3", 2.6),
    "cationpi": _LineStyle("Cation–π", "#A2742A", "10 3 2 3"),
}

# Hydrophobic contacts have no line but a curve and green names. Contrast on white: 5.4.
_POCKET_GREEN = "#2B7A36"

# ProLIF interaction -> (kind, donor side). ProLIF names the ligand's role.
_PROLIF_KINDS: Dict[str, Tuple[str, Optional[str]]] = {
    "HBDonor": ("hbond", "ligand"),
    "HBAcceptor": ("hbond", "residue"),
    "Cationic": ("ionic", None),
    "Anionic": ("ionic", None),
    "MetalDonor": ("metal", None),
    "MetalAcceptor": ("metal", None),
    "XBDonor": ("halogen", None),
    "XBAcceptor": ("halogen", None),
    "PiStacking": ("pistack", None),
    "CationPi": ("cationpi", None),
    "PiCation": ("cationpi", None),
    "Hydrophobic": ("hydrophobic", None),
}


@dataclass(frozen=True)
class _ClassStyle:
    label: str
    stroke: str
    fill: str
    shape: str  # capsule | hexagon | rect | plus | minus | ellipse


RESIDUE_STYLES: Dict[str, _ClassStyle] = {
    "hydrophobic": _ClassStyle("Hydrophobic", "#7E6117", "#F3EFE4", "capsule"),
    "aromatic": _ClassStyle("Aromatic", "#7A3FA8", "#F2EBF8", "hexagon"),
    "polar": _ClassStyle("Polar", "#1C6B5E", "#E6F0EE", "rect"),
    "acidic": _ClassStyle("Acidic", "#C42B1C", "#FBECEA", "minus"),
    "basic": _ClassStyle("Basic", "#2F45D3", "#E9ECFC", "plus"),
    "metal": _ClassStyle("Metal ion", _INK, _SURFACE, "ellipse"),
    "other": _ClassStyle("Other", _INK2, _GROUND, "rect"),
}

_CLASS_OF = {
    **dict.fromkeys(("ALA", "VAL", "LEU", "ILE", "MET", "PRO"), "hydrophobic"),
    **dict.fromkeys(("PHE", "TYR", "TRP"), "aromatic"),
    **dict.fromkeys(("SER", "THR", "ASN", "GLN", "CYS", "GLY", "HIS"), "polar"),
    **dict.fromkeys(("ASP", "GLU"), "acidic"),
    **dict.fromkeys(("LYS", "ARG"), "basic"),
}

# Force-field names for protonation variants. RDKit only knows the standard name; the
# diagram keeps the name from the file.
_RESNAME_ALIASES = {
    **dict.fromkeys(("HID", "HIE", "HIP", "HSD", "HSE", "HSP"), "HIS"),
    **dict.fromkeys(("CYX", "CYM"), "CYS"),
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}
_NEUTRAL_VARIANTS = {"ASH", "GLH", "LYN"}
_CARBOXYL_OXYGENS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
_WATERS = {
    *("HOH", "WAT", "DOD", "H2O", "SOL", "SPC", "SPCE", "OH2", "TIP", "TIP2", "TIP3"),
    *("TIP4", "TIP5", "TP3", "TP4", "TP5", "T3P", "T4P", "OPC"),
}
_METAL_CHARGES = {
    **dict.fromkeys(("Li", "Na", "K"), 1),
    **dict.fromkeys(("Mg", "Ca", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Cd"), 2),
}

# Hydrogen bond limits, for hydrogens from a file and for those added here alike.
HBOND_MAX_DISTANCE = 3.5  # Å, donor to acceptor
# Degrees, donor-H...acceptor. ProLIF's 130 drops known contacts such as ARG766 to
# progesterone O3 (1A28: 2.77 Å, 115 to 118 degrees). Keep it whole: labels are rounded
# to whole degrees and must not show less than the limit.
HBOND_MIN_ANGLE = 115

_POCKET_CUTOFF = 6.0  # Å; ProLIF's own vicinity cutoff
_LAYOUT_TRIES = 10
_CURVE_OFFSET = 24.0  # px from the ligand drawing to a pocket curve; a bond is 36
_CURVE_STEP = 3.0  # px between the points of a curve
_LABEL_ROW = 14.0  # px between the two lines of an H-bond label
_MAX_LIGAND_ATOMS = 300  # heavy atoms; far beyond anything a 2D diagram can show

# Longest metal-ligand distance (Å) counted as coordination.
_METAL_REACH = {"Na": 3.1, "K": 3.3, "Ca": 3.0}
_METAL_REACH_DEFAULT = 2.8
# Ligand atoms with a lone pair for a metal. ProLIF's own pattern leaves out neutral
# sulfonamide nitrogen and thiol, the two classic zinc binders, because files rarely
# show them deprotonated.
_METAL_BINDER = (
    "[$([O;!$([O+])]),$([SX1,SX2;!+]),$([S-]),$([n;X2]),$([n-]),$([N-]),"
    "$([N;!+;!$(N-[C,c]=[O,N,S]);!$(N(=O)~O)])]"
)


# ═══════════════════════════════════════════════════════════════════════════
#  Protein input
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _Residue:
    name: str
    number: str  # with insertion code
    chain: str
    # (atom name, element, (x, y, z))
    atoms: List[Tuple[str, str, Tuple[float, float, float]]] = field(
        default_factory=list
    )

    @property
    def std_name(self) -> str:
        return _RESNAME_ALIASES.get(self.name.upper(), self.name.upper())

    @property
    def is_standard(self) -> bool:
        return self.std_name in _CLASS_OF

    @property
    def is_metal(self) -> bool:
        return len(self.atoms) == 1 and self.atoms[0][1] in _METAL_CHARGES

    @property
    def is_lone_atom(self) -> bool:
        """A non-metal ion such as NH4, OH or Cl: no geometry to judge a contact by."""
        heavy = sum(a[1] != "H" for a in self.atoms)
        return heavy <= 1 and not self.is_standard and not self.is_metal

    @property
    def residue_class(self) -> str:
        if self.is_metal:
            return "metal"
        return _CLASS_OF.get(self.std_name, "other")

    @property
    def label(self) -> str:
        text = f"{self.name}{self.number}"
        return f"{text} {self.chain}" if self.chain else text


def _guess_element(raw_name: str, declared: str, hetero: bool) -> str:
    declared = "".join(c for c in declared if c.isalpha()).title()
    if declared == "D":
        return "H"
    if declared:
        return declared
    letters = "".join(c for c in raw_name if c.isalpha()).title()
    # Column 13 is filled only by two-letter elements and by four-character H names.
    if hetero and raw_name[:1].isalpha() and letters[:2] in _METAL_CHARGES:
        return letters[:2]
    return letters[:1] or "C"


class _ResidueCollector:
    """Groups atom records into residues and settles alternate locations."""

    def __init__(self):
        # [residue, site, [(atom name, element, xyz, altloc, occupancy)]]
        self._entries: List[list] = []
        self._latest: Dict[tuple, list] = {}
        self._seen: Dict[int, set] = {}
        self._last = None

    def add(self, site, res_name, atom_name, element, xyz, altloc, occupancy):
        """``site`` ends with (chain, number)."""
        entry = self._latest.get((site, res_name))
        if entry is not None and (atom_name, altloc) in self._seen[id(entry)]:
            if entry is self._last:
                return  # plain duplicate
            entry = None  # numbering restarts without a new chain ID
        if entry is None:
            entry = [_Residue(res_name, site[-1], site[-2]), site, []]
            self._latest[(site, res_name)] = entry
            self._seen[id(entry)] = set()
            self._entries.append(entry)
        self._seen[id(entry)].add((atom_name, altloc))
        entry[2].append((atom_name, element, xyz, altloc, occupancy))
        self._last = entry

    def residues(self) -> List[_Residue]:
        """One conformer per site: the alternate location with the highest occupancy.

        The choice is made once for the whole residue, so atoms of two conformers are
        never mixed, and it also decides between two residue types at one position.
        """
        occupancies: Dict[tuple, Dict[str, List[float]]] = {}
        for _, site, records in self._entries:
            for *_, altloc, occupancy in records:
                if altloc:
                    by_altloc = occupancies.setdefault(site, {})
                    by_altloc.setdefault(altloc, []).append(occupancy)
        chosen = {
            site: max(by_altloc, key=lambda a: np.mean(by_altloc[a]))
            for site, by_altloc in occupancies.items()
        }
        result = []
        for residue, site, records in self._entries:
            keep = ("", chosen.get(site, ""))
            residue.atoms = [record[:3] for record in records if record[3] in keep]
            if residue.atoms:  # else the other residue type at this position won
                result.append(residue)
        return result


def _read_pdb(path: str) -> List[_Residue]:
    collector = _ResidueCollector()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break  # first model only
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            line = line.rstrip("\r\n").ljust(80)
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            if not all(math.isfinite(v) for v in xyz):
                continue
            raw_name, altloc, name = line[12:16], line[16].strip(), line[17:21].strip()
            chain, number = line[21].strip(), line[22:27].strip()
            try:
                occupancy = float(line[54:60])
            except ValueError:
                occupancy = 1.0
            element = _guess_element(raw_name, line[76:78], line.startswith("HETATM"))
            site = (line[72:76].strip(), chain, number)
            collector.add(
                site, name, raw_name.strip(), element, xyz, altloc, occupancy
            )
    return collector.residues()


def _read_cif(path: str) -> List[_Residue]:
    try:
        import biotite.structure.io.pdbx as pdbx
    except ImportError as exc:
        raise DiagramError(
            "Interaction diagrams for mmCIF proteins need biotite. Upload a PDB file "
            "instead.",
            501,
        ) from exc
    cif = pdbx.CIFFile.read(path)
    has_occupancy = "occupancy" in cif.block["atom_site"]
    array = pdbx.get_structure(
        cif,
        model=1,
        altloc="all",
        extra_fields=["occupancy"] if has_occupancy else None,
    )
    collector = _ResidueCollector()
    for atom in array:
        if not np.isfinite(atom.coord).all():
            continue
        name = str(atom.atom_name)
        collector.add(
            (str(atom.chain_id), f"{atom.res_id}{str(atom.ins_code).strip()}"),
            str(atom.res_name),
            name,
            _guess_element(name, str(atom.element), bool(atom.hetero)),
            tuple(float(v) for v in atom.coord),
            str(atom.altloc_id).strip(" .?"),
            float(atom.occupancy) if has_occupancy else 1.0,
        )
    return collector.residues()


def _read_protein(path: str) -> List[_Residue]:
    is_cif = Path(path).suffix.lower() in (".cif", ".mmcif")
    try:
        residues = _read_cif(path) if is_cif else _read_pdb(path)
    except DiagramError:
        raise
    except Exception as exc:
        logger.warning("Interaction diagram: protein parsing failed", exc_info=True)
        raise DiagramError("The protein file could not be read.") from exc
    if not residues:
        raise DiagramError("The protein file contains no readable atoms.")
    return residues


def _select_pocket(
    residues: Sequence[_Residue], ligand_xyz: np.ndarray
) -> Tuple[List[_Residue], List[_Residue]]:
    """Return (residues to build, the subset near enough to interact)."""
    near = set()
    for i, residue in enumerate(residues):
        if residue.name.upper() in _WATERS:
            continue
        xyz = np.array([a[2] for a in residue.atoms])
        distance = np.sqrt(
            ((xyz[:, None, :] - ligand_xyz[None, :, :]) ** 2).sum(-1)
        ).min()
        if distance > _POCKET_CUTOFF:
            continue
        # A co-crystallised ligand still in the protein file sits on top of ours.
        if not residue.is_standard and not residue.is_metal and distance < 1.2:
            continue
        near.add(i)
    # Sequence neighbours keep backbone amides intact at the edge of the cut.
    build = set(near)
    for i in near:
        for j in (i - 1, i + 1):
            if 0 <= j < len(residues) and residues[j].is_standard:
                build.add(j)
    return [residues[i] for i in sorted(build)], [residues[i] for i in sorted(near)]


# ═══════════════════════════════════════════════════════════════════════════
#  Pocket -> RDKit
# ═══════════════════════════════════════════════════════════════════════════


def _pocket_block(residues: Sequence[_Residue], keep_h: bool) -> str:
    """PDB text in which residue ``i`` is number ``i + 1`` of chain A.

    Renumbering keeps insertion codes, long chain IDs and odd characters away from the
    parsers; the original identity is looked up by number afterwards.
    """
    lines, serial = [], 0
    for number, residue in enumerate(residues, start=1):
        record = "ATOM  " if residue.is_standard else "HETATM"
        name = residue.std_name if residue.is_standard else "UNK"
        for atom_name, element, (x, y, z) in residue.atoms:
            if element == "H" and not keep_h:
                continue
            serial += 1
            safe = "".join(c for c in atom_name if c.isascii() and c.isalnum())[:4]
            safe = safe or element
            padded = safe if len(safe) == 4 or len(element) == 2 else f" {safe}"
            lines.append(
                f"{record}{serial:5d} {padded:<4} {name:>3} A{number:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}"
            )
    lines.append("END")
    return "\n".join(lines) + "\n"


def _has_h(atom) -> bool:
    return any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())


def _metal_sites(residues: Sequence[_Residue]) -> List[Tuple[np.ndarray, float]]:
    """(position, reach) of every metal, as an ion or inside a cofactor (haem)."""
    return [
        (np.array(xyz), _METAL_REACH.get(element, _METAL_REACH_DEFAULT))
        for residue in residues
        if not residue.is_standard
        for _, element, xyz in residue.atoms
        if element in _METAL_CHARGES
    ]


def _binds_metal(xyz, metals: List[Tuple[np.ndarray, float]]) -> bool:
    return any(np.linalg.norm(np.asarray(xyz) - m) <= reach for m, reach in metals)


def _fix_protonation(
    mol, residues: Sequence[_Residue], explicit_h: bool, metals
) -> None:
    """Set the bond orders and formal charges that a PDB file does not carry."""
    from rdkit import Chem

    single, double = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
    by_residue: Dict[int, Dict[str, object]] = {}
    for atom in mol.GetAtoms():
        atom.SetFormalCharge(0)
        info = atom.GetPDBResidueInfo()
        names = by_residue.setdefault(info.GetResidueNumber(), {})
        names[info.GetName().strip()] = atom

    conformer = mol.GetConformer()

    def on_metal(atom) -> bool:
        return _binds_metal(conformer.GetAtomPosition(atom.GetIdx()), metals)

    def bond(a, b):
        return mol.GetBondBetweenAtoms(a.GetIdx(), b.GetIdx()) if a and b else None

    def make_carboxylate(carbon, first, second, charged=True):
        """C(=O)[O-], or C(=O)O when one oxygen carries a hydrogen."""
        b1, b2 = bond(carbon, first), bond(carbon, second)
        if b1 is None or b2 is None:
            return
        if _has_h(first):
            first, second, b1, b2 = second, first, b2, b1
        b1.SetBondType(double)
        b2.SetBondType(single)
        if charged and not _has_h(second):
            second.SetFormalCharge(-1)

    for number, atoms in by_residue.items():
        residue = residues[number - 1]
        std, get = residue.std_name, atoms.get
        charged = explicit_h or residue.name.upper() not in _NEUTRAL_VARIANTS

        if residue.is_metal:
            for atom in atoms.values():
                atom.SetFormalCharge(_METAL_CHARGES[residue.atoms[0][1]])
            continue

        if get("OXT"):
            make_carboxylate(get("C"), get("O"), get("OXT"))
        elif bond(get("C"), get("O")) is not None and get("CA"):
            bond(get("C"), get("O")).SetBondType(double)

        if std in _CARBOXYL_OXYGENS:
            o1, o2 = (get(n) for n in _CARBOXYL_OXYGENS[std])
            if o1 and o2:
                carbon = get("CG" if std == "ASP" else "CD")
                make_carboxylate(carbon, o1, o2, charged)
        elif std == "HIS" and all(map(get, ("ND1", "CE1", "NE2"))):
            # RDKit writes ND1=CE1, which puts the one hydrogen on NE2.
            nd1, ne2, variant = get("ND1"), get("NE2"), residue.name.upper()
            if explicit_h:
                on_nd1 = _has_h(nd1) and not _has_h(ne2)
            else:
                on_nd1 = variant in ("HID", "HSD") or (
                    on_metal(ne2) and not on_metal(nd1)
                )
            b1, b2 = bond(nd1, get("CE1")), bond(get("CE1"), ne2)
            if on_nd1 and b1 is not None and b2 is not None:
                b1.SetBondType(single)
                b2.SetBondType(double)
            elif not explicit_h and variant in ("HIP", "HSP"):
                nd1.SetFormalCharge(1)
        elif std == "CYS" and not explicit_h and get("SG"):
            if get("SG").GetDegree() == 1 and on_metal(get("SG")):
                get("SG").SetFormalCharge(-1)
        elif not explicit_h and std == "LYS" and get("NZ") and charged:
            get("NZ").SetFormalCharge(1)
        elif not explicit_h and std == "ARG":
            for name in ("NH1", "NH2", "NE"):
                atom = get(name)
                if atom and any(b.GetBondType() == double for b in atom.GetBonds()):
                    atom.SetFormalCharge(1)

        for atom in atoms.values():
            if atom.GetSymbol() == "P":
                free = [
                    n
                    for n in atom.GetNeighbors()
                    if n.GetSymbol() == "O" and n.GetDegree() == 1
                ]
                if free:
                    bond(atom, free[0]).SetBondType(double)
                for oxygen in free[1:]:
                    oxygen.SetFormalCharge(-1)

    if explicit_h:
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == "N":
                valence = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
                if valence == 4:
                    atom.SetFormalCharge(1)


def _build_pocket(residues: Sequence[_Residue], explicit_h: bool, metal_sites=()):
    """Return (sanitised RDKit mol, residue numbers that had to be dropped)."""
    from rdkit import Chem

    raw = Chem.MolFromPDBBlock(
        _pocket_block(residues, explicit_h),
        sanitize=False,
        removeHs=False,
        proximityBonding=True,
    )
    if raw is None or raw.GetNumAtoms() == 0:
        raise DiagramError("The binding pocket could not be read from the protein file.")
    mol = Chem.RWMol(raw)
    metals = {i + 1 for i, r in enumerate(residues) if r.is_metal}

    def number_of(atom) -> int:
        return atom.GetPDBResidueInfo().GetResidueNumber()

    # Distance-based bonding also joins metals to whatever coordinates them.
    for a, b in [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if {number_of(b.GetBeginAtom()), number_of(b.GetEndAtom())} & metals
    ]:
        mol.RemoveBond(a, b)
    _fix_protonation(mol, residues, explicit_h, metal_sites)

    # Chemistry RDKit rejects (an odd cofactor, a broken side chain) costs that residue,
    # not the whole diagram.
    dropped = set()
    while True:
        mol.UpdatePropertyCache(strict=False)
        bad = set()
        for problem in Chem.DetectChemistryProblems(mol):
            if hasattr(problem, "GetAtomIdx"):
                indices = [problem.GetAtomIdx()]
            elif hasattr(problem, "GetAtomIndices"):
                indices = list(problem.GetAtomIndices())
            else:
                indices = []
            bad |= {number_of(mol.GetAtomWithIdx(i)) for i in indices}
        if not bad:
            break
        dropped |= bad
        mol.BeginBatchEdit()
        for atom in mol.GetAtoms():
            if number_of(atom) in bad:
                mol.RemoveAtom(atom.GetIdx())
        mol.CommitBatchEdit()
    if mol.GetNumAtoms() == 0:
        raise DiagramError("The binding pocket could not be interpreted chemically.")
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise DiagramError(
            "The binding pocket could not be interpreted chemically."
        ) from exc
    pocket = mol.GetMol()
    if not explicit_h:
        pocket = Chem.AddHs(pocket, addCoords=True, addResidueInfo=True)
    return pocket, dropped


# ═══════════════════════════════════════════════════════════════════════════
#  Detection
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Contact:
    kind: str  # key of LINE_STYLES, or "hydrophobic"
    ligand_atoms: Tuple[int, ...]  # heavy-atom indices in the input ligand
    distance: float
    donor: Optional[str]  # "ligand" | "residue" for hydrogen bonds
    residue_xyz: np.ndarray
    # Hydrogen bonds only: donor-H...acceptor in degrees, and whether that hydrogen was
    # placed here rather than read from a file.
    angle: Optional[float] = None
    estimated: bool = False

    @property
    def h_distance(self) -> float:
        """H...acceptor in Å for a 1 Å donor-H bond: short and straight rank first."""
        cosine = math.cos(math.radians(self.angle if self.angle is not None else 180))
        return cosine + math.sqrt(max(cosine**2 - 1 + self.distance**2, 0))


@dataclass
class ResidueContacts:
    label: str
    residue_class: str
    contacts: List[Contact]  # drawn as lines
    # One per ligand atom the residue touches, with the closest residue atom.
    hydrophobic: List[Contact] = field(default_factory=list)


@dataclass
class Detection:
    residues: List[ResidueContacts]
    skipped: List[str]  # residues near the ligand that could not be analysed
    explicit_h: bool  # the protein file has hydrogens


def _clean_label(text: str, limit: int = 16) -> str:
    """Printable ASCII only: control characters would make the SVG invalid XML."""
    text = "".join(c if " " <= c <= "~" else "?" for c in text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _turned_hydrogens(mol, donor, hydrogens: List[int]) -> List[np.ndarray]:
    """Positions the added ``hydrogens`` of ``donor`` could equally well have."""
    from rdkit import Chem

    xyz = mol.GetConformer().GetPositions()
    origin, current = xyz[donor.GetIdx()], xyz[hydrogens] - xyz[donor.GetIdx()]
    heavy = [n.GetIdx() for n in donor.GetNeighbors() if n.GetAtomicNum() > 1]
    planar = donor.GetHybridization() == Chem.HybridizationType.SP2
    if len(heavy) == 1:
        # Turn about the bond (Rodrigues' formula): hydroxyl, thiol and amine freely,
        # phenol and acid O-H up to 30 degrees out of the plane on either side, amide,
        # amidine and aniline NH2 only by the few degrees they really deviate.
        if donor.GetSymbol() == "O" and planar:  # AddHs puts the hydrogen in the plane
            turns = [side + t for side in (0, 180) for t in range(-30, 31, 10)]
        elif donor.GetSymbol() in ("O", "S") or not planar:
            turns = np.arange(0, 360, 10)
        else:
            turns = (0, 10, -10)
        axis = origin - xyz[heavy[0]]
        axis = axis / np.linalg.norm(axis)
        along = np.outer(current @ axis, axis)
        side, cross = current - along, np.cross(axis, current)
        return [
            origin + along + side * math.cos(a) + cross * math.sin(a)
            for a in np.radians(turns)
        ]
    if len(heavy) == 2 and len(hydrogens) == 1 and donor.GetSymbol() == "N":
        # A secondary amine inverts; one on an aromatic ring is anywhere between flat
        # and pyramidal. An amide is flat to within a few degrees, which still decides
        # borderline angles. N-H in an aromatic ring is fixed.
        if donor.GetIsAromatic():
            return []
        amide = Chem.MolFromSmarts("[$(N-C=[O,N,S])]")
        is_amide = (donor.GetIdx(),) in mol.GetSubstructMatches(amide)
        arms = [(xyz[i] - origin) / np.linalg.norm(xyz[i] - origin) for i in heavy]
        outward, normal = -(arms[0] + arms[1]), np.cross(*arms)
        if min(np.linalg.norm(outward), np.linalg.norm(normal)) < 1e-3:
            return []
        outward = outward / np.linalg.norm(outward)
        normal = normal / np.linalg.norm(normal)
        length = np.linalg.norm(current[0])
        if is_amide:
            tilts = (0, 10, -10)
        else:
            tilts = (0, 20, -20, 40, -40) if planar else (55, -55)
        return [
            (origin + length * (outward * math.cos(t) + normal * math.sin(t)))[None]
            for t in np.radians(tilts)
        ]
    return []


def _reachable_acceptors(
    mol, first_added: int, partner, acceptors: List[int]
) -> Dict[int, Dict[int, float]]:
    """H-bonds of the donors of ``mol`` whose hydrogens were *added* (from ``first_added``).

    Returns, for each such donor, the acceptors of ``partner`` it can reach and the best
    donor-H...acceptor angle for each. ``AddHs`` picks an arbitrary torsion for a hydroxyl
    or amine, and the angle test would then judge that choice rather than the pose. So
    try every orientation that does not run into ``partner``. A hydroxyl between two
    carboxylates is linked to both, as in HIV protease.
    """
    xyz = mol.GetConformer().GetPositions()
    partner_xyz = partner.GetConformer().GetPositions()
    heavy = np.array([a.GetAtomicNum() > 1 for a in partner.GetAtoms()])
    heavy[acceptors] = False
    crowd = partner_xyz[heavy]
    result: Dict[int, Dict[int, float]] = {}
    for donor in mol.GetAtoms():
        if donor.GetSymbol() not in ("N", "O", "S"):
            continue
        hydrogens = [n.GetIdx() for n in donor.GetNeighbors() if n.GetAtomicNum() == 1]
        if not hydrogens or min(hydrogens) < first_added:
            continue  # none, or placed by the file
        found = result.setdefault(donor.GetIdx(), {})
        origin = xyz[donor.GetIdx()]
        close = [
            i
            for i in acceptors
            if np.linalg.norm(partner_xyz[i] - origin) <= HBOND_MAX_DISTANCE
        ]
        if not close:
            continue
        turned = [
            h
            for h in itertools.chain(*_turned_hydrogens(mol, donor, hydrogens))
            if not len(crowd) or np.linalg.norm(crowd - h, axis=1).min() >= 2.0
        ]
        for h, i in itertools.product([*xyz[hydrogens], *turned], close):
            a, b = origin - h, partner_xyz[i] - h
            cosine = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            angle = math.degrees(math.acos(np.clip(cosine, -1, 1)))
            if angle >= max(HBOND_MIN_ANGLE, found.get(i, 0)):
                found[i] = angle
    return result


def _metal_contacts(ligand, residue: _Residue) -> List[Contact]:
    from rdkit import Chem

    sites = _metal_sites([residue])
    if not sites:
        return []
    ligand_xyz = ligand.GetConformer().GetPositions()
    binders = ligand.GetSubstructMatches(Chem.MolFromSmarts(_METAL_BINDER))
    return [
        Contact("metal", (i,), float(np.linalg.norm(ligand_xyz[i] - xyz)), None, xyz)
        for xyz, reach in sites
        for (i,) in binders
        if np.linalg.norm(ligand_xyz[i] - xyz) <= reach
    ]


def _ligand_anchor(name: str, indices: Sequence[int], mol) -> Tuple[int, ...]:
    """The ligand atoms a line should start from."""
    heavy = [i for i in indices if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    if name == "XBDonor":
        halogens = [
            i for i in heavy if mol.GetAtomWithIdx(i).GetSymbol() in ("Cl", "Br", "I")
        ]
        return tuple(halogens[-1:] or heavy[:1])
    if name in ("PiStacking", "PiCation"):
        return tuple(heavy)
    return tuple(heavy[:1])


def _simplify(contacts: List[Contact]) -> List[Contact]:
    """Keep every distinct hydrogen/halogen bond, else the closest contact per type.

    Of several hydrogen bonds between one ligand atom and one residue (both oxygens of a
    carboxylate, say), the one with the shortest H...acceptor distance is kept.
    """

    def rank(contact: Contact) -> float:
        return contact.h_distance if contact.kind == "hbond" else contact.distance

    best: Dict[tuple, Contact] = {}
    for contact in contacts:
        key: tuple = (contact.kind,)
        if contact.kind in ("hbond", "halogen", "metal"):
            key = (contact.kind, contact.ligand_atoms, contact.donor)
        if key not in best or rank(contact) < rank(best[key]):
            best[key] = contact
    kinds = {c.kind for c in best.values()}
    if "metal" in kinds:  # the charge attraction is the same contact
        best = {k: c for k, c in best.items() if c.kind != "ionic"}
    order = list(LINE_STYLES)
    return sorted(best.values(), key=lambda c: (order.index(c.kind), c.distance))


def detect_interactions(protein_path: str, ligand_mol) -> Detection:
    """Find the interactions of a 3D ligand with the protein in ``protein_path``."""
    from rdkit import Chem

    if ligand_mol is None or ligand_mol.GetNumAtoms() == 0:
        raise DiagramError("The ligand could not be read.", 400)
    if ligand_mol.GetNumConformers() == 0 or (
        ligand_mol.GetNumAtoms() > 3
        and np.ptp(ligand_mol.GetConformer().GetPositions(), axis=0).min() == 0
        and not ligand_mol.GetConformer().Is3D()
    ):
        raise DiagramError(
            "The ligand has no 3D coordinates, so its interactions cannot be computed.",
            400,
        )

    try:
        import prolif
    except ImportError as exc:
        raise DiagramError(
            "2D interaction diagrams need the ProLIF package, which is not installed "
            "on the server.",
            501,
        ) from exc

    if ligand_mol.GetNumHeavyAtoms() > _MAX_LIGAND_ATOMS:
        raise DiagramError("The ligand is too large for a 2D interaction diagram.", 400)

    # Existing atoms keep their indices; new hydrogens are appended.
    ligand = Chem.AddHs(ligand_mol, addCoords=True)
    for atom in ligand.GetAtoms():  # one residue, whatever the file said
        atom.SetMonomerInfo(
            Chem.AtomPDBResidueInfo(
                f" {atom.GetSymbol():<3.3}", residueName="LIG", residueNumber=1
            )
        )

    ligand_xyz = np.array(
        [
            ligand.GetConformer().GetAtomPosition(a.GetIdx())
            for a in ligand.GetAtoms()
            if a.GetAtomicNum() > 1
        ]
    )
    protein = _read_protein(protein_path)
    metal_sites = _metal_sites(protein)
    build, near = _select_pocket(protein, ligand_xyz)
    lone = [r for r in near if r.is_lone_atom]
    build = [r for r in build if not r.is_lone_atom]
    near = [r for r in near if not r.is_lone_atom]
    unread = {id(r) for r in lone}
    if not near:
        return Detection([], [_clean_label(r.label) for r in lone], True)

    amino = [r for r in near if r.is_standard]
    with_h = sum(any(a[1] == "H" for a in r.atoms) for r in amino)
    explicit_h = not amino or with_h >= 0.5 * len(amino)

    pocket, dropped = _build_pocket(build, explicit_h, metal_sites)
    unread |= {id(build[i - 1]) for i in dropped}

    hbond_limits = {
        "distance": HBOND_MAX_DISTANCE,
        "DHA_angle": (HBOND_MIN_ANGLE, 180),
    }
    fingerprint = prolif.Fingerprint(
        list(_PROLIF_KINDS),
        parameters={"HBDonor": hbond_limits, "HBAcceptor": hbond_limits},
        count=True,
        vicinity_cutoff=_POCKET_CUTOFF,
    )
    pocket_xyz = pocket.GetConformer().GetPositions()
    # The lone pair of such a nitrogen is on the metal, and so is no hydrogen.
    metal_bound = {
        a.GetIdx()
        for a in pocket.GetAtoms()
        if a.GetSymbol() == "N" and _binds_metal(pocket_xyz[a.GetIdx()], metal_sites)
    }
    acceptor = prolif.interactions.HBAcceptor().lig_pattern
    pocket_acceptors = [
        i
        for (i,) in pocket.GetSubstructMatches(acceptor, maxMatches=100_000)
        if i not in metal_bound
    ]
    ligand_acceptors = [i for (i,) in ligand.GetSubstructMatches(acceptor)]
    # ProLIF judges the hydrogens that came with a file, these two the added ones.
    ligand_donors = _reachable_acceptors(
        ligand, ligand_mol.GetNumAtoms(), pocket, pocket_acceptors
    )
    pocket_donors = (
        {} if explicit_h else _reachable_acceptors(pocket, 0, ligand, ligand_acceptors)
    )
    added_hbonds = [
        ("ligand", donor, target, angle)
        for donor, targets in ligand_donors.items()
        for target, angle in targets.items()
    ] + [
        ("residue", target, donor, angle)
        for donor, targets in pocket_donors.items()
        for target, angle in targets.items()
        if donor not in metal_bound
    ]

    ligand_plf = prolif.Molecule.from_rdkit(ligand)
    pocket_plf = prolif.Molecule.from_rdkit(pocket)
    result = []
    near_ids = {id(r) for r in near}
    for residue_id in sorted(pocket_plf.residues, key=lambda i: i.number):
        residue = build[residue_id.number - 1]
        if id(residue) not in near_ids:
            continue
        try:
            ifp = fingerprint.generate(
                ligand_plf, pocket_plf, residues=[residue_id], metadata=True
            )
        except Exception:  # costs this residue, and the diagram says so
            logger.warning("ProLIF failed for %r", residue.label, exc_info=True)
            unread.add(id(residue))
            continue
        found = next(iter(ifp.values()), {})
        contacts = []
        for name, entries in found.items():
            kind, donor = _PROLIF_KINDS[name]
            for entry in entries:
                indices = entry["parent_indices"]
                if kind == "hbond" and indices["protein"][0] in metal_bound:
                    continue
                if name == "HBDonor" and indices["ligand"][0] in ligand_donors:
                    continue
                if name == "HBAcceptor" and not explicit_h:
                    continue
                contacts.append(
                    Contact(
                        kind=kind,
                        ligand_atoms=_ligand_anchor(name, indices["ligand"], ligand),
                        distance=float(entry["distance"]),
                        donor=donor,
                        residue_xyz=pocket_xyz[list(indices["protein"])].mean(axis=0),
                        angle=float(entry["DHA_angle"]) if kind == "hbond" else None,
                        estimated=name == "HBDonor"
                        and max(indices["ligand"]) >= ligand_mol.GetNumAtoms(),
                    )
                )
        for side, ligand_atom, pocket_atom, angle in added_hbonds:
            info = pocket.GetAtomWithIdx(pocket_atom).GetPDBResidueInfo()
            if info.GetResidueNumber() == residue_id.number:
                end = pocket_xyz[pocket_atom]
                start = ligand.GetConformer().GetPositions()[ligand_atom]
                length = float(np.linalg.norm(end - start))
                contacts.append(
                    Contact("hbond", (ligand_atom,), length, side, end, angle, True)
                )
        contacts += _metal_contacts(ligand, residue)
        touched: Dict[Tuple[int, ...], Contact] = {}
        for contact in contacts:
            if contact.kind == "hydrophobic":
                known = touched.setdefault(contact.ligand_atoms, contact)
                if contact.distance < known.distance:
                    touched[contact.ligand_atoms] = contact
        if contacts:
            result.append(
                ResidueContacts(
                    _clean_label(residue.label),
                    residue.residue_class,
                    _simplify([c for c in contacts if c.kind != "hydrophobic"]),
                    [touched[atoms] for atoms in sorted(touched)],
                )
            )
    nearby = {*near_ids, *map(id, lone)}
    skipped = [_clean_label(r.label) for r in protein if id(r) in unread & nearby]
    return Detection(result, skipped, explicit_h)


# ═══════════════════════════════════════════════════════════════════════════
#  Ligand depiction
# ═══════════════════════════════════════════════════════════════════════════

_BOND_PX = 36.0


@dataclass
class _LigandDrawing:
    svg: str  # RDKit's <path> elements, in drawing pixels
    atom_xy: Dict[int, np.ndarray]  # input atom index -> drawing position
    symbols: Dict[int, np.ndarray]  # input atom index -> [[x0, y0], [x1, y1]] of its text
    bonds: List[Tuple[int, int]]
    rings: List[set]  # input atom indices
    atom_xyz: Dict[int, np.ndarray]  # input atom index -> position in the pose
    project: object  # (n, 3) protein coordinates -> (n, 2) drawing positions


def _rgb(color: str) -> Tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))


def _symbol_boxes(svg: str) -> Dict[int, np.ndarray]:
    """Bounding boxes of the atom symbols, which RDKit draws as outlines."""
    points: Dict[int, list] = {}
    for index, outline in re.findall(r"<path class='atom-(\d+)' d='([^']*)'", svg):
        numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", outline)]
        points.setdefault(int(index), []).extend(zip(numbers[::2], numbers[1::2]))
    return {
        i: np.array([np.min(p, axis=0), np.max(p, axis=0)]) for i, p in points.items()
    }


def _draw_ligand(ligand_mol) -> _LigandDrawing:
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Geometry import Point2D

    tagged = Chem.Mol(ligand_mol)
    for atom in tagged.GetAtoms():
        atom.SetIntProp("_diagram_idx", atom.GetIdx())
    mol = Chem.RemoveHs(tagged)
    original = [a.GetIntProp("_diagram_idx") for a in mol.GetAtoms()]
    # Drop everything from the file that RDKit might draw as text (aliases, notes,
    # S-group data): only element symbols may appear.
    for atom in mol.GetAtoms():
        for prop in atom.GetPropNames(includePrivate=True, includeComputed=False):
            if prop != "_CIPCode":
                atom.ClearProp(prop)
        atom.SetAtomMapNum(0)
    for bond in mol.GetBonds():
        for prop in bond.GetPropNames(includePrivate=True, includeComputed=False):
            bond.ClearProp(prop)
    Chem.ClearMolSubstanceGroups(mol)

    xyz = mol.GetConformer().GetPositions()
    rdDepictor.Compute2DCoords(mol, canonOrient=True, clearConfs=True)
    flat = mol.GetConformer().GetPositions()[:, :2]

    # Look at the pose along its thinnest direction, from whichever side matches the
    # 2D drawing better, and rotate that view onto the drawing.
    center3, center2 = xyz.mean(axis=0), flat.mean(axis=0)
    _, _, axes = np.linalg.svd(np.vstack([xyz - center3, np.zeros((3, 3))]))
    best = None
    for side in (1.0, -1.0):
        view = axes[:2].T * np.array([1.0, side])
        u, _, vt = np.linalg.svd(((xyz - center3) @ view).T @ (flat - center2))
        turn = u @ np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0]) @ vt
        error = (((xyz - center3) @ view @ turn - (flat - center2)) ** 2).sum()
        if best is None or error < best[0]:
            best = (error, view @ turn)
    matrix = best[1]

    size = np.ptp(flat, axis=0) / 1.5 * _BOND_PX + 120
    drawer = rdMolDraw2D.MolDraw2DSVG(int(size[0]), int(size[1]))
    options = drawer.drawOptions()
    options.fixedBondLength = _BOND_PX
    options.bondLineWidth = 2
    options.clearBackground = False
    options.padding = 0.02
    options.fixedFontSize = 17
    options.updateAtomPalette(
        {
            -1: _rgb(_INK),
            0: _rgb(_INK),
            1: _rgb(_INK),
            6: _rgb(_INK),
            7: _rgb("#2F45D3"),
            8: _rgb("#C42B1C"),
            9: _rgb("#1C6B5E"),
            15: _rgb("#85441A"),
            16: _rgb("#7E6117"),
            17: _rgb("#1C6B5E"),
            35: _rgb("#85441A"),
            53: _rgb("#7A3FA8"),
        }
    )
    # No chiral hydrogens: RDKit would append them as atoms `original` does not know.
    options.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(rdMolDraw2D.PrepareMolForDrawing(mol, addChiralHs=False))
    drawer.FinishDrawing()
    text = drawer.GetDrawingText()
    body = text[text.index("<!-- END OF HEADER -->") + 22 : text.rindex("</svg>")]

    def to_px(point) -> np.ndarray:
        p = drawer.GetDrawCoords(Point2D(float(point[0]), float(point[1])))
        return np.array([p.x, p.y])

    origin = to_px((0, 0))
    basis = np.array([to_px((1, 0)) - origin, to_px((0, 1)) - origin])

    def project(points: np.ndarray) -> np.ndarray:
        planar = (np.atleast_2d(points) - center3) @ matrix + center2
        return planar @ basis + origin

    return _LigandDrawing(
        svg=body.strip(),
        atom_xy={o: flat[i] @ basis + origin for i, o in enumerate(original)},
        symbols={original[i]: box for i, box in _symbol_boxes(body).items()},
        bonds=[
            (original[b.GetBeginAtomIdx()], original[b.GetEndAtomIdx()])
            for b in mol.GetBonds()
        ],
        rings=[{original[i] for i in ring} for ring in mol.GetRingInfo().AtomRings()],
        atom_xyz={o: xyz[i] for i, o in enumerate(original)},
        project=project,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Layout
# ═══════════════════════════════════════════════════════════════════════════

_LABEL_PX = 16.0
_NAME_PX = 14.0
_CHAR_W = 0.61  # advance width of the monospace stack, in em
_GLYPH_H = 30.0
_GLYPH_GAP = 12.0
_LIGAND_GAP = 20.0
_GRID = 12.0


@dataclass
class _Curve:
    """An open curve along the ligand outline where residues touch it."""

    points: np.ndarray  # (n, 2)
    outward: np.ndarray  # (n, 2): unit vectors away from the ligand
    atoms: set  # ligand atoms it runs along
    residues: List[int]  # indices into Detection.residues, those named here


@dataclass
class Glyph:
    """A placed residue. ``center`` and ``half`` (half width, half height) in px.

    Either an outlined label with lines to the ligand, or, with ``curve``, a plain name
    beside that pocket curve.
    """

    residue: ResidueContacts
    half: np.ndarray
    anchors: np.ndarray  # (contacts, 2): where each line starts on the ligand
    targets: np.ndarray  # (contacts, 2): where the 3D pose puts the residue atoms
    center: Optional[np.ndarray] = None
    room: float = 64.0  # wanted length of a line
    curve: Optional[_Curve] = None
    middle: Optional[np.ndarray] = None  # of the part of the curve this residue touches

    @property
    def curve_gap(self) -> float:
        return float(_gap_to(self.center[None], self.half, self.curve.points).min())


@dataclass
class Layout:
    drawing: _LigandDrawing
    glyphs: List[Glyph]
    names: List[Glyph]
    curves: List[_Curve]

    @property
    def ink(self) -> np.ndarray:
        """Points that cover the ligand and the pocket curves."""
        return np.vstack([_ligand_ink(self.drawing), *(c.points for c in self.curves)])


def _glyph_half(residue: ResidueContacts) -> np.ndarray:
    shape = RESIDUE_STYLES[residue.residue_class].shape
    extra = {"plus": 38, "minus": 38, "hexagon": 34, "ellipse": 34}.get(shape, 24)
    return np.array(
        [(len(residue.label) * _LABEL_PX * _CHAR_W + extra) / 2, _GLYPH_H / 2]
    )


def _crossings(starts, ends, seg_a, seg_b) -> np.ndarray:
    """Count, per line start->end (n, 2), how many segments a->b (m, 2) it crosses."""
    if len(seg_a) == 0:
        return np.zeros(len(ends))

    def side(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (
            q[..., 1] - p[..., 1]
        ) * (r[..., 0] - p[..., 0])

    s, e = starts[:, None, :], ends[:, None, :]
    a, b = seg_a[None, :, :], seg_b[None, :, :]
    hit = (side(s, e, a) * side(s, e, b) < 0) & (side(a, b, s) * side(a, b, e) < 0)
    return hit.sum(axis=1)


def _samples(start, end, count=14) -> np.ndarray:
    """Points along start->end; broadcasts to (..., count, 2)."""
    t = np.linspace(0.08, 0.97, count)[:, None]
    return np.asarray(start)[..., None, :] * (1 - t) + np.asarray(end)[..., None, :] * t


def _gap_to(boxes: np.ndarray, half: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(n, m) distances from boxes centred on ``boxes`` (n, 2) to ``points`` (m, 2)."""
    gap = np.maximum(np.abs(boxes[:, None] - points[None]) - half, 0)
    return np.linalg.norm(gap, axis=-1)


def _place_glyphs(
    glyphs: List[Glyph],
    atoms: np.ndarray,
    ink: np.ndarray,
    bonds: np.ndarray,
    curves: List[_Curve],
    names_first: bool,
    cache: dict,
) -> float:
    """Choose ``center`` for every glyph; returns the summed cost of the result.

    ``ink`` is points covering the ligand drawing.

    Not overlapping another glyph or the ligand is a hard rule; short lines, the
    direction seen in 3D, and uncrossed lines are preferences. Each glyph takes the
    cheapest free point of a grid, then a few sweeps re-place each one given the others.
    ``cache`` carries the costs that do not change over to the next call.
    """
    seg_a, seg_b = bonds[:, 0], bonds[:, 1]
    curve_points = np.vstack([np.zeros((0, 2)), *(c.points for c in curves)])
    pieces = [np.stack([c.points[:-2:2], c.points[2::2]], axis=1) for c in curves]
    curve_a, curve_b = np.vstack([np.zeros((0, 2, 2)), *pieces]).transpose(1, 0, 2)
    low, high = ink.min(axis=0), ink.max(axis=0)
    middle = (low + high) / 2

    def name_options(name: Glyph, margin: float) -> Tuple[np.ndarray, np.ndarray]:
        """Grid points on the outer side of the name's curve, and their cost."""
        own = name.curve.points
        start = own.min(axis=0) - name.half - margin
        stop = own.max(axis=0) + name.half + margin
        grid = np.stack(
            np.meshgrid(*(np.arange(a, b, 7.0) for a, b in zip(start, stop))), axis=-1
        ).reshape(-1, 2)
        reach = _gap_to(grid, name.half, own)
        grid, reach = grid[reach.min(axis=1) >= 5], reach[reach.min(axis=1) >= 5]
        closest = reach.argmin(axis=1)
        foot, reach = own[closest], reach.min(axis=1)
        outside = ((grid - foot) * name.curve.outward[closest]).sum(axis=1) > 0
        outside &= reach <= margin
        grid, foot, reach = grid[outside], foot[outside], reach[outside]
        clear = _gap_to(grid, name.half, ink).min(axis=1, initial=np.inf) >= 14
        others = [c.points for c in curves if c is not name.curve]
        cost = 2 * (np.maximum(reach - 7, 0) / 12) ** 1.3
        # Away from the atoms this residue touches.
        cost += np.maximum(np.linalg.norm(grid - name.middle, axis=1) - 40, 0) / 35
        # Something else in between, or another curve nearly as close: easily misread.
        cost += 5 * _crossings(grid, foot, seg_a, seg_b)
        if others:
            gap = _gap_to(grid, name.half, np.vstack(others)).min(axis=1)
            clear &= gap >= 5
            cost += 4 * (gap < 1.5 * reach)
            cost += 2 * _crossings(grid, foot, curve_a, curve_b)
        return grid[clear], cost[clear]

    def own_options(glyph: Glyph, margin: float) -> Tuple[np.ndarray, np.ndarray]:
        """Grid points clear of the ligand, and their cost ignoring other residues."""
        key = (id(glyph), glyph.room, margin)
        if key in cache:
            return cache[key]
        if glyph.curve is not None:
            cache[key] = name_options(glyph, margin)
            return cache[key]
        xs = np.arange(low[0] - margin, high[0] + margin + _GRID, _GRID)
        ys = np.arange(low[1] - margin, high[1] + margin + _GRID, _GRID)
        grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        grid = grid[_gap_to(grid, glyph.half, ink).min(axis=1) >= _LIGAND_GAP]
        if len(curve_points):
            grid = grid[_gap_to(grid, glyph.half, curve_points).min(axis=1) >= 10]

        # Keep the picture compact, height more than width (cards are landscape).
        over = np.maximum(np.abs(grid - middle) + glyph.half - (high - low) / 2, 0)
        cost = over[:, 0] / 160 + over[:, 1] / 110
        weight = 1 / len(glyph.anchors)
        for contact, anchor, target in zip(
            glyph.residue.contacts, glyph.anchors, glyph.targets
        ):
            offset = grid - anchor
            length = np.linalg.norm(np.maximum(np.abs(offset) - glyph.half, 0), axis=1)
            # Room for the arrow head and the numbers.
            least = glyph.room
            cost += weight * (np.maximum(length - least - 16, 0) / 45) ** 1.3
            cost += 2 * np.maximum(least - length, 0) / 12
            wanted = target - anchor
            reach = np.linalg.norm(wanted)
            if reach > 1:
                cosine = (offset @ wanted) / (
                    np.linalg.norm(offset, axis=1) * reach + 1e-9
                )
                # A contact straight above the drawing plane has no 2D direction.
                cost += weight * 1.5 * min(reach / 60, 1) * (1 - cosine)
            starts = np.broadcast_to(anchor, grid.shape)
            apart = (
                np.minimum(
                    np.linalg.norm(seg_a - anchor, axis=1),
                    np.linalg.norm(seg_b - anchor, axis=1),
                )
                > 1
            )
            cost += 4 * _crossings(starts, grid, seg_a[apart], seg_b[apart])
            cost += 2.5 * _crossings(starts, grid, curve_a, curve_b)
            others = atoms[np.linalg.norm(atoms - anchor, axis=1) > 1]
            path = _samples(starts, grid)
            near = np.linalg.norm(path[:, :, None] - others[None, None], axis=-1)
            cost += 3 * (near.min(axis=1, initial=np.inf) < 13).sum(axis=1)
        cache[key] = grid, cost
        return cache[key]

    def best_spot(glyph: Glyph, others: List[Glyph]) -> Tuple[np.ndarray, float]:
        margin = 170.0 if glyph.curve is None else 50.0
        while True:
            grid, cost = own_options(glyph, margin)
            free = np.ones(len(grid), dtype=bool)
            for other in others:
                apart = np.abs(grid - other.center) - glyph.half - other.half
                names = (glyph.curve is not None) + (other.curve is not None)
                # Names side by side need a wide gap, or they read as one.
                free &= (apart >= (_GLYPH_GAP, 9.0, (16.0, 2.0))[names]).any(axis=1)
            if free.any():
                break
            margin += 120.0 if glyph.curve is None else 50.0
        grid, cost = grid[free], cost[free].copy()
        if others:
            line_a = np.vstack([o.anchors for o in others])
            line_b = np.vstack(
                [np.broadcast_to(o.center, o.anchors.shape) for o in others]
            )
            # This glyph sitting on somebody else's line, or, where a label found no spot
            # in an earlier attempt, next to it.
            margin = np.concatenate(
                [np.full(len(o.anchors), 8 + min(o.room - 64, 44) / 2) for o in others]
            )
            covered = np.abs(grid[:, None, None] - _samples(line_a, line_b)[None])
            covered -= glyph.half + margin[:, None, None]
            covered = (covered < 0).all(axis=-1).any(axis=-1)
            cost += 6 * covered.sum(axis=1)
            for anchor in glyph.anchors:
                starts = np.broadcast_to(anchor, grid.shape)
                path = _samples(starts, grid)
                apart = np.linalg.norm(line_a - anchor, axis=1) > 1
                cost += 3 * _crossings(starts, grid, line_a[apart], line_b[apart])
                for other in others:
                    inside = np.abs(path - other.center) < other.half + 8
                    cost += 6 * inside.all(axis=-1).any(axis=-1)
        return grid[int(np.argmin(cost))], float(cost.min())

    # Directional interactions first: they matter most and need the shortest lines. Or the
    # names, which have less choice; the caller tries both.
    order = sorted(
        glyphs,
        key=lambda g: (-1 if names_first else len(LINE_STYLES), 0.0)
        if g.curve is not None
        else (
            list(LINE_STYLES).index(g.residue.contacts[0].kind),
            g.residue.contacts[0].distance,
        ),
    )
    placed: List[Glyph] = []
    for glyph in order:
        glyph.center, _ = best_spot(glyph, placed)
        placed.append(glyph)
    for _ in range(3):
        moved, total = False, 0.0
        for glyph in order:
            spot, cost = best_spot(glyph, [g for g in order if g is not glyph])
            moved |= bool(np.abs(spot - glyph.center).max() > 1e-6)
            glyph.center = spot
            total += cost
        if not moved:
            break
    return total


def _ligand_ink(drawing: _LigandDrawing) -> np.ndarray:
    """Points that cover the ligand drawing: atoms, bonds and atom symbols."""
    parts = [np.array(list(drawing.atom_xy.values()))]
    for a, b in drawing.bonds:
        parts.append(_samples(drawing.atom_xy[a], drawing.atom_xy[b], 6))
    for (x0, y0), (x1, y1) in drawing.symbols.values():
        parts.append(np.array([(x0, y0), (x0, y1), (x1, y0), (x1, y1)]))
    return np.vstack(parts)


def _outlines(drawing: _LigandDrawing) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Smooth closed lines around the ligand drawing, ``_CURVE_OFFSET`` away from it.

    One per fragment: (points, outward unit vectors, nearest atom), evenly spaced.
    """
    from contourpy import contour_generator  # comes with matplotlib
    from scipy.ndimage import gaussian_filter1d

    ink = _ligand_ink(drawing)
    reach, cell = _CURVE_OFFSET + 10, 3.0
    low, high = ink.min(axis=0) - reach - cell, ink.max(axis=0) + reach + 2 * cell
    xs, ys = np.arange(low[0], high[0], cell), np.arange(low[1], high[1], cell)
    field = np.full((len(ys), len(xs)), reach)

    def stamp(corner_a, corner_b, distance):
        window = []
        for axis, values in ((1, ys), (0, xs)):
            ends = corner_a[axis] - reach, corner_b[axis] + reach
            window.append(slice(*np.searchsorted(values, ends)))
        x, y = np.meshgrid(xs[window[1]], ys[window[0]])
        part = field[tuple(window)]
        np.minimum(part, distance(np.stack([x, y], axis=-1)), out=part)

    for a, b in [*drawing.bonds, *((i, i) for i in drawing.atom_xy)]:
        a, b = drawing.atom_xy[a], drawing.atom_xy[b]

        def to_segment(p, a=a, d=b - a):
            t = np.clip((p - a) @ d / max(d @ d, 1e-9), 0, 1)
            return np.linalg.norm(p - a - t[..., None] * d, axis=-1)

        stamp(np.minimum(a, b), np.maximum(a, b), to_segment)
    for box in drawing.symbols.values():

        def to_box(p, middle=box.mean(axis=0), half=np.ptp(box, axis=0) / 2):
            gap = np.maximum(np.abs(p - middle) - half, 0)
            return np.linalg.norm(gap, axis=-1) + 6

        stamp(box[0], box[1], to_box)

    loops = []
    for loop in contour_generator(xs, ys, field).lines(_CURVE_OFFSET):
        x, y = loop[:-1].T
        area = (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2
        loops.append((area, loop))
    sign = np.sign(max(loops, key=lambda item: abs(item[0]))[0])
    atoms = np.array(list(drawing.atom_xy))
    places = np.array(list(drawing.atom_xy.values()))
    result = []
    for area, loop in loops:
        if area * sign <= 0:
            continue  # the inside of a large ring
        along = np.r_[0, np.linalg.norm(np.diff(loop, axis=0), axis=1).cumsum()]
        count = max(int(along[-1] / _CURVE_STEP), 12)
        at = np.linspace(0, along[-1], count, endpoint=False)
        points = np.stack([np.interp(at, along, c) for c in loop.T], axis=1)
        owner = atoms[np.linalg.norm(points[:, None] - places[None], axis=-1).argmin(1)]
        points = gaussian_filter1d(points, 9 / _CURVE_STEP, axis=0, mode="wrap")
        tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        outward = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1) * sign
        outward /= np.linalg.norm(outward, axis=1, keepdims=True) + 1e-9
        result.append((points, outward, owner))
    return result


def _runs(mask: np.ndarray) -> List[np.ndarray]:
    """Index arrays of the stretches of True in a closed sequence."""
    if mask.all():
        return [np.arange(len(mask))]
    if not mask.any():
        return []
    shift = int(np.argmin(mask))  # start on a False
    rolled = np.flatnonzero(np.roll(mask, -shift))
    parts = np.split(rolled, np.flatnonzero(np.diff(rolled) > 1) + 1)
    return [(part + shift) % len(mask) for part in parts]


def _residue_side(drawing: _LigandDrawing, contacts: List[Contact]) -> np.ndarray:
    """Unit vector in the drawing from the touched atoms towards the residue.

    The pose is mapped onto the drawing with the atoms around the contact only, because
    a folded ligand has no single view that fits its flat drawing everywhere.
    """
    touched = [c.ligand_atoms[0] for c in contacts]
    center = np.mean([drawing.atom_xyz[i] for i in touched], axis=0)
    by_distance = sorted(
        drawing.atom_xyz, key=lambda i: np.linalg.norm(drawing.atom_xyz[i] - center)
    )
    near = [
        i
        for rank, i in enumerate(by_distance)
        if rank < 4 or np.linalg.norm(drawing.atom_xyz[i] - center) < 4
    ]
    pose = np.array([drawing.atom_xyz[i] for i in near])
    flat = np.array([drawing.atom_xy[i] for i in near])
    fit = np.linalg.pinv(pose - pose.mean(axis=0), rcond=0.3) @ (flat - flat.mean(axis=0))
    offset = np.mean([c.residue_xyz for c in contacts], axis=0) - center
    side = offset @ fit
    if np.linalg.norm(side) < 8:  # straight above: take the outer side of the ligand
        middle = np.mean(list(drawing.atom_xy.values()), axis=0)
        side = np.mean([drawing.atom_xy[i] for i in touched], axis=0) - middle
    return side / (np.linalg.norm(side) or 1)


def _pocket_curves(
    detection: Detection, drawing: _LigandDrawing
) -> Tuple[List[_Curve], List[Glyph]]:
    """Curves for the hydrophobic contacts, and the (unplaced) residue names.

    Each residue marks the stretches of the ligand outline next to the atoms it touches,
    on its own side of the ligand if a name fits there. A stretch runs on past a single
    atom without contact if that takes no more than a bond length and no other interaction
    starts there; and it is at least 40 px long. Atoms on the far side of a ring whose near
    side is marked get no curve of their own. Stretches of different residues that overlap
    or meet become one curve.

    A residue is named once, at the stretch with most of its atoms, and again only at a
    curve that would have no name.
    """
    if not any(r.hydrophobic for r in detection.residues):
        return [], []
    busy = {
        c.ligand_atoms[0]
        for r in detection.residues
        for c in r.contacts
        if len(c.ligand_atoms) == 1
    }
    outlines = _outlines(drawing)
    ink = _ligand_ink(drawing)
    # Whether a name fits outside each outline point, rather than more of the ligand.
    half = np.array([32.0, 8.0])
    open_space = [
        _gap_to(points + outward * (np.abs(outward) @ half + 8)[:, None], half, ink).min(1)
        > 12
        for points, outward, _ in outlines
    ]

    def stretches(contacts: List[Contact]) -> List[Tuple[int, np.ndarray]]:
        """(outline, point indices) for one residue, the most important first."""
        atoms = {c.ligand_atoms[0] for c in contacts}
        side = _residue_side(drawing, contacts)
        options = []
        for loop, (points, outward, owner) in enumerate(outlines):
            mask = np.isin(owner, list(atoms))
            if mask.any():
                for gap in _runs(~mask):
                    between = set(owner[gap])
                    short = len(gap) * _CURVE_STEP <= _BOND_PX
                    if len(between) == 1 and not between & busy and short:
                        mask[gap] = True
            for run in _runs(mask):
                angle = np.unwrap(np.arctan2(*outward[run].T[::-1]))
                if np.ptp(angle) > np.radians(200):  # right around a ring or a chain end
                    facing = np.zeros(len(points), dtype=bool)
                    facing[run] = outward[run] @ side > -0.3
                    rest = np.zeros(len(points), dtype=bool)
                    rest[run] = ~facing[run]
                    options += [(loop, part) for part in _runs(facing) + _runs(rest)]
                else:
                    options.append((loop, run))
        result = []
        left = set(atoms)
        while left and options:

            def gain(option):
                loop, run = option
                _, outward, owner = outlines[loop]
                shown = [i for i in left if (owner[run] == i).sum() >= 3]
                if not shown:
                    return 0
                faces = (outward[run] @ side).mean()
                # The residue's side counts, unless a name would not fit there.
                return 6 + len(shown) + 2 * faces + 3 * open_space[loop][run].mean()

            best = max(options, key=gain)
            if gain(best) == 0:
                break
            options = [o for o in options if o is not best]
            shown = {i for i in left if (outlines[best[0]][2][best[1]] == i).sum() >= 3}
            result.append(best)
            behind = set().union(*(r for r in drawing.rings if r & shown))
            left -= shown | behind
        if left:
            # Atoms inside a fused system that the outline never comes next to.
            for atom in sorted(left):
                target = drawing.atom_xy[atom]
                gaps = [
                    np.linalg.norm(p - target, axis=1) - 8 * (n @ side)
                    for p, n, _ in outlines
                ]
                loop = int(np.argmin([g.min() for g in gaps]))
                middle = int(gaps[loop].argmin())
                result.append((loop, np.array([middle])))
        return result

    def widen(loop: int, run: np.ndarray) -> np.ndarray:
        """At least 40 px, to be visible as a curve."""
        count = len(outlines[loop][0])
        extra = max(int(np.ceil((40 / _CURVE_STEP - len(run)) / 2)), 0)
        return np.arange(run[0] - extra, run[0] + len(run) + extra) % count

    marks = {
        i: [(loop, widen(loop, run)) for loop, run in stretches(r.hydrophobic)]
        for i, r in enumerate(detection.residues)
        if r.hydrophobic
    }
    curves: List[_Curve] = []
    names: List[Glyph] = []
    parts = []
    for loop, (points, outward, owner) in enumerate(outlines):
        mask = np.zeros(len(points), dtype=bool)
        for where, run in itertools.chain(*marks.values()):
            if where == loop:
                mask[run] = True
        for gap in _runs(~mask):  # two ends this close would read as one curve
            if len(gap) * _CURVE_STEP < 12:
                mask[gap] = True
        for run in _runs(mask):
            if mask.all():
                run = run[:-6]  # stay an open curve
            parts.append((loop, run))
            curves.append(_Curve(points[run], outward[run], set(owner[run]), []))

    def add_name(residue: int, curve: int, run: np.ndarray) -> None:
        label = detection.residues[residue].label
        half = np.array([len(label) * _NAME_PX * _CHAR_W / 2, _NAME_PX / 2 + 1])
        none = np.zeros((0, 2))
        middle = outlines[parts[curve][0]][0][run[len(run) // 2]]
        curves[curve].residues.append(residue)
        names.append(
            Glyph(
                detection.residues[residue],
                half,
                anchors=none,
                targets=none,
                curve=curves[curve],
                middle=middle,
            )
        )

    def curve_of(loop: int, run: np.ndarray) -> int:
        shared = [
            (len(np.intersect1d(run, part)) if where == loop else 0)
            for where, part in parts
        ]
        return int(np.argmax(shared))

    for residue, found in marks.items():
        add_name(residue, curve_of(*found[0]), found[0][1])
    for residue, found in marks.items():
        for loop, run in found[1:]:
            curve = curve_of(loop, run)
            if not curves[curve].residues:
                add_name(residue, curve, run)
    return curves, names


def layout_diagram(detection: Detection, ligand_mol) -> Layout:
    drawing = _draw_ligand(ligand_mol)
    glyphs = []
    for residue in detection.residues:
        if not residue.contacts:
            continue
        anchors = np.array(
            [
                np.mean([drawing.atom_xy[i] for i in c.ligand_atoms], axis=0)
                for c in residue.contacts
            ]
        )
        targets = drawing.project(np.array([c.residue_xyz for c in residue.contacts]))
        glyphs.append(Glyph(residue, _glyph_half(residue), anchors, targets))
    curves, names = _pocket_curves(detection, drawing)
    layout = Layout(drawing, glyphs, names, curves)
    boxes = [*glyphs, *names]
    if not boxes:
        return layout
    atoms = np.array(list(drawing.atom_xy.values()))
    bonds = np.array(
        [[drawing.atom_xy[a], drawing.atom_xy[b]] for a, b in drawing.bonds]
    ).reshape(-1, 2, 2)

    # Where a label finds no good spot, give that residue longer lines and try again.
    ink, all_ink = _ligand_ink(drawing), layout.ink
    best, cache = None, {}
    for attempt in range(_LAYOUT_TRIES):
        cost = _place_glyphs(boxes, atoms, ink, bonds, curves, attempt % 2 == 0, cache)
        labels = _place_labels(
            _contact_lines(drawing, glyphs), boxes, all_ink, drawing
        )
        stray = {id(b.line.contact): b.stray for b in labels}
        missed, poor = [], set()
        for i, glyph in enumerate(glyphs):
            for contact in glyph.residue.contacts:
                if id(contact) not in stray:
                    missed.append(contact.kind)
                if stray.get(id(contact), True):
                    poor.add(i)
        # Two rows of names next to a curve are fine, further out is not.
        far = sum(name.curve_gap > 30 for name in names)
        score = (missed.count("hbond"), len(missed), 4 * (far + len(poor)) + cost)
        if best is None or score < best[0]:
            best = score, [g.center for g in boxes]
        # Attempts beyond the sixth are only worth it for a missing H-bond label.
        if attempt and not poor or attempt >= 5 and not best[0][0]:
            break
        for i in poor:
            glyphs[i].room += 22 if attempt < 3 else 40
    for box, center in zip(boxes, best[1]):
        box.center = center
    return layout


# ═══════════════════════════════════════════════════════════════════════════
#  SVG
# ═══════════════════════════════════════════════════════════════════════════


def _text(x, y, content, size, color=_INK, weight=500, anchor="middle") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{_MONO}" font-size="{size:g}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">'
        f"{escape(content)}</text>"
    )


def _shape(style: _ClassStyle, x: float, y: float, w: float, h: float) -> str:
    """The residue outline in the box centred on (x, y)."""
    paint = f'fill="{style.fill}" stroke="{style.stroke}" stroke-width="1.6"'
    left, top = x - w / 2, y - h / 2
    if style.shape == "ellipse":
        return f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{w/2:.1f}" ry="{h/2:.1f}" {paint}/>'
    if style.shape == "hexagon":
        cut = h * 0.36
        points = [
            (left, y),
            (left + cut, top),
            (left + w - cut, top),
            (left + w, y),
            (left + w - cut, top + h),
            (left + cut, top + h),
        ]
        joined = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        return f'<polygon points="{joined}" stroke-linejoin="round" {paint}/>'
    radius = h / 2 if style.shape == "capsule" else h * 0.17
    box = (
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{radius:.1f}" {paint}/>'
    )
    if style.shape in ("plus", "minus"):
        # A filled disc carrying the charge sign at the left edge.
        r = h * 0.27
        cx, arm = left + h * 0.42, r * 0.6
        sign = f"M{cx-arm:.1f} {y:.1f}H{cx+arm:.1f}"
        if style.shape == "plus":
            sign += f"M{cx:.1f} {y-arm:.1f}V{y+arm:.1f}"
        box += (
            f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{style.stroke}"/>'
            f'<path d="{sign}" stroke="{_SURFACE}" stroke-width="{r*0.3:.1f}" fill="none"/>'
        )
    return box


def _line_svg(style: _LineStyle, start, end) -> str:
    dash = f' stroke-dasharray="{style.dash}"' if style.dash else ""
    return (
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" '
        f'y2="{end[1]:.1f}" stroke="{style.color}" stroke-width="{style.width:g}"'
        f'{dash} stroke-linecap="butt"/>'
    )


def _arrow_svg(tip, direction, color, size=11.0) -> str:
    normal = np.array([-direction[1], direction[0]])
    back = tip - direction * size
    points = (tip, back + normal * size * 0.45, back - normal * size * 0.45)
    joined = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in points)
    return f'<polygon points="{joined}" fill="{color}"/>'


def _curve_svg(points: np.ndarray) -> str:
    """A smooth open line through ``points`` (Catmull-Rom spline as Bezier pieces)."""
    ends = np.vstack([points[:1], points, points[-1:]])
    d = "M{:.1f} {:.1f}".format(*points[0])
    for before, a, b, after in zip(ends, ends[1:], ends[2:], ends[3:]):
        handles = (a + (b - before) / 6, b - (after - a) / 6, b)
        d += "C" + " ".join(f"{x:.1f} {y:.1f}" for x, y in handles)
    return (
        f'<path d="{d}" fill="none" stroke="{_POCKET_GREEN}" stroke-width="2.4" '
        'stroke-linecap="round"/>'
    )


def _leave_box(point, unit, low, high) -> float:
    """How far to go from ``point`` (inside low..high) along ``unit`` to get out."""
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(unit > 0, (high - point) / unit, (low - point) / unit)
    steps = steps[np.abs(unit) > 1e-9]
    return max(float(steps.min()), 0.0) if len(steps) else 0.0


def _legend(detection: Detection, width: float) -> Tuple[List[str], float]:
    """Legend entries for what is drawn, wrapped to ``width``. Origin at (0, 0)."""
    kinds = {c.kind for r in detection.residues for c in r.contacts}
    classes = {r.residue_class for r in detection.residues if r.contacts}
    size, row = 13.0, 24.0
    parts: List[str] = []
    y = row / 2

    def flow(caption, entries):
        nonlocal y
        parts.append(_text(0, y + 4.5, caption, size, _INK, 500, "start"))
        indent = x = 9 * size * _CHAR_W + 8
        for label, swatch_width, swatch in entries:
            entry = swatch_width + 8 + len(label) * size * _CHAR_W
            if x > indent and x + entry > width:
                x, y = indent, y + row
            parts.append(swatch(x, y))
            parts.append(
                _text(x + swatch_width + 8, y + 4.5, label, size, _INK2, 400, "start")
            )
            x += entry + 22
        y += row

    def line_swatch(kind):
        style = LINE_STYLES[kind]

        def draw(x, y):
            end = x + (27 if kind == "hbond" else 36)
            out = _line_svg(style, (x, y), (end, y))
            if kind == "hbond":
                tip = np.array([x + 36, y])
                out += _arrow_svg(tip, np.array([1.0, 0.0]), style.color, 10)
            return out

        return draw

    def class_swatch(name):
        return lambda x, y: _shape(RESIDUE_STYLES[name], x + 14, y, 28, 15)

    def curve_swatch(x, y):
        bend = np.linspace(0, 2 * np.pi, 13)
        return _curve_svg(np.stack([x + bend * 36 / 6.2832, y - 5 * np.sin(bend)], 1))

    contacts = [
        (s.label, 36, line_swatch(k)) for k, s in LINE_STYLES.items() if k in kinds
    ]
    if any(r.hydrophobic for r in detection.residues):
        contacts.append(("Hydrophobic contact (pocket)", 36, curve_swatch))
    flow("Contacts", contacts)
    if classes:
        flow(
            "Residues",
            [
                (s.label, 28, class_swatch(k))
                for k, s in RESIDUE_STYLES.items()
                if k in classes
            ],
        )

    notes = []
    hbonds = [c for r in detection.residues for c in r.contacts if c.kind == "hbond"]
    if hbonds:
        notes.append(
            "H-bond: donor–acceptor distance and donor–H···acceptor angle "
            f"(≤\u00a0{HBOND_MAX_DISTANCE:g}\u00a0Å, ≥\u00a0{HBOND_MIN_ANGLE}°)."
        )
    if any(c.estimated for c in hbonds):
        notes.append("~angle: hydrogen not in the file, best angle it can reach.")
    if detection.skipped:
        shown = ", ".join(detection.skipped[:4])
        more = len(detection.skipped) - 4
        notes.append(f"Not analysed: {shown}{f' +{more} more' if more > 0 else ''}.")
    # Wrap the notes by word so that they never widen the picture.
    line = ""
    for word in " ".join(notes).split(" "):  # not at no-break spaces
        if line and (len(line) + 1 + len(word)) * 12 * _CHAR_W > width:
            parts.append(_text(0, y + 4, line, 12, _INK2, 400, "start"))
            y, line = y + 18, word
        else:
            line = f"{line} {word}".strip()
    if line:
        parts.append(_text(0, y + 4, line, 12, _INK2, 400, "start"))
        y += 18
    return parts, y


def _measures(contact: Contact) -> List[str]:
    """The numbers printed next to a contact, one per line."""
    lines = [f"{contact.distance:.1f} Å"]
    if contact.angle is not None:
        lines.append(f"{'~' * contact.estimated}{contact.angle:.0f}°")
    return lines


def _describe(detection: Detection) -> str:
    names = {
        "hbond": "hydrogen bond",
        "ionic": "salt bridge",
        "metal": "metal contact",
        "halogen": "halogen bond",
        "pistack": "pi-stacking",
        "cationpi": "cation-pi",
        "hydrophobic": "hydrophobic",
    }
    return "; ".join(
        f"{r.label}: "
        + ", ".join(
            " ".join([names[c.kind], *_measures(c)])
            for c in r.contacts
            + sorted(r.hydrophobic, key=lambda c: c.distance)[:1]
        )
        for r in detection.residues
    )


@dataclass
class _ContactLine:
    contact: Contact
    start: np.ndarray  # at the ligand
    end: np.ndarray  # at the residue

    @property
    def unit(self) -> np.ndarray:
        return (self.end - self.start) / (np.linalg.norm(self.end - self.start) or 1)

    @property
    def arrow(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(tip, direction) of the arrow head at the acceptor."""
        if self.contact.donor == "ligand":
            return self.end, self.unit
        if self.contact.donor == "residue":
            return self.start, -self.unit
        return None

    def svg(self) -> str:
        style, start, end = LINE_STYLES[self.contact.kind], self.start, self.end
        out = ""
        if self.arrow:
            out = _arrow_svg(*self.arrow, style.color)
            if self.contact.donor == "ligand":
                end = end - self.unit * 9
            else:
                start = start + self.unit * 9
        if len(self.contact.ligand_atoms) > 1:  # from the middle of a ring
            x, y = self.start
            out += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{style.color}"/>'
        return _line_svg(style, start, end) + out


def _contact_lines(drawing: _LigandDrawing, glyphs: List[Glyph]) -> List[_ContactLine]:
    result = []
    for glyph in glyphs:
        contacts = glyph.residue.contacts
        for i, (contact, anchor) in enumerate(zip(contacts, glyph.anchors)):
            # Two contacts between the same atom and residue run side by side.
            twins = [
                j
                for j in range(len(contacts))
                if np.linalg.norm(glyph.anchors[j] - anchor) < 1
            ]
            unit = glyph.center - anchor
            unit = unit / (np.linalg.norm(unit) or 1)
            shift = (twins.index(i) - (len(twins) - 1) / 2) * 11
            side = np.array([-unit[1], unit[0]]) * shift
            # The first of them, an H-bond if any, runs on the outside, where there is
            # room for its label.
            if side @ (glyph.anchors.mean(axis=0) - anchor) * shift < 0:
                side = -side
            start, end = anchor + side, glyph.center + side
            if len(contact.ligand_atoms) == 1:
                box = drawing.symbols.get(contact.ligand_atoms[0])
                if box is None:
                    start = start + unit * 7
                else:
                    start = start + unit * _leave_box(
                        start, unit, box[0] - 4, box[1] + 4
                    )
            end = end - unit * _leave_box(
                end, -unit, glyph.center - glyph.half - 3, glyph.center + glyph.half + 3
            )
            result.append(_ContactLine(contact, start, end))
    return result


@dataclass
class _Label:
    line: _ContactLine
    center: np.ndarray
    half: np.ndarray
    stray: bool  # nearer to another line than to its own

    def svg(self) -> str:
        (x, y), (w, h) = self.center, self.half
        rows = _measures(self.line.contact)
        color = LINE_STYLES[self.line.contact.kind].color
        # The plate interrupts the line when the label had to go onto it.
        plate = (
            f'<rect x="{x-w:.1f}" y="{y-h:.1f}" width="{2*w:.1f}" height="{2*h:.1f}" '
            f'fill="{_SURFACE}"/>'
        )
        first = y + 4.5 - (len(rows) - 1) * _LABEL_ROW / 2
        return plate + "".join(
            _text(x, first + i * _LABEL_ROW, row, 13, color)
            for i, row in enumerate(rows)
        )


def _place_labels(
    lines: List[_ContactLine],
    glyphs: List[Glyph],
    ink: np.ndarray,
    drawing: _LigandDrawing,
) -> List[_Label]:
    """Put the numbers next to their lines, clear of everything else.

    Best is beside the middle of the line; then along it, further out, or on the line
    itself. A label without any free spot is left out. Hydrogen bonds choose first, and
    among them the one with the fewest free spots.
    """
    rings = []
    for ring in drawing.rings:
        corners = np.array([drawing.atom_xy[i] for i in ring])
        middle = corners.mean(axis=0)
        rings.append((middle, np.linalg.norm(corners - middle, axis=1).min()))
    paths = []
    for line in lines:
        points = _samples(line.start, line.end, 60)
        if line.arrow:
            tip, direction = line.arrow
            wing = np.array([-direction[1], direction[0]]) * 5
            points = np.vstack([points, tip - direction * 11 + [wing, -wing]])
        paths.append(points)

    def options(index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spots free of all but labels, best first; which are stray; the label size."""
        line = lines[index]
        rows = _measures(line.contact)
        half = np.array(
            [
                max(map(len, rows)) * 13 * _CHAR_W / 2 + 1,
                (len(rows) - 1) * _LABEL_ROW / 2 + 6.5,
            ]
        )
        normal = np.array([-line.unit[1], line.unit[0]])
        beside = np.abs(normal) @ half + 4
        spots, cost, on_line = [], [], []
        for t in np.linspace(0.1, 0.9, 33):
            middle = line.start * (1 - t) + line.end * t
            for extra in (None, 0, 4, 8, 13, 18, 24):
                for sign in (-1, 1) if extra is not None else (0,):
                    spots.append(middle + sign * normal * (beside + (extra or 0)))
                    cost.append(60 * abs(t - 0.5) + (30 if extra is None else 2 * extra))
                    on_line.append(extra is None)
        spots, cost, on_line = np.array(spots), np.array(cost), np.array(on_line)

        def clear(points, margin):
            return (np.abs(points[None] - spots[:, None]) >= half + margin).any(-1).all(1)

        free, stray = clear(ink, 5), np.zeros(len(spots), dtype=bool)
        for glyph in glyphs:
            free &= (np.abs(spots - glyph.center) >= half + glyph.half + 2).any(axis=1)
        if len(line.contact.ligand_atoms) == 1:  # inside a ring it would mean the ring
            for middle, radius in rings:
                free &= np.linalg.norm(spots - middle, axis=1) >= radius
        reach = np.linalg.norm(
            np.maximum(np.abs(paths[index][None] - spots[:, None]) - half, 0), axis=-1
        ).min(axis=1)
        for other, path in enumerate(paths):
            if other != index:
                free &= clear(path, 1)
                gap = np.maximum(np.abs(path[None] - spots[:, None]) - half, 0)
                # Nearer to another line than to its own is easily misread, and in the
                # same colour it is simply wrong.
                nearer = np.linalg.norm(gap, axis=-1).min(axis=1) < reach
                if lines[other].contact.kind == line.contact.kind:
                    free &= ~nearer
                stray |= nearer
        # Its own line may run behind it, but must stay visible on both sides.
        ends = np.array([line.start, line.end])
        if line.arrow:
            ends = np.vstack([ends, paths[index][-2:]])
        free &= np.where(on_line, clear(ends, 6), clear(paths[index], 1))
        cost = cost + 100 * stray
        order = np.argsort(cost[free], kind="stable")
        return spots[free][order], stray[free][order], half

    choices = {i: options(i) for i in range(len(lines))}
    placed: Dict[int, _Label] = {}
    while choices:
        for i, (spots, stray, half) in choices.items():
            free = np.ones(len(spots), dtype=bool)
            for label in placed.values():
                apart = np.abs(spots - label.center) - half - label.half
                free &= (apart >= (8, 5)).any(axis=1)
            choices[i] = spots[free], stray[free], half
        pick = min(
            choices,
            key=lambda i: (lines[i].contact.kind != "hbond", len(choices[i][0]), i),
        )
        spots, stray, half = choices.pop(pick)
        if len(spots):
            placed[pick] = _Label(lines[pick], spots[0], half, bool(stray[0]))
    return [placed[i] for i in sorted(placed)]


def _tie_svg(name: Glyph, others: list, ink: np.ndarray) -> str:
    """A hairline from a name to its curve, for when that is not obvious."""

    def cost(end):
        start = np.clip(end, name.center - name.half, name.center + name.half)
        path = _samples(start, end, 40)
        blocked = sum(
            (np.abs(path - b.center) < b.half + 1.5).all(axis=1).any() for b in others
        )
        blocked += (np.abs(path[:, None] - ink[None]) < 7).all(axis=-1).any()
        return blocked, np.linalg.norm(end - start)

    end = min(name.curve.points, key=cost)
    start = np.clip(end, name.center - name.half, name.center + name.half)
    return (
        f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{end[0]:.1f}" '
        f'y2="{end[1]:.1f}" stroke="{_POCKET_GREEN}" stroke-width="1"/>'
    )


def _compose_svg(detection: Detection, layout: Layout) -> str:
    drawing, glyphs, names, ink = layout.drawing, layout.glyphs, layout.names, layout.ink
    lines = _contact_lines(drawing, glyphs)
    labels = _place_labels(lines, [*glyphs, *names], ink, drawing)

    residues: List[str] = []
    for glyph in glyphs:
        style = RESIDUE_STYLES[glyph.residue.residue_class]
        (x, y), (w, h) = glyph.center, glyph.half * 2
        residues.append(_shape(style, x, y, w, h))
        nudge = 7 if style.shape in ("plus", "minus") else 0
        residues.append(_text(x + nudge, y + 5.5, glyph.residue.label, _LABEL_PX))

    for name in names:
        x, y = name.center
        gaps = [
            _gap_to(name.center[None], name.half, c.points).min() for c in layout.curves
        ]
        if name.curve_gap > min(30, min(gaps) + 0.1):
            others = [b for b in (*glyphs, *names, *labels) if b is not name]
            residues.append(_tie_svg(name, others, _ligand_ink(drawing)))
        residues.append(_text(x, y + 5, name.residue.label, _NAME_PX, _POCKET_GREEN))

    boxes = [*glyphs, *names, *labels]
    low = np.min([ink.min(axis=0) - 6, *(b.center - b.half for b in boxes)], axis=0)
    high = np.max([ink.max(axis=0) + 6, *(b.center + b.half for b in boxes)], axis=0)
    pad = 14.0
    width = max(high[0] - low[0], 440.0)
    left = (low[0] + high[0]) / 2 - width / 2
    legend, legend_height = _legend(detection, width)
    top, rule = low[1] - pad, high[1] + 18
    total_w = width + 2 * pad
    total_h = rule + 8 + legend_height + pad - top

    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.0f}" '
            f'height="{total_h:.0f}" viewBox="{left-pad:.1f} {top:.1f} '
            f'{total_w:.1f} {total_h:.1f}" role="img">',
            "<title>2D protein-ligand interactions</title>",
            f"<desc>{escape(_describe(detection))}</desc>",
            f'<rect x="{left-pad:.1f}" y="{top:.1f}" width="{total_w:.1f}" '
            f'height="{total_h:.1f}" fill="{_SURFACE}"/>',
            "<g>",
            *(
                _curve_svg(c.points[np.r_[0 : len(c.points) - 2 : 4, -1]])
                for c in layout.curves
            ),
            "</g><g>",
            *(line.svg() for line in lines),
            "</g><g>",
            *(label.svg() for label in labels),
            "</g><g>",
            drawing.svg,
            "</g><g>",
            *residues,
            "</g>",
            f'<path d="M{left:.1f} {rule:.1f}h{width:.1f}" stroke="{_LINE}" fill="none"/>',
            f'<g transform="translate({left:.1f} {rule+8:.1f})">',
            *legend,
            "</g>",
            "</svg>",
        ]
    )


def render_interaction_diagram(protein_path: str, ligand_mol) -> Optional[str]:
    """Return the diagram as SVG text, or ``None`` if there are no interactions.

    Raises :class:`DiagramError` with a message for the user when it cannot be made.
    """
    detection = detect_interactions(protein_path, ligand_mol)
    if not detection.residues:
        if detection.skipped:
            raise DiagramError(
                "No interactions were found, but these nearby residues could not be "
                f"analysed: {', '.join(detection.skipped[:8])}."
            )
        return None
    return _compose_svg(detection, layout_diagram(detection, ligand_mol))
