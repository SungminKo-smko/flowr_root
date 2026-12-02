"""RDKit-only stand-ins for the OpenEye ROCS overlays in :mod:`flowr.util.sampling.openeye`.

That module needs a commercial OpenEye licence and OpenEye's own package index, so on an
install without one it cannot even be imported. These two functions take the same arguments
and return the same dict keys, built on RDKit's Gaussian shape alignment
(:mod:`rdkit.Chem.rdShapeAlign`), which is the same *family* of method as ROCS: both
represent each atom as a Gaussian and maximise the overlap volume.

WHAT IS AND IS NOT THE SAME
---------------------------
The numbers are NOT interchangeable with ROCS's, and a cutoff tuned on ROCS output should be
re-tuned here:

* ``tanimoto_shape_overlap`` is RDKit's shape Tanimoto. Same definition as OE's
  ``GetTanimoto()``, but the Gaussian parameters and the optimiser differ, so values differ.
* ``tanimoto_color_shape_overlap`` is ``shape + color``, matching the range (0-2) and the
  construction of OE's ``GetTanimotoCombo()``. The "color" term is RDKit's own pharmacophore
  colouring, not OpenEye's ``ImplicitMillsDean`` colour force field, so the chemistry it
  rewards is related but not identical.
* ``ROCS`` is unchanged: it is :func:`flowr.util.sampling.oe_utils.get_ROCS_mols`, a
  coordinate-only Gaussian shape Tanimoto that never used OpenEye in the first place. It is
  the one column that is directly comparable with the OpenEye version's output.

Two further differences worth knowing:

* **Hydrogens count towards the volume.** ROCS runs on heavy atoms by default
  (``OEOverlapPrep`` strips hydrogens); RDKit aligns the molecules exactly as given. Pass
  ``Chem.RemoveHs(mol)`` for both reference and queries to get the heavy-atom-only
  behaviour.
* **Atom order is preserved**, so ``cast_RDKit`` has nothing to do. The OpenEye versions
  round-tripped through ``OEMol`` and had to map coordinates back onto the original RDKit
  molecule by graph isomorphism; here the aligned molecule *is* a copy of the query with new
  coordinates. The argument is still accepted so the signatures match, and it is ignored.

Unlike the OpenEye versions, a molecule that fails to align does not shorten the output:
every returned list has one entry per input, ``None`` where the alignment failed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import rdShapeAlign

logger = logging.getLogger(__name__)

__all__ = ["align_to_reference", "ROCS_shape_overlap", "ROCS_color_overlap"]


def _check_conformer(mol: Optional[Chem.Mol], what: str) -> None:
    if mol is None:
        raise ValueError(f"{what} is None")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"{what} has no 3D conformer, so there is no shape to align")


def align_to_reference(
    reference: Chem.Mol,
    query_mol: Chem.Mol,
    use_colors: bool = True,
    opt_param: float = 0.5,
    max_preiters: int = 10,
    max_postiters: int = 30,
) -> Tuple[float, float, Chem.Mol]:
    """Align one molecule onto *reference* by Gaussian shape overlap.

    :param use_colors: score the pharmacophore ("color") term as well as the shape.
    :param opt_param: what the optimiser maximises -- 1.0 shape only, 0.5 equal weight,
        0.0 color only. Note that RDKit returns a color score of exactly 0 when this is
        1.0, whatever ``use_colors`` says, because the color term then has no weight.
    :returns: ``(shape_tanimoto, color_tanimoto, aligned_copy_of_query)``.
    """
    _check_conformer(reference, "reference")
    _check_conformer(query_mol, "query molecule")

    # AlignMol transforms the probe in place, so hand it a copy and keep the caller's
    # molecule untouched.
    probe = Chem.Mol(query_mol)
    shape, color = rdShapeAlign.AlignMol(
        reference,
        probe,
        useColors=use_colors,
        opt_param=opt_param,
        max_preiters=max_preiters,
        max_postiters=max_postiters,
    )
    return float(shape), float(color), probe


def _overlap(
    query_list: Sequence[Chem.Mol],
    reference: Chem.Mol,
    use_colors: bool,
    opt_param: float,
    max_preiters: int,
    max_postiters: int,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]], List[Optional[Chem.Mol]]]:
    _check_conformer(reference, "reference")

    # Lazy: oe_utils pulls in torch and torch_geometric, which this module does not
    # otherwise need. It contains no OpenEye code despite the name.
    from flowr.util.sampling.oe_utils import get_ROCS_mols

    shape_scores: List[Optional[float]] = []
    combo_scores: List[Optional[float]] = []
    rocs_scores: List[Optional[float]] = []
    aligned_mols: List[Optional[Chem.Mol]] = []

    for i, query_mol in enumerate(query_list):
        try:
            shape, color, aligned = align_to_reference(
                reference,
                query_mol,
                use_colors=use_colors,
                opt_param=opt_param,
                max_preiters=max_preiters,
                max_postiters=max_postiters,
            )
            shape_scores.append(shape)
            combo_scores.append(shape + color)
            rocs_scores.append(float(get_ROCS_mols(reference, aligned).item()))
            aligned_mols.append(aligned)
        except Exception as exc:  # one unusable molecule must not end the batch
            logger.warning("Shape alignment failed for query molecule %d: %s", i, exc)
            shape_scores.append(None)
            combo_scores.append(None)
            rocs_scores.append(None)
            aligned_mols.append(None)

    return shape_scores, combo_scores, rocs_scores, aligned_mols


def ROCS_shape_overlap(
    query_list: Sequence[Chem.Mol],
    reference: Chem.Mol,
    cast_RDKit: bool = True,  # noqa: N803 - kept for signature parity, unused
    max_preiters: int = 10,
    max_postiters: int = 30,
) -> Dict[str, List[Any]]:
    """Shape-only overlay, the stand-in for ``openeye.ROCS_shape_overlap``.

    The optimiser maximises shape alone, so RDKit reports no color term and
    ``tanimoto_color_shape_overlap`` equals ``tanimoto_shape_overlap``. Use
    :func:`ROCS_color_overlap` when the pharmacophore term should count.
    """
    shape, combo, rocs, aligned = _overlap(
        query_list,
        reference,
        use_colors=False,
        opt_param=1.0,
        max_preiters=max_preiters,
        max_postiters=max_postiters,
    )
    return {
        "tanimoto_color_shape_overlap": combo,
        "tanimoto_shape_overlap": shape,
        "ROCS": rocs,
        "mol_aligned": aligned,
    }


def ROCS_color_overlap(
    query_list: Sequence[Chem.Mol],
    reference: Chem.Mol,
    cast_RDKit: bool = True,  # noqa: N803 - kept for signature parity, unused
    opt_param: float = 0.5,
    max_preiters: int = 10,
    max_postiters: int = 30,
) -> Dict[str, List[Any]]:
    """Shape + color overlay, the stand-in for ``openeye.ROCS_color_overlap``.

    ``opt_param`` defaults to equal weight between the two terms;
    ``tanimoto_color_shape_overlap`` is their sum, as OE's ``TanimotoCombo`` is.
    """
    _, combo, rocs, aligned = _overlap(
        query_list,
        reference,
        use_colors=True,
        opt_param=opt_param,
        max_preiters=max_preiters,
        max_postiters=max_postiters,
    )
    return {
        "tanimoto_color_shape_overlap": combo,
        "ROCS": rocs,
        "mol_aligned": aligned,
    }
