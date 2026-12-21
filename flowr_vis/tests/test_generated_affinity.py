"""The GENERATED molecules' predicted affinity, from SD property to response dict.

``_build_result_dicts`` is the single place where the model's affinity prediction
crosses from RDKit into the JSON the browser receives. It had no test at all, which
is how a bug that dropped the prediction during inpainting shipped: the property was
never written onto the mol, and nothing here noticed the empty cell.

Pinned here:

* the four keys (``pic50``, ``pki``, ``pkd``, ``pec50``) are read off the mol and
  rounded, and they are read off the FIRST argument (the raw generated mols), not the
  second (the post-processed mols the displayed SDF is built from);
* a missing property leaves the key ABSENT rather than ``None``. The frontend derives
  its affinity rows from the keys that are present, so a ``None`` would draw an empty
  row where no row belongs;
* ``extract_affinity`` defaults to False and extracts nothing in that state. The LBDD
  path calls ``_build_result_dicts`` without the argument, and a ligand-only run has no
  pocket and therefore no affinity to show;
* a NON-FINITE value is skipped like an unparseable one. ``float("nan")`` and
  ``float("inf")`` parse without raising, so they used to reach the response dict, and
  Starlette's ``JSONResponse`` refuses them -- taking down the whole job payload, every
  molecule in it, not just one number. The last test here serialises the dict for real
  rather than trusting the guard by inspection.

This is the *generated* ligand. The reference ligand's affinity is a different code
path (``_predict_reference_affinity``) and lives in ``test_reference_affinity.py``.

Nothing here runs a model: the affinity values are set as SD properties by hand, which
is exactly the interface ``mol_builder`` writes through.
"""

import sys
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import worker
except ImportError as exc:  # rdkit/torch and friends live behind `uv sync --extra vis`
    worker = None
    _WORKER_IMPORT_ERROR = str(exc)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:  # pragma: no cover - rdkit ships with the `vis` extra
    Chem = None
    AllChem = None

AFFINITY_KEYS = ("pic50", "pki", "pkd", "pec50")


def _mol(**props):
    """A real 3D ethanol with the given SD properties.

    Coordinates matter: ``_build_result_dicts`` writes an SDF and reads atom
    positions, and it swallows every failure with a bare ``continue``. A mol that
    cannot be embedded would be dropped silently and every assertion below would
    pass against an empty list -- hence the length check in each test.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
    for key, value in props.items():
        mol.SetProp(key, value)
    return mol


def _properties(mol, **kwargs):
    results = worker._build_result_dicts([mol], [mol], False, **kwargs)
    assert len(results) == 1, "the molecule was dropped; the test would be vacuous"
    return results[0]["properties"]


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class AffinityExtractionTests(unittest.TestCase):
    def test_a_predicted_pic50_reaches_the_properties_dict(self):
        props = _properties(_mol(pic50="7.1234567"), extract_affinity=True)
        self.assertEqual(7.1235, props["pic50"])

    def test_all_four_affinity_keys_are_extracted(self):
        mol = _mol(pic50="7.5", pki="8.25", pkd="6.125", pec50="5.0")
        props = _properties(mol, extract_affinity=True)
        self.assertEqual(
            {"pic50": 7.5, "pki": 8.25, "pkd": 6.125, "pec50": 5.0},
            {key: props[key] for key in AFFINITY_KEYS},
        )

    def test_a_mol_without_the_property_yields_no_key_at_all(self):
        # Absent, not None: the frontend omits the row for a key it does not find.
        props = _properties(_mol(), extract_affinity=True)
        for key in AFFINITY_KEYS:
            self.assertNotIn(key, props)

    def test_the_affinity_is_read_from_the_generated_mol_not_the_optimized_one(self):
        gen = _mol(pic50="7.5")
        optimized = _mol(pic50="1.0")
        results = worker._build_result_dicts(
            [gen], [optimized], False, extract_affinity=True
        )
        self.assertEqual(1, len(results))
        self.assertEqual(7.5, results[0]["properties"]["pic50"])


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class ExtractAffinityDefaultTests(unittest.TestCase):
    """The LBDD path calls ``_build_result_dicts`` with three arguments."""

    def test_the_default_extracts_nothing_even_when_the_property_is_set(self):
        props = _properties(_mol(pic50="7.5"))
        for key in AFFINITY_KEYS:
            self.assertNotIn(key, props)

    def test_extract_affinity_false_extracts_nothing_when_the_property_is_set(self):
        props = _properties(_mol(pic50="7.5"), extract_affinity=False)
        self.assertNotIn("pic50", props)


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class UnusableAffinityValueTests(unittest.TestCase):
    """Values that must be dropped rather than passed on."""

    def test_an_unparseable_value_is_skipped(self):
        props = _properties(_mol(pic50="abc"), extract_affinity=True)
        self.assertNotIn("pic50", props)

    def test_a_nan_affinity_is_skipped(self):
        # float("nan") parses without raising, so except (ValueError, TypeError)
        # does not catch it; only an isfinite() check does.
        props = _properties(_mol(pic50="nan"), extract_affinity=True)
        self.assertNotIn("pic50", props)

    def test_an_inf_affinity_is_skipped(self):
        props = _properties(_mol(pic50="inf"), extract_affinity=True)
        self.assertNotIn("pic50", props)

    def test_a_non_finite_affinity_does_not_break_json_serialisation(self):
        """The actual failure mode: one NaN used to kill the whole job payload.

        ``JSONResponse({'x': float('nan')})`` raises ValueError("Out of range float
        values are not JSON compliant"), and the affinity sits inside the response
        for every generated molecule -- so a single bad prediction took all of them
        down. Serialise for real; a key-absence assertion alone would not show this.
        """
        from starlette.responses import JSONResponse

        for bad in ("nan", "inf", "-inf"):
            with self.subTest(value=bad):
                results = worker._build_result_dicts(
                    [_mol(pic50=bad)], [_mol()], False, extract_affinity=True
                )
                self.assertEqual(1, len(results))
                self.assertNotIn("pic50", results[0]["properties"])
                JSONResponse({"results": results})  # must not raise


if __name__ == "__main__":
    unittest.main()
