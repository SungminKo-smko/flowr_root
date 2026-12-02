"""The generation payload the server sends to the worker must carry every setting.

A field the UI collects and the worker declares is useless if this payload drops it: the
worker falls back to its own default and the control silently does nothing. That is what
happened to ``seed`` -- the UI's seed box was collected, posted to ``/generate`` and then
left behind in ``_build_base_worker_payload``, so every run used the worker's default of
42. The test below pins the round trip for the settings that are plain pass-throughs, so
the next one added cannot be forgotten in the same way.

``server.py`` imports its siblings by bare name (``chem_utils``), so it is importable
only with ``flowr_vis/`` on the path, and it needs the ``vis`` extra. Both are handled at
import time here, and the module is skipped rather than failed when the extra is absent.
"""

import sys
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import server
except ImportError as exc:  # fastapi and friends live behind `uv sync --extra vis`
    server = None
    _IMPORT_ERROR = str(exc)


def _payload(**req_overrides):
    req = {
        "gen_mode": "denovo",
        "n_samples": 10,
        "batch_size": 5,
        "integration_steps": 100,
    }
    req.update(req_overrides)
    return server._build_base_worker_payload(
        "job-1",
        {},
        req,
        "sbdd",
        ligand_url=None,
        ligand_filename=None,
        prior_center_url=None,
        prior_center_filename=None,
        num_heavy_atoms=None,
    )


@unittest.skipIf(server is None, "flowr_vis server needs the `vis` extra")
class SeedTests(unittest.TestCase):
    def test_the_requested_seed_reaches_the_worker(self):
        self.assertEqual(1234, _payload(seed=1234)["seed"])

    def test_a_request_without_a_seed_keeps_the_workers_old_default(self):
        # An older client that posts no seed must behave exactly as before.
        self.assertEqual(42, _payload()["seed"])

    def test_seed_zero_is_passed_through_rather_than_treated_as_missing(self):
        self.assertEqual(0, _payload(seed=0)["seed"])


@unittest.skipIf(server is None, "flowr_vis server needs the `vis` extra")
class PassThroughTests(unittest.TestCase):
    """Settings the UI sends that the payload must relay unchanged."""

    CASES = {
        "seed": 7,
        "n_samples": 64,
        "batch_size": 8,
        "integration_steps": 150,
        "coord_noise_scale": 0.25,
        "gen_mode": "scaffold_hopping",
        "fixed_atoms": [3, 4, 5],
        "grow_size": 9,
        "ring_system_index": 2,
        "diversity_threshold": 0.55,
        "filter_valid_unique": False,
        "filter_cond_substructure": True,
        "filter_diversity": True,
        "sample_mol_sizes": True,
        "calculate_strain_energies": True,
        "anisotropic_prior": True,
        "ref_ligand_com_prior": True,
    }

    def test_each_setting_arrives_with_the_value_the_ui_sent(self):
        for field, value in self.CASES.items():
            with self.subTest(field=field):
                self.assertIn(field, _payload(**{field: value}))
                self.assertEqual(value, _payload(**{field: value})[field])


if __name__ == "__main__":
    unittest.main()
