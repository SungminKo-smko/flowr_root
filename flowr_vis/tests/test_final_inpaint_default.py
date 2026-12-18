"""`final_inpaint` must stay on for SBDD and off for LBDD, and stay overridable.

The sampling loop pins the fixed atoms back to the prior after every Euler step, but the
*final* corrector prediction is pinned only when `final_inpaint` is set. With it off, the
pocket path returned that unpinned last prediction, so the atoms the user marked as kept
came back moved -- measured at a median 0.607 A from the reference, with the kept
substructure surviving in only 18 of 30 molecules. `_default_args` therefore turns it on,
which makes the kept atoms bit-identical in all 30. That default is easy to lose in a
refactor and the loss is silent (nothing errors; the molecules are merely wrong), so it
is pinned here.

The asymmetry with `_default_args_mol` is deliberate, not an oversight:
`generate_molecules` in `flowr/gen/generate.py` -- the ligand-only path -- does not
forward the flag to the model at all, so setting it there would be a lie about what the
run does. Pinning the False keeps someone from "fixing" the two builders into agreement
without first making the LBDD path honour the flag.

``worker.py`` imports its siblings by bare name, so it is importable only with
``flowr_vis/`` on the path, and it needs the ``vis`` extra. Both are handled at import
time here, and the module is skipped rather than failed when the extra is absent.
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


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class FinalInpaintDefaultTests(unittest.TestCase):
    def test_the_pocket_path_pins_the_final_prediction(self):
        # Off, the kept scaffold drifted (18/30 intact, median 0.607 A); on, it comes
        # back bit-identical (30/30, 0.000 A).
        self.assertIs(True, worker._default_args().final_inpaint)

    def test_the_ligand_only_path_deliberately_does_not(self):
        # `generate_molecules` never forwards the flag, so on would be a claim the run
        # does not keep. Flip this only together with flowr/gen/generate.py.
        self.assertIs(False, worker._default_args_mol().final_inpaint)

    def test_an_explicit_override_still_wins(self):
        # The default must stay a default: a caller that asks for the old behaviour,
        # such as a re-run of the A/B measurement, has to get it.
        self.assertIs(False, worker._default_args(final_inpaint=False).final_inpaint)
        self.assertIs(True, worker._default_args_mol(final_inpaint=True).final_inpaint)


if __name__ == "__main__":
    unittest.main()
