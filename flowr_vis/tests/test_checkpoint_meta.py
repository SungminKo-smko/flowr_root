"""GET /checkpoints metadata: shape, no path leakage, corrupt files, containment, cache."""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import server
    import torch
except ImportError as exc:  # needs the `vis` extra (and torch)
    server = None
    _IMPORT_ERROR = str(exc)


@unittest.skipIf(server is None, "vis extra / torch not installed")
class CheckpointMetaTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        (self.root / "sbdd").mkdir()
        self._old = server.CKPTS_DIR
        server.CKPTS_DIR = self.root
        server._CKPT_META_CACHE.clear()
        torch.save(
            {
                "global_step": 1234,
                "epoch": 0,
                "hyper_parameters": {
                    "d_inv": 256,
                    "predict_affinity": True,
                    "architecture": "pocket",
                    "dataset": "toy",
                    "save_dir": "/home/someuser/secret",
                },
                "state_dict": {"w": torch.zeros(2)},
            },
            self.root / "sbdd" / "good.ckpt",
        )
        (self.root / "sbdd" / "bad.ckpt").write_bytes(b"not a checkpoint")

    def tearDown(self):
        server.CKPTS_DIR = self._old
        self._tmp.cleanup()

    def _list(self):
        return asyncio.run(server.list_checkpoints(workflow="sbdd"))

    def test_shape_and_no_save_dir(self):
        res = self._list()
        by = {e["name"]: e for e in res["base"]}
        good = by["good"]
        self.assertEqual(
            good["meta"],
            {
                "d_model": 256,
                "affinity": True,
                "architecture": "pocket",
                "dataset": "toy",
                "global_step": 1234,
            },
        )
        self.assertIsInstance(good["size"], int)
        self.assertIsInstance(good["mtime"], float)
        self.assertIn("path", good)
        self.assertNotIn("save_dir", repr(good["meta"]))
        self.assertNotIn("secret", repr(good["meta"]))

    def test_corrupt_gives_none(self):
        by = {e["name"]: e for e in self._list()["base"]}
        self.assertIsNone(by["bad"]["meta"])
        self.assertIn("size", by["bad"])

    def test_outside_ckptsdir_refused(self):
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other) / "evil.ckpt"
            torch.save({"global_step": 1, "hyper_parameters": {}}, outside)
            link = self.root / "sbdd" / "link.ckpt"
            link.symlink_to(outside)
            entry = server._checkpoint_entry(link)
            self.assertIsNone(entry["meta"])
            self.assertEqual(entry["name"], "link")

    def test_cache_hit(self):
        self._list()
        calls = []
        orig = server._read_checkpoint_meta
        server._read_checkpoint_meta = lambda p: calls.append(p) or orig(p)
        try:
            self._list()
        finally:
            server._read_checkpoint_meta = orig
        self.assertEqual(calls, [])

    def test_affinity_fallback_from_state_dict(self):
        p = self.root / "sbdd" / "nohp.ckpt"
        torch.save(
            {"hyper_parameters": {}, "state_dict": {"gen.pic50_head.w": torch.zeros(1)}},
            p,
        )
        meta = server._read_checkpoint_meta(p)
        self.assertTrue(meta["affinity"])
        self.assertIsNone(meta["d_model"])


if __name__ == "__main__":
    unittest.main()
