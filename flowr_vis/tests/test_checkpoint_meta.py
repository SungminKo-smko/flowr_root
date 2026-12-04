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

    def test_hostile_pickle_not_executed(self):
        marker = self.root / "pwned.marker"

        class Evil:
            def __reduce__(self):
                return (open, (str(marker), "w"))

        p = self.root / "sbdd" / "evil.ckpt"
        # zip format with a malicious pickle inside (what torch.load would unpickle)
        torch.save({"global_step": 1, "hyper_parameters": {"x": Evil()}}, p)
        # sanity: the payload really does fire under an unrestricted load
        torch.load(str(p), weights_only=False)
        self.assertTrue(marker.exists(), "test payload is inert")
        marker.unlink()
        by = {e["name"]: e for e in self._list()["base"]}
        self.assertIsNone(by["evil"]["meta"])
        self.assertFalse(marker.exists(), "hostile pickle executed code")

    def test_cache_evicts_stale_entry_for_same_path(self):
        good = self.root / "sbdd" / "good.ckpt"
        self._list()
        n_before = len([k for k in server._CKPT_META_CACHE if k[0] == str(good.resolve())])
        self.assertEqual(n_before, 1)
        torch.save({"global_step": 9, "hyper_parameters": {"d_inv": 8}, "pad": torch.zeros(64)}, good)
        by = {e["name"]: e for e in self._list()["base"]}
        self.assertEqual(by["good"]["meta"]["global_step"], 9)
        keys = [k for k in server._CKPT_META_CACHE if k[0] == str(good.resolve())]
        self.assertEqual(len(keys), 1)

    def test_cache_is_capped(self):
        old_max = server._CKPT_META_CACHE_MAX
        server._CKPT_META_CACHE_MAX = 2
        try:
            for i in range(4):
                torch.save({"global_step": i, "hyper_parameters": {}}, self.root / "sbdd" / f"c{i}.ckpt")
            self._list()
        finally:
            server._CKPT_META_CACHE_MAX = old_max
        self.assertLessEqual(len(server._CKPT_META_CACHE), 2)

    def test_slow_file_does_not_block_other_files(self):
        import threading

        good = self.root / "sbdd" / "good.ckpt"
        gate = threading.Event()
        started = threading.Event()
        orig = server._read_checkpoint_meta

        def slow(p):
            if Path(p).name == "bad.ckpt":
                started.set()
                gate.wait(5)
            return orig(p)

        server._read_checkpoint_meta = slow
        t = threading.Thread(target=server._checkpoint_entry, args=(self.root / "sbdd" / "bad.ckpt",))
        try:
            t.start()
            self.assertTrue(started.wait(5))
            entry = server._checkpoint_entry(good)  # must not wait for bad.ckpt
            self.assertIsNotNone(entry["meta"])
        finally:
            gate.set()
            t.join(5)
            server._read_checkpoint_meta = orig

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
