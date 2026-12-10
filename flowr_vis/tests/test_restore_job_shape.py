"""A job rebuilt by POST /api/session/restore must have the SHAPE of a real one.

The forgotten-job recovery in app.js routes the whole app through this endpoint,
so every difference between a rebuilt job and an uploaded one is now a live
defect rather than an oddity of the session-file feature. Four of them, each
pinned below:

* the reference ligand was written under the UPLOADED file's extension while its
  contents are always a mol block, so read_ligand_mol() dispatched on the wrong
  reader and returned None (F3);
* `finetuned_ckpt_url` was a hard-coded /files/{job}/finetuned_last.ckpt, a name
  a rebuilt job has never had, so a SAVED finetune 404'd on the worker (F4);
* `ref_affinity` was crawled back out of that mol block, where the SD tags it
  came from no longer exist, so the reference line vanished from the affinity
  plot (F6);
* a missing protein or ligand was stored as an explicit None, which
  `job.get("ligand_path", "")` hands straight to Path() for a 500, and which
  `"ligand_path" in job` reads as "this job HAS a ligand" (F7).

Not covered here: anything the worker does with these values -- worker.py is not
under test -- and the client half, which tests/js/ covers.
"""

import asyncio
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import server
except ImportError as exc:  # needs the `vis` extra
    server = None
    _IMPORT_ERROR = str(exc)

# A two-atom mol block: what `sdfData` always holds, whatever was uploaded.
MOL_BLOCK = """\

     RDKit          3D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
    1.5000    0.0000    0.0000 O   0  0
  1  2  1  0
M  END
$$$$
"""


def _request(payload: dict, user: str = "anonymous"):
    body = json.dumps(payload).encode()

    async def _body():
        return body

    return types.SimpleNamespace(
        headers={"content-length": str(len(body))},
        body=_body,
        state=types.SimpleNamespace(user=user),
    )


@unittest.skipIf(server is None, "vis extra not installed")
class RestoredJobShapeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name).resolve()
        self._old_upload_dir = server.UPLOAD_DIR
        server.UPLOAD_DIR = self._root / "uploads"
        server.UPLOAD_DIR.mkdir(parents=True)
        # A restored checkpoint must live under CKPTS_DIR, the same containment
        # /swap-checkpoint demands, so the fixture's checkpoints go in a CKPTS_DIR
        # of their own rather than the repo's.
        self._old_ckpts_dir = server.CKPTS_DIR
        server.CKPTS_DIR = self._root / "ckpts"
        server.CKPTS_DIR.mkdir(parents=True)
        self._old_jobs = dict(server.JOBS)
        server.JOBS.clear()
        # restore_session() is rate limited like every other job-creating
        # endpoint (10/minute), and a test file makes far more calls than a
        # person could. Cleared per test, and put back, the same way JOBS is.
        self._old_rate_limits = dict(server._rate_limits)
        server._rate_limits.clear()

    def tearDown(self):
        server.UPLOAD_DIR = self._old_upload_dir
        server.CKPTS_DIR = self._old_ckpts_dir
        server.JOBS.clear()
        server.JOBS.update(self._old_jobs)
        server._rate_limits.clear()
        server._rate_limits.update(self._old_rate_limits)
        self._tmp.cleanup()

    def _restore(self, payload: dict):
        full = {"version": 1, **payload}
        out = asyncio.run(server.restore_session(_request(full)))
        return out, server.JOBS[out["job_id"]]

    # ── F3: the ligand is always written as SDF ──

    def test_the_restored_ligand_is_written_as_sdf_whatever_it_was_called(self):
        # "." and ".sdf" are in here because they survive _sanitize_filename():
        # Path.with_suffix() raises ValueError on an empty stem, which would be a
        # 500 for a filename that is merely silly.
        for uploaded_name in (
            "ref.pdb", "ref.mol2", "ref.mol", "ref.sdf", "ref", "a.b.c.mol2",
            ".", ".sdf", "ref.", ".hidden",
        ):
            with self.subTest(filename=uploaded_name):
                _, job = self._restore(
                    {"ligand": {"filename": uploaded_name, "sdfData": MOL_BLOCK}}
                )
                path = Path(job["ligand_path"])
                self.assertEqual(
                    path.suffix,
                    ".sdf",
                    "sdfData is a mol block however the file was named, and "
                    "read_ligand_mol() dispatches on the extension: under .pdb or "
                    ".mol2 it returned None and the reference ligand simply did not "
                    "parse.",
                )
                self.assertTrue(path.is_file())
                self.assertEqual(job["ligand_filename"], path.name)

    def test_the_restored_ligand_actually_parses(self):
        """The point of the extension, stated as the outcome."""
        try:
            from chem_utils import read_ligand_mol
        except ImportError:  # pragma: no cover - rdkit missing
            self.skipTest("rdkit not available")
        _, job = self._restore(
            {"ligand": {"filename": "ref.pdb", "sdfData": MOL_BLOCK}}
        )
        mol = read_ligand_mol(job["ligand_path"])
        self.assertIsNotNone(
            mol,
            "a reference ligand that does not parse means a 400 from "
            "ligand-properties and inpainting-mask, and a prior cloud centred on "
            "the origin instead of on the ligand",
        )

    def test_the_protein_keeps_its_own_extension(self):
        """Deliberately NOT the same rule: pdbData is the uploaded file's own text."""
        for name, suffix in [("p.pdb", ".pdb"), ("p.cif", ".cif"), ("p.mmcif", ".mmcif")]:
            with self.subTest(filename=name):
                _, job = self._restore(
                    {"protein": {"filename": name, "pdbData": "ATOM      1  N\n"}}
                )
                self.assertEqual(Path(job["protein_path"]).suffix, suffix)

    # ── F6: the reference affinity comes from the payload ──

    def test_the_reference_affinity_is_taken_from_the_payload(self):
        affinity = {
            "p_label": "pIC50",
            "p_value": 7.4,
            "raw_tag": "IC50",
            "assay_type": "IC50",
            "unit": "nM",
        }
        _, job = self._restore(
            {
                "ligand": {
                    "filename": "ref.sdf",
                    "sdfData": MOL_BLOCK,
                    "refAffinity": affinity,
                }
            }
        )
        self.assertEqual(
            job["ref_affinity"],
            affinity,
            "crawling it back out of sdfData cannot work -- the SD tags it was read "
            "from are not in a mol block built by mol_to_sdf_string() -- so the "
            "affinity plot lost its reference line on every restore",
        )

    def test_no_reference_affinity_is_still_none(self):
        _, job = self._restore(
            {"ligand": {"filename": "ref.sdf", "sdfData": MOL_BLOCK}}
        )
        self.assertIsNone(job["ref_affinity"])

    # ── F7: a path that does not exist is absent, not None ──

    def test_a_session_with_no_ligand_stores_no_ligand_key(self):
        _, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "settings": {"pocketOnlyMode": True},
            }
        )
        for key in ("ligand_path", "ligand_filename"):
            with self.subTest(key=key):
                self.assertNotIn(
                    key,
                    job,
                    "stored as None it came back from job.get(key, \"\") as None, "
                    "which Path() raises on (a 500 from Property Space and Chemical "
                    "Space where a 400 was owed), and `key in job` read as 'this job "
                    "has one' in /generate's de novo test",
                )
        self.assertTrue(job["denovo_no_ligand"])

    def test_a_session_with_no_protein_stores_no_protein_key(self):
        _, job = self._restore(
            {"ligand": {"filename": "l.sdf", "sdfData": MOL_BLOCK}}
        )
        for key in ("protein_path", "protein_filename"):
            with self.subTest(key=key):
                self.assertNotIn(key, job)

    def test_both_present_are_both_stored(self):
        _, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "ligand": {"filename": "l.sdf", "sdfData": MOL_BLOCK},
            }
        )
        for key in ("protein_path", "protein_filename", "ligand_path", "ligand_filename"):
            with self.subTest(key=key):
                self.assertIn(key, job)
                self.assertTrue(job[key])

    # ── F4: where the finetuned checkpoint really is ──

    def test_a_saved_finetune_is_not_served_from_the_job_directory(self):
        """save_checkpoint() copies it OUT of the job dir; the URL must not claim otherwise."""
        ckpt = server.CKPTS_DIR / "sbdd" / "project_model" / "mine" / "mine.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"weights")
        out, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "activeLearning": {"ckptPath": str(ckpt)},
            }
        )
        self.assertTrue(out["al_valid"], "the saved file is there, so nothing is lost")
        self.assertEqual(job["finetuned_ckpt_path"], str(ckpt))
        self.assertIsNone(
            server._finetuned_ckpt_url(job["job_id"], job),
            "a hard-coded /files/{job}/finetuned_last.ckpt is a name this job has "
            "never had: the worker's download 404'd and the round died with 'Failed "
            "to download finetuned checkpoint from server'. The path is already on a "
            "filesystem the worker reads, so there is nothing to serve.",
        )

    def test_an_unsaved_finetune_in_the_job_directory_still_gets_a_url(self):
        """The case the URL exists for, so the fix above cannot have removed it."""
        _, job = self._restore(
            {"protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"}}
        )
        job_dir = server._job_upload_dir(job["user"], job["job_id"])
        ckpt = job_dir / "finetuned_last.ckpt"
        ckpt.write_bytes(b"weights")
        job["finetuned_ckpt_path"] = str(ckpt)
        url = server._finetuned_ckpt_url(job["job_id"], job)
        self.assertIsNotNone(url)
        self.assertIn("finetuned_last.ckpt", url)

    def test_no_url_for_a_checkpoint_that_is_not_there(self):
        _, job = self._restore(
            {"protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"}}
        )
        job_dir = server._job_upload_dir(job["user"], job["job_id"])
        job["finetuned_ckpt_path"] = str(job_dir / "finetuned_last.ckpt")  # absent
        self.assertIsNone(server._finetuned_ckpt_url(job["job_id"], job))
        job.pop("finetuned_ckpt_path")
        self.assertIsNone(server._finetuned_ckpt_url(job["job_id"], job))

    def test_a_deleted_saved_finetune_is_reported_not_silently_used(self):
        out, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "activeLearning": {"ckptPath": str(self._root / "gone" / "gone.ckpt")},
            }
        )
        self.assertFalse(
            out["al_valid"],
            "al_valid is the only thing that tells the client its finetune is gone; "
            "app.js clears the model card and the round counter off it",
        )
        self.assertNotIn("finetuned_ckpt_path", job)

    def test_the_al_payload_uses_the_derived_url(self):
        """Not just that _finetuned_ckpt_url() is right -- that the sender calls it.

        The previous version of this test called the helper directly, so reverting
        the call site to the hard-coded /files/{job}/finetuned_last.ckpt left the
        whole suite green. Read out of the source, because reaching the payload
        itself means running a background thread that talks to a worker.
        """
        source = (_VIS_DIR / "server.py").read_text()
        payload = source[source.index("worker_payload = {") :]
        payload = payload[: payload.index("\n        }")]
        self.assertIn(
            '"finetuned_ckpt_url": (\n                _finetuned_ckpt_url(job_id, job)',
            payload,
            "the active-learning worker payload must take this URL from "
            "_finetuned_ckpt_url(), which answers None for a checkpoint that is "
            "not in this job's directory. Hard-coded, it names a file a rebuilt "
            "job never had and the worker's download 404s.",
        )
        self.assertNotIn(
            '_worker_file_url(job_id, "finetuned_last.ckpt")',
            payload,
            "the hard-coded URL is back in the worker payload",
        )

    def test_the_worker_al_job_id_is_per_round(self):
        """Otherwise round 3 silently finetunes from round 1's checkpoint.

        worker.py downloads the finetuned checkpoint to a FIXED path inside its
        own job directory and skips the download when that path already exists.
        Its job directory is WORK_DIR / <the id the server sends>, so one id for
        the whole session made round 3 reuse round 1's file. Serving a per-round
        FILENAME would not have helped -- the destination is hard-coded in
        worker.py -- so the id is what has to change.
        """
        source = (_VIS_DIR / "server.py").read_text()
        self.assertIn(
            'al_job_id = f"al_{job_id}_r{job[\'al_rounds_started\']}"',
            source,
            "the active-learning worker job id must differ per round",
        )
        self.assertNotIn(
            'al_job_id = f"al_{job_id}"',
            source,
            "a session-wide active-learning job id is back, so worker.py's "
            "existence check collides again from round 3 on",
        )
        worker = (_VIS_DIR / "worker.py").read_text()
        self.assertIn(
            'job_dir = WORK_DIR / job_id',
            worker,
            "this fix depends on worker.py deriving its job directory from the id "
            "the server sends; if that changed, the per-round id no longer "
            "separates the rounds",
        )
        self.assertIn(
            'local_ckpt = job_dir / "finetuned_last.ckpt"',
            worker,
            "and on the download destination still being job-dir-relative",
        )

    # ── a checkpoint path has to be one this server may load ──

    def test_a_checkpoint_outside_ckpts_dir_is_refused(self):
        outsider = self._root / "outsider.ckpt"
        outsider.write_bytes(b"not a checkpoint")
        _, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "workflow": {"ckptPath": str(outsider)},
            }
        )
        self.assertIsNone(
            job["ckpt_path"],
            "/swap-checkpoint and the explicit active-learning checkpoint both "
            "require containment in CKPTS_DIR; restore validated only is_file(), "
            "so a session naming any absolute path put it in job['ckpt_path'] -- "
            "from where /save-checkpoint copies it into ckpts/ and makes it the "
            "user's default, and the worker torch.loads it",
        )

    def test_a_checkpoint_inside_ckpts_dir_is_accepted(self):
        inside = server.CKPTS_DIR / "sbdd" / "base" / "base.ckpt"
        inside.parent.mkdir(parents=True)
        inside.write_bytes(b"weights")
        _, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "workflow": {"ckptPath": str(inside)},
            }
        )
        self.assertEqual(job["ckpt_path"], str(inside))

    def test_an_al_checkpoint_outside_ckpts_dir_is_refused(self):
        outsider = self._root / "outsider.ckpt"
        outsider.write_bytes(b"not a checkpoint")
        out, job = self._restore(
            {
                "protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"},
                "activeLearning": {"ckptPath": str(outsider)},
            }
        )
        self.assertFalse(out["al_valid"])
        self.assertNotIn("finetuned_ckpt_path", job)

    # ── a wrong-typed field is a 400 at worst, never a 500 ──

    def test_wrong_typed_fields_do_not_raise(self):
        cases = {
            "workflow is a string": {"workflow": "s"},
            "ligand is a string": {"ligand": "s"},
            "protein is a list": {"protein": []},
            "sdfData is a number": {"ligand": {"filename": "l.sdf", "sdfData": 123}},
            "pdbData is a dict": {"protein": {"filename": "p.pdb", "pdbData": {}}},
            "filename is a number": {"ligand": {"filename": 7, "sdfData": MOL_BLOCK}},
            "generation is a list": {"generation": []},
            "allGeneratedResults is a dict": {"generation": {"allGeneratedResults": {"a": 1}}},
            "allGeneratedResults is a number": {"generation": {"allGeneratedResults": 3}},
            "a round's results is a dict": {
                "generation": {"allGeneratedResults": [{"iteration": 0, "results": {"a": 1}}]}
            },
            "a round's results is a number": {
                "generation": {"allGeneratedResults": [{"iteration": 0, "results": 5}]}
            },
            "a round is a string": {"generation": {"allGeneratedResults": ["x"]}},
            "generatedResults is a dict": {"generation": {"generatedResults": {"a": 1}}},
            "iterationIdx is a string": {"generation": {"iterationIdx": "nine"}},
            "settings is a string": {"settings": "s"},
            "originalLigand is a list": {"originalLigand": []},
            "originalLigand.sdf_data is a number": {"originalLigand": {"sdf_data": 1}},
            "activeLearning is a string": {"activeLearning": "s"},
            "ckptPath is a number": {"workflow": {"ckptPath": 5}},
            "refAffinity is a string": {
                "ligand": {"filename": "l.sdf", "sdfData": MOL_BLOCK, "refAffinity": "7.4"}
            },
        }
        for label, payload in cases.items():
            with self.subTest(case=label):
                try:
                    _, job = self._restore(payload)
                except server.HTTPException as exc:
                    self.assertLess(
                        exc.status_code,
                        500,
                        f"{label}: a wrong-typed session field is the client's "
                        "mistake and is owed a 4xx",
                    )
                    continue
                except Exception as exc:  # noqa: BLE001
                    self.fail(
                        f"{label}: raised {type(exc).__name__}: {exc} -- FastAPI "
                        "turns that into a 500 for what is a malformed payload"
                    )
                self.assertIsInstance(job["results"], list)
                self.assertIsInstance(job["all_results"], list)
                self.assertIsInstance(job["iteration_idx"], int)

    def test_a_path_traversing_filename_stays_in_the_job_directory(self):
        """Already safe before this round; pinned so it stays that way."""
        for name in ("../../../etc/evil.sdf", "/etc/evil.sdf", ".", "..", "....//evil"):
            with self.subTest(filename=name):
                try:
                    _, job = self._restore(
                        {"ligand": {"filename": name, "sdfData": MOL_BLOCK}}
                    )
                except server.HTTPException as exc:
                    self.assertLess(exc.status_code, 500)
                    continue
                written = Path(job["ligand_path"]).resolve()
                self.assertTrue(
                    written.is_relative_to(server.UPLOAD_DIR.resolve()),
                    f"{name} escaped the upload directory: {written}",
                )

    # ── the same housekeeping every other job-creating endpoint does ──

    def test_restore_is_rate_limited(self):
        """app.js POSTs here by itself, so a 404 loop is a client, not a person."""
        payload = {"protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"}}
        for i in range(10):
            self._restore(dict(payload))
        with self.assertRaises(server.HTTPException) as caught:
            self._restore(dict(payload))
        self.assertEqual(
            caught.exception.status_code,
            429,
            "unlimited, each pass writes up to 50 MB and leaks a JOBS entry",
        )

    def test_restore_sweeps_expired_jobs_first(self):
        """Every other upload path evicts stale jobs before adding one."""
        stale_dir = server._job_upload_dir("anonymous", "staleone")
        stale_dir.mkdir(parents=True)
        (stale_dir / "p.pdb").write_text("ATOM")
        server.JOBS["staleone"] = {
            "job_id": "staleone",
            "user": "anonymous",
            "status": "completed",
            "created_at": 0.0,
            "last_seen": 0.0,
        }
        self._restore({"protein": {"filename": "p.pdb", "pdbData": "ATOM      1  N\n"}})
        self.assertNotIn(
            "staleone",
            server.JOBS,
            "restore_session() must call _cleanup_expired_jobs() like its "
            "neighbours; it is now the most-called job-creating endpoint",
        )
        self.assertFalse(stale_dir.exists())

    # ── the client half of the results rule has to agree with this one ──

    def test_app_js_applies_the_same_current_results_preference(self):
        """A rule in two languages: if they disagree, indices name other molecules."""
        app_js = (_VIS_DIR / "frontend" / "app.js").read_text()
        self.assertIn(
            "function _sessionCurrentResults(",
            app_js,
            "restoreSession() must choose the list on screen with the same rule this "
            "endpoint uses; the extracted function is where that rule is stated and "
            "tested (tests/js/scenarios_coverage.js).",
        )
        self.assertIn(
            "if (Array.isArray(current) && current.length > 0) return current;",
            app_js,
            "the preference for `generatedResults` over the last round is gone from "
            "app.js, so a ranked session restored from a FILE shows the unranked "
            "round while this endpoint holds the ranked one",
        )


if __name__ == "__main__":
    unittest.main()
