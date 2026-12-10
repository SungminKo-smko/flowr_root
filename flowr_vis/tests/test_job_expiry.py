"""Job expiry measures IDLENESS, not age.

The bug this pins: `_cleanup_expired_jobs()` used to compare `created_at` against
`_JOB_TTL_SECONDS`, so a page that had been open and in use for over an hour had its job
dropped and its upload directory (the uploaded protein and ligand with it) deleted
underneath it, while everything still looked fine on screen. The next per-job request
then came back 404 and the Interactions panel, Generate, Save ligand and the prior-cloud
preview all stopped working at once.

The TTL is unchanged. What changed is the clock it is measured from: `_get_user_job()` —
the one funnel every per-job endpoint goes through — stamps `last_seen`, and the sweep
measures from that, falling back to `created_at` for a job that has never been through it.

What these tests cover:

  * an idle job expires on the same deadline it always did;
  * a job kept in use by `_get_user_job()` does not, however old it is;
  * a busy job is exempt whatever its timestamps say;
  * the `created_at` fallback, which is what all six job-creation sites rely on — none
    of them writes `last_seen`;
  * the upload directory goes if and only if the job goes;
  * `_get_user_job()` stamps only for the owner, so another user's 403'd request cannot
    keep a job alive;
  * the exact 404 detail string, which `app.js` hard-codes to decide whether a 404 is
    recoverable.

What they do NOT cover: the frontend half of the fix (re-registering the job through
POST /api/session/restore) is JavaScript and out of reach here, and the periodic task in
`lifespan` is not exercised — only the function it calls.
"""

import ast
import asyncio
import sys
import tempfile
import time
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


def _request(user: str):
    """The only thing _get_user_job() reads off a Request."""
    return types.SimpleNamespace(state=types.SimpleNamespace(user=user))


@unittest.skipIf(server is None, "vis extra not installed")
class JobExpiryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_upload_dir = server.UPLOAD_DIR
        server.UPLOAD_DIR = Path(self._tmp.name).resolve()
        self._old_jobs = dict(server.JOBS)
        server.JOBS.clear()

    def tearDown(self):
        server.UPLOAD_DIR = self._old_upload_dir
        server.JOBS.clear()
        server.JOBS.update(self._old_jobs)
        self._tmp.cleanup()

    # ── helpers ──

    def _make_job(self, job_id, *, user="anonymous", status="restored", **stamps):
        """A job with an upload directory holding one file, as a real one has."""
        job = {"job_id": job_id, "user": user, "status": status}
        job.update(stamps)
        server.JOBS[job_id] = job
        d = server._job_upload_dir(user, job_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "protein.pdb").write_text("ATOM\n", encoding="utf-8")
        return job

    def _dir_exists(self, job_id, user="anonymous"):
        return server._job_upload_dir(user, job_id).exists()

    # ── the bug ──

    def test_an_idle_job_expires_with_its_upload_directory(self):
        stale = time.time() - server._JOB_TTL_SECONDS - 60
        self._make_job("idle1", created_at=stale, last_seen=stale)
        server._cleanup_expired_jobs()
        self.assertNotIn("idle1", server.JOBS)
        self.assertFalse(
            self._dir_exists("idle1"),
            "an expired job must take its upload directory with it",
        )

    def test_a_job_in_use_is_never_expired_however_old_it_is(self):
        # Created long before the TTL — the old rule would have dropped this.
        self._make_job("live1", created_at=time.time() - 10 * server._JOB_TTL_SECONDS)
        server._get_user_job("live1", _request("anonymous"))
        server._cleanup_expired_jobs()
        self.assertIn(
            "live1",
            server.JOBS,
            "a job whose page is still making per-job requests must survive; "
            "this is the bug the user hit",
        )
        self.assertTrue(self._dir_exists("live1"))

    def test_use_moves_the_deadline_rather_than_exempting_the_job(self):
        """Keep-alive is a moving deadline, not immunity: stop using it and it goes."""
        self._make_job("live2", created_at=time.time() - 10 * server._JOB_TTL_SECONDS)
        server._get_user_job("live2", _request("anonymous"))
        server._cleanup_expired_jobs()
        self.assertIn("live2", server.JOBS)
        # Now let that last use age past the TTL.
        server.JOBS["live2"]["last_seen"] = time.time() - server._JOB_TTL_SECONDS - 60
        server._cleanup_expired_jobs()
        self.assertNotIn("live2", server.JOBS)
        self.assertFalse(self._dir_exists("live2"))

    def test_get_user_job_stamps_last_seen(self):
        job = self._make_job("stamp1", created_at=time.time() - 500)
        self.assertNotIn("last_seen", job)
        before = time.time()
        server._get_user_job("stamp1", _request("anonymous"))
        self.assertGreaterEqual(job["last_seen"], before)

    def test_a_request_from_another_user_does_not_keep_the_job_alive(self):
        stale = time.time() - server._JOB_TTL_SECONDS - 60
        job = self._make_job("owned1", user="alice", created_at=stale)
        with self.assertRaises(server.HTTPException) as caught:
            server._get_user_job("owned1", _request("bob"))
        self.assertEqual(caught.exception.status_code, 403)
        self.assertNotIn(
            "last_seen",
            job,
            "a 403'd request must not refresh someone else's job",
        )
        server._cleanup_expired_jobs()
        self.assertNotIn("owned1", server.JOBS)
        self.assertFalse(self._dir_exists("owned1", user="alice"))

    # ── the busy exemption, unchanged ──

    def test_a_busy_job_never_expires(self):
        stale = time.time() - 10 * server._JOB_TTL_SECONDS
        for status in sorted(server._BUSY_JOB_STATUSES):
            with self.subTest(status=status):
                jid = f"busy_{status}"
                self._make_job(jid, status=status, created_at=stale, last_seen=stale)
                server._cleanup_expired_jobs()
                self.assertIn(jid, server.JOBS)
                self.assertTrue(self._dir_exists(jid))

    def test_the_busy_status_set_is_the_known_one(self):
        """Pinned because a status dropped from it strands a live GPU run."""
        self.assertEqual(
            server._BUSY_JOB_STATUSES,
            frozenset(
                {
                    "generating",
                    "allocating_gpu",
                    "starting",
                    "loading_model",
                    "queued",
                    "finetuning",
                }
            ),
        )

    # ── the created_at fallback ──

    def test_a_job_that_was_never_used_falls_back_to_created_at(self):
        """What every job-creation site relies on: they write created_at, not last_seen."""
        self._make_job("fresh1", created_at=time.time())
        self._make_job("old1", created_at=time.time() - server._JOB_TTL_SECONDS - 60)
        self.assertNotIn("last_seen", server.JOBS["fresh1"])
        self.assertNotIn("last_seen", server.JOBS["old1"])
        server._cleanup_expired_jobs()
        self.assertIn("fresh1", server.JOBS)
        self.assertTrue(self._dir_exists("fresh1"))
        self.assertNotIn("old1", server.JOBS)
        self.assertFalse(self._dir_exists("old1"))

    def test_idle_since_prefers_last_seen_and_falls_back_to_created_at(self):
        now = 1_000_000.0
        self.assertEqual(
            server._job_idle_since({"created_at": 1.0, "last_seen": 500.0}, now), 500.0
        )
        self.assertEqual(server._job_idle_since({"created_at": 42.0}, now), 42.0)
        # Neither key: treated as brand new, never as infinitely old, so a
        # malformed entry is not destroyed on sight.
        self.assertEqual(server._job_idle_since({}, now), now)

    def test_a_last_seen_from_before_the_job_existed_cannot_shorten_its_life(self):
        """A job cannot have been idle since before it was created.

        The mutation this catches is a creation site that pre-seeds the key with a
        constant instead of the current time: `"last_seen": 0` means "idle since 1970",
        so the job would be swept by the very next sweep, seconds after it was made --
        the original bug wearing a different hat, and easy to miss because the periodic
        sweep only fires every 600 s. max() in _job_idle_since() rules it out, and it
        cannot change the answer for a correct stamp, which is always >= created_at.
        """
        now = time.time()
        self.assertEqual(
            server._job_idle_since({"created_at": now, "last_seen": 0}, now), now
        )
        self._make_job("preseeded", created_at=now, last_seen=0)
        server._cleanup_expired_jobs()
        self.assertIn(
            "preseeded",
            server.JOBS,
            "a job created this second was swept, because something pre-seeded "
            "`last_seen` with a timestamp from before the job existed",
        )
        self.assertTrue(self._dir_exists("preseeded"))

    # ── the upload directory goes only with the job ──

    def test_a_surviving_job_keeps_its_files(self):
        self._make_job("keep1", created_at=time.time())
        self._make_job("drop1", created_at=time.time() - server._JOB_TTL_SECONDS - 60)
        server._cleanup_expired_jobs()
        self.assertTrue(self._dir_exists("keep1"))
        self.assertTrue(
            (server._job_upload_dir("anonymous", "keep1") / "protein.pdb").exists(),
            "the sweep must not touch a surviving job's uploads",
        )
        self.assertFalse(self._dir_exists("drop1"))

    def test_a_sweep_with_nothing_to_do_removes_nothing(self):
        self._make_job("quiet1", created_at=time.time())
        server._get_user_job("quiet1", _request("anonymous"))
        for _ in range(3):
            server._cleanup_expired_jobs()
        self.assertIn("quiet1", server.JOBS)
        self.assertTrue(self._dir_exists("quiet1"))

    # ── the contract the frontend reads ──

    def test_the_missing_job_404_detail_is_the_string_app_js_matches(self):
        """app.js hard-codes this to tell a recoverable 404 from any other one.

        `_JOB_GONE_DETAIL` in flowr_vis/frontend/app.js is compared with `===`, so a
        reworded message here would silently turn the recovery off and put the original
        bug back — a 404 the page cannot act on.
        """
        with self.assertRaises(server.HTTPException) as caught:
            server._get_user_job("nope", _request("anonymous"))
        self.assertEqual(caught.exception.status_code, 404)
        self.assertEqual(caught.exception.detail, "Job not found")

        app_js = (_VIS_DIR / "frontend/app.js").read_text(encoding="utf-8")
        self.assertIn(
            "const _JOB_GONE_DETAIL = 'Job not found';",
            app_js,
            "app.js no longer matches the detail this server sends",
        )


@unittest.skipIf(server is None, "vis extra not installed")
class EndpointKeepAliveTest(unittest.TestCase):
    """The stamp seen from an endpoint, not from _get_user_job directly.

    Everything above calls `_get_user_job` itself, so it would all stay green if an
    endpoint simply stopped calling it — the job would then age out while its page was
    being used, which is the original bug. These go through real route handlers the way
    test_checkpoint_meta.py and test_interaction_diagram.py do (`asyncio.run` on the
    handler with a stub Request; starlette's TestClient needs an httpx version this
    environment does not have).
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_upload_dir = server.UPLOAD_DIR
        server.UPLOAD_DIR = Path(self._tmp.name).resolve()
        self._old_jobs = dict(server.JOBS)
        server.JOBS.clear()
        # Created long enough ago that the old created_at rule would sweep it.
        self.stale = time.time() - 10 * server._JOB_TTL_SECONDS
        server.JOBS["ep1"] = {
            "job_id": "ep1",
            "user": "anonymous",
            "status": "completed",
            "created_at": self.stale,
            "results": [{"smiles": "CCO", "sdf": ""}],
        }

    def tearDown(self):
        server.UPLOAD_DIR = self._old_upload_dir
        server.JOBS.clear()
        server.JOBS.update(self._old_jobs)
        self._tmp.cleanup()

    def test_polling_a_job_keeps_it_alive(self):
        before = time.time()
        asyncio.run(server.get_job("ep1", _request("anonymous")))
        self.assertGreaterEqual(server.JOBS["ep1"]["last_seen"], before)
        server._cleanup_expired_jobs()
        self.assertIn("ep1", server.JOBS)

    def test_reading_a_jobs_results_keeps_it_alive(self):
        before = time.time()
        asyncio.run(server.get_job_results("ep1", _request("anonymous")))
        self.assertGreaterEqual(server.JOBS["ep1"]["last_seen"], before)
        server._cleanup_expired_jobs()
        self.assertIn("ep1", server.JOBS)

    def test_a_job_nobody_asks_about_still_ages_out(self):
        """The other side of the same coin, so the two tests above cannot both pass
        for the trivial reason that nothing is ever swept."""
        server._cleanup_expired_jobs()
        self.assertNotIn("ep1", server.JOBS)

    def test_an_endpoint_for_a_job_that_is_gone_answers_the_recoverable_404(self):
        server.JOBS.clear()
        with self.assertRaises(server.HTTPException) as caught:
            asyncio.run(server.get_job("ep1", _request("anonymous")))
        self.assertEqual(caught.exception.status_code, 404)
        self.assertEqual(caught.exception.detail, "Job not found")


@unittest.skipIf(server is None, "vis extra not installed")
class JobScopedRouteCoverageTest(unittest.TestCase):
    """Every job-scoped route must reach `_get_user_job`.

    `_get_user_job` is both the ownership check and the keep-alive stamp, so an
    endpoint that looks a job up any other way silently opts that job out of being
    kept alive — and the page using it goes back to losing its job mid-session. One
    behaviour test per endpoint is not practical (there are 33 of them), so this reads
    the routes out of server.py with `ast` and checks each one's handler calls
    `_get_user_job`, directly or through a module-level helper (the two
    interaction-diagram handlers go through `_diagram_protein`, which is how the very
    call that failed for the user gets its 404).

    What it cannot check: that the call happens before any work, or on every branch.
    """

    @staticmethod
    def _route_handlers(tree):
        """[(path, method, function node)] for every @app.<verb>("...") route."""
        out = []
        for node in tree.body:
            if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
                continue
            for dec in node.decorator_list:
                fn = getattr(dec, "func", None)
                if not (
                    isinstance(dec, ast.Call)
                    and isinstance(fn, ast.Attribute)
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id == "app"
                    and fn.attr in ("get", "post", "put", "delete", "patch")
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                ):
                    continue
                out.append((dec.args[0].value, fn.attr, node))
        return out

    @staticmethod
    def _called_names(node):
        return {
            c.func.id
            for c in ast.walk(node)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
        }

    def test_every_job_scoped_route_reaches_get_user_job(self):
        tree = ast.parse((_VIS_DIR / "server.py").read_text(encoding="utf-8"))
        by_name = {
            n.name: n
            for n in tree.body
            if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
        }

        def reaches(node, depth=3):
            names = self._called_names(node)
            if "_get_user_job" in names:
                return True
            if depth <= 0:
                return False
            return any(
                n in by_name and reaches(by_name[n], depth - 1) for n in names
            )

        # The only route that may look a job up without this check. It is called by
        # the GPU worker with a shared file token, not by a user's page, and it reads
        # JOBS directly only to find which user's directory to serve from; a worker
        # download is also no evidence that a page is still open.
        exempt = {"serve_file"}
        routes = self._route_handlers(tree)
        self.assertGreater(len(routes), 30, "route extraction found almost nothing")

        job_scoped = [
            (path, method, node)
            for path, method, node in routes
            # "/generate" by name: its job id is in the request BODY, so the path
            # pattern cannot find it, and it is the single most important one.
            if "{job_id}" in path or path == "/generate"
        ]
        self.assertGreater(
            len(job_scoped), 25, "job-scoped route extraction found almost nothing"
        )

        missing = [
            f"{method.upper()} {path} -> {node.name}()"
            for path, method, node in job_scoped
            if node.name not in exempt and not reaches(node)
        ]
        self.assertEqual(
            missing,
            [],
            "these routes take a job_id but never reach _get_user_job(), so the "
            "jobs they touch are not kept alive and their owner is not checked: "
            + ", ".join(missing),
        )


@unittest.skipIf(server is None, "vis extra not installed")
class TtlWordingTest(unittest.TestCase):
    """The TTL and the sentence app.js says about it have to move together.

    The loss toast reads "The server had dropped this session after an hour
    idle". That hour is _JOB_TTL_SECONDS, and nothing connected the two: change
    the constant and the page keeps telling the user a number that is no longer
    true. There is no mechanism to share it (the message is prose, not a
    template), so this test is the mechanism.
    """

    APP_JS = Path(__file__).resolve().parents[1] / "frontend" / "app.js"
    # seconds -> the words app.js is allowed to use for them
    WORDING = {3600: "after an hour idle"}

    def test_the_message_matches_the_ttl(self):
        ttl = server._JOB_TTL_SECONDS
        self.assertIn(
            ttl,
            self.WORDING,
            f"_JOB_TTL_SECONDS is now {ttl}s, which this test has no wording for. "
            "Add the phrase app.js should use and change the message to match -- "
            "the toast names the interval in words, so the two cannot be derived "
            "from one another.",
        )
        self.assertIn(
            self.WORDING[ttl],
            self.APP_JS.read_text(),
            f"_JOB_TTL_SECONDS is {ttl}s but app.js no longer says "
            f"{self.WORDING[ttl]!r}, so the message the user reads and the sweep "
            "that caused it disagree.",
        )


class JobCreationBookkeepingTest(unittest.TestCase):
    """Clerical, source-level checks on the job-creation sites.

    NOT a behaviour guard, and it cannot be: it reads server.py as text. What it does
    check is the one thing the fallback depends on and that a new creation site could
    quietly get wrong -- every site writes `created_at`, and none of them writes
    `last_seen`.

    A site writing `"last_seen": time.time()` would in fact be harmless (the value
    simply equals `created_at` at that moment), and a site writing a constant is
    caught by _job_idle_since()'s max(); the reason to keep the single writer is
    legibility, not safety. A site added with NEITHER key is caught by the count
    below, not by reading its code.
    """

    SOURCE = (_VIS_DIR / "server.py").read_text(encoding="utf-8")

    def test_every_job_creation_site_writes_created_at(self):
        creations = self.SOURCE.count("JOBS[job_id] = ")
        stamps = self.SOURCE.count('"created_at": time.time()')
        self.assertEqual(
            creations,
            6,
            "the number of job-creation sites changed; check the new one writes "
            '"created_at" so _job_idle_since() can fall back to it, then update '
            "this count",
        )
        self.assertEqual(
            stamps,
            creations,
            f'{creations} job-creation sites but {stamps} `"created_at": time.time()` '
            "writes: a site without one gets _job_idle_since()'s `now` default and "
            "becomes immortal",
        )

    def test_last_seen_is_written_only_by_get_user_job(self):
        writes = self.SOURCE.count('job["last_seen"] = time.time()')
        self.assertEqual(
            writes,
            1,
            "`last_seen` should be stamped in exactly one place, _get_user_job(), "
            "which is the funnel every per-job endpoint goes through. More than one "
            "writer means the keep-alive rule is decided in more than one place",
        )
        self.assertNotIn(
            '"last_seen": time.time()',
            self.SOURCE,
            "a job-creation site is pre-stamping `last_seen`. Harmless as written -- "
            "it equals `created_at` -- but the `created_at` fallback exists so that "
            "creation sites do not have to know about this key at all",
        )


if __name__ == "__main__":
    unittest.main()
