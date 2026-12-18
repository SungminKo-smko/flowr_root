"""A run the server has stopped watching must also be told to stop.

The bug this pins: when a generation overran ``FLOWR_GENERATION_TIMEOUT`` the
server marked the job failed and walked away without ever telling the worker.
The worker has ONE generation semaphore, released in a ``finally`` when its
thread ends, so the abandoned run kept it for as long as it took to finish by
itself. The next job the user started queued behind a run nobody would ever
read, and timed out in its turn — one overrun, two unexplained failures.

The fix sends ``POST /cancel/{worker_job_id}`` from the timeout branch, through
``_cancel_worker_job()``. The worker only looks for cancellation between
sampling batches, so this is "stops shortly", not "stops now"; what matters is
that the semaphore is freed before the next job needs it.

What these tests cover:

  * the timeout branch posts a cancel for the right job id, on the worker URL
    the loop was already polling;
  * the job still ends ``failed`` with the timeout message — a cancel that
    raises, or that the worker refuses, must not change what the user is told,
    and must not leave the page claiming a stop that never happened;
  * a job that finished in time is not cancelled — pinned by letting the loop
    poll a worker that answers "completed", not by pre-setting the status;
  * the FAILURE path (``_proxy_generation``'s ``except``) cancels too, because
    POST /generate returns the moment the worker's thread starts, so anything
    thrown afterwards abandons a live run;
  * but NOT when the worker refused with 409. A 409 means the worker already
    has an unfinished run under this job id and started nothing for us, so the
    handler has no run of its own to tear down; the run the id does name is
    somebody else's — another page's live generation, or one the server has
    already asked to stop — and the handler cannot tell which. Cancelling there
    killed a user's generation mid-load. Both halves are pinned: the refusal is
    not cancelled, and POST /generate refuses a submit for a busy job in the
    first place (``_BUSY_JOB_STATUSES``, which used to be missing
    ``loading_model`` here);
  * the active-learning poll loop, which shares that same worker semaphore,
    cancels under the PER-ROUND worker id it submitted (``al_{id}_r{n}``) and
    not under ``al_{id}``, on the worker URL the round was submitted to, with
    the same conditional suffix and the same 409 exclusion — and its exception
    handler cancels as well, which it did not used to do at all.

The timeouts themselves are untouched: these tests set
``FLOWR_GENERATION_TIMEOUT``/``FLOWR_AL_TIMEOUT`` to 0 so the poll loop falls
straight through to the branch under test.
"""

import ast
import asyncio
import os
import sys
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

SERVER_TREE = ast.parse((_VIS_DIR / "server.py").read_text())

_WORKER_URL = "http://worker.test:9999"


class _Resp:
    def __init__(self, status_code=200, payload=None, raises=None):
        self.status_code = status_code
        self._payload = payload or {}
        self._raises = raises

    def raise_for_status(self):
        if self._raises is not None:
            raise self._raises

    def json(self):
        return self._payload


class _HTTPError(Exception):
    """Shaped like ``requests.exceptions.HTTPError``: carries ``.response``.

    That attribute is the whole of what ``_worker_refused_as_busy()`` looks at,
    and it is also the only thing every failure on this path has in common — a
    read timeout or a connection error has no response and so is still
    cancelled, which is the behaviour being pinned.
    """

    def __init__(self, status_code):
        super().__init__(f"{status_code} Error for url")
        self.response = _Resp(status_code)


class _FakeRequests:
    """Stands in for the `requests` module, recording what the server sent.

    `get` answers nothing useful on purpose: with the timeout at 0 the loop
    never polls, and a test that starts polling should notice.
    """

    def __init__(self, post_result=None):
        self.posts = []
        self._post_result = post_result if post_result is not None else _Resp(200)

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        if isinstance(self._post_result, Exception):
            raise self._post_result
        return self._post_result

    def get(self, url, **kwargs):  # pragma: no cover - see docstring
        raise AssertionError(f"unexpected poll of {url}")


class _PollingFakeRequests(_FakeRequests):
    """Answers /job/{id} with a fixed worker payload, so the loop can finish.

    Used by the "finished in time" test: the point there is that the loop
    leaves through the worker's reply and then does NOT fall into the timeout
    branch, which cannot be shown by a loop that was never entered.
    """

    def __init__(self, payload):
        super().__init__()
        self._payload = payload

    def get(self, url, **kwargs):
        return _Resp(200, payload=self._payload)


class _SubmitFakeRequests:
    """A worker whose submit endpoint can fail, recording every POST.

    `submit_path` is the endpoint under test ("/generate" or
    "/active-learning"); `submit_exc` is what its `raise_for_status()` throws,
    or None for a clean accept. Everything else — notably /cancel — answers
    `cancel_result` (200 by default).

    `get` returns nothing useful: with the poll timeout at 0 no polling should
    happen, and a test that starts polling should fail rather than hang.
    """

    def __init__(self, submit_path, submit_exc=None, cancel_result=None):
        self.posts = []
        self._submit_path = submit_path
        self._submit_exc = submit_exc
        self._cancel_result = cancel_result or _Resp(200)

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        if url.endswith(self._submit_path):
            return _Resp(200, raises=self._submit_exc)
        return self._cancel_result

    def get(self, url, **kwargs):  # pragma: no cover - see docstring
        raise AssertionError(f"unexpected poll of {url}")


@unittest.skipIf(server is None, "vis extra not installed")
class GenerationTimeoutCancelTest(unittest.TestCase):
    def setUp(self):
        self._old_requests = server.http_requests
        self._old_get_url = server._get_worker_url
        self._old_timeout = os.environ.get("FLOWR_GENERATION_TIMEOUT")
        os.environ["FLOWR_GENERATION_TIMEOUT"] = "0"
        server._get_worker_url = lambda *a, **k: _WORKER_URL

    def tearDown(self):
        server.http_requests = self._old_requests
        server._get_worker_url = self._old_get_url
        if self._old_timeout is None:
            os.environ.pop("FLOWR_GENERATION_TIMEOUT", None)
        else:
            os.environ["FLOWR_GENERATION_TIMEOUT"] = self._old_timeout

    def _run_loop(self, post_result=None, status="generating"):
        fake = _FakeRequests(post_result)
        server.http_requests = fake
        job = {"job_id": "abc123", "status": status, "progress": 40}
        server._poll_worker_loop(job, "abc123", _WORKER_URL)
        return job, fake

    def test_timeout_cancels_the_run_on_the_worker(self):
        job, fake = self._run_loop()
        self.assertEqual(
            [u for u, _ in fake.posts], [f"{_WORKER_URL}/cancel/abc123"]
        )
        self.assertEqual(job["status"], "failed")
        self.assertIn("timed out", job["error"])
        self.assertIn("asked to stop", job["error"])

    def test_cancel_that_raises_does_not_change_the_outcome(self):
        job, fake = self._run_loop(post_result=RuntimeError("worker unreachable"))
        self.assertEqual(len(fake.posts), 1)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["progress"], 0)
        self.assertIn("timed out", job["error"])
        # Nothing was stopped, so the error must not say anything was.
        self.assertNotIn("asked to stop", job["error"])

    def test_cancel_the_worker_refuses_is_not_reported_as_a_stop(self):
        job, _ = self._run_loop(post_result=_Resp(404))
        self.assertEqual(job["status"], "failed")
        self.assertIn("timed out", job["error"])
        self.assertNotIn("asked to stop", job["error"])

    def test_a_job_that_finished_in_time_is_not_cancelled(self):
        """A run that reaches a terminal worker status must be left alone.

        The earlier version of this pre-set a terminal status with the timeout
        at 0, which only pinned "the guard on job['status'] exists" — it never
        entered the loop at all. This one gives the loop a real deadline and a
        worker that answers, so the loop breaks on the worker's reply and then
        has to NOT fall into the timeout branch. Costs one 2s poll sleep.
        """
        for w_status in ("completed", "failed", "cancelled"):
            with self.subTest(worker_status=w_status):
                fake = _PollingFakeRequests({"status": w_status, "progress": 100})
                server.http_requests = fake
                os.environ["FLOWR_GENERATION_TIMEOUT"] = "30"
                job = {"job_id": "fin1", "status": "generating", "progress": 40}
                server._poll_worker_loop(job, "fin1", _WORKER_URL)
                self.assertEqual(fake.posts, [], "a finished run must not be cancelled")
                self.assertIn(job["status"], ("completed", "failed", "cancelled"))
                self.assertNotIn("timed out", job.get("error") or "")

    def test_the_timeout_marks_the_job_failed_before_it_waits_on_the_cancel(self):
        """Terminal status first, cancel second.

        The cancel POST has a 5s timeout and GET /job reads this dict live, so
        with the cancel first the page went on saying "generating" for up to
        five seconds past a deadline that had already passed. The fake reads
        job["status"] at the moment the cancel is sent.
        """
        seen = {}
        fake = _FakeRequests()
        job = {"job_id": "ord1", "status": "generating", "progress": 40}
        _orig_post = fake.post

        def _post(url, **kwargs):
            seen["status_at_cancel"] = job["status"]
            seen["error_at_cancel"] = job.get("error")
            return _orig_post(url, **kwargs)

        fake.post = _post
        server.http_requests = fake
        server._poll_worker_loop(job, "ord1", _WORKER_URL)
        self.assertEqual(seen["status_at_cancel"], "failed")
        self.assertIn("timed out", seen["error_at_cancel"])
        # And the suffix is still only added once the worker took the request.
        self.assertIn("asked to stop", job["error"])

    def test_the_cancel_goes_to_the_url_the_loop_was_given(self):
        # Not _get_worker_url(): in SLURM mode the loop is polling the node this
        # job was allocated, which is the only place its run exists.
        fake = _FakeRequests()
        server.http_requests = fake
        server._get_worker_url = lambda *a, **k: "http://wrong.test"
        job = {"job_id": "zz", "status": "generating"}
        server._poll_worker_loop(job, "zz", _WORKER_URL)
        self.assertEqual(fake.posts[0][0], f"{_WORKER_URL}/cancel/zz")


@unittest.skipIf(server is None, "vis extra not installed")
class ActiveLearningTimeoutCancelTest(unittest.TestCase):
    """Source-level: the AL finetune holds the same semaphore as generation."""

    def _al_timeout_branch(self):
        for node in ast.walk(SERVER_TREE):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "_proxy_active_learning"
            ):
                break
        else:
            raise AssertionError(
                "_proxy_active_learning() is gone; re-anchor this test or drop it"
            )
        # The timeout is the `while ... else:` of the poll loop — the branch the
        # loop falls into when it was never broken out of.
        for sub in ast.walk(node):
            if isinstance(sub, ast.While) and sub.orelse:
                return sub.orelse
        raise AssertionError("the AL poll loop no longer has a timeout branch")

    def test_al_timeout_cancels_under_the_per_round_worker_id(self):
        branch = ast.Module(body=self._al_timeout_branch(), type_ignores=[])
        calls = [
            n
            for n in ast.walk(branch)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_cancel_worker_job"
        ]
        self.assertEqual(len(calls), 1, "the AL timeout must cancel the worker job")
        first = calls[0].args[0]
        self.assertIsInstance(
            first,
            ast.Name,
            "cancel the id the worker was actually given, not a rebuilt string",
        )
        self.assertEqual(first.id, "al_job_id")


@unittest.skipIf(server is None, "vis extra not installed")
class GenerationFailurePathCancelTest(unittest.TestCase):
    """``_proxy_generation``'s ``except`` handler: cancel, but never on a 409.

    POST /generate returns as soon as the worker has started its thread, so a
    read timeout on that call — or anything raised after it — leaves a run
    going that nothing will ever poll, holding the worker's one generation
    semaphore. That is the same bug as the timeout above and needs the same
    cancel.

    A 409 is the exception, and the reason it is a separate test rather than a
    footnote: the worker registers a generation under the SERVER's job id, so a
    cancel sent from this handler cannot name "the submit that was just
    refused" as distinct from "the run that refused it". A 409 says the worker
    still has an unfinished run under this id, which means this submit started
    nothing and left nothing behind — while the run the id names may well be
    live and being watched by someone else (a cold checkpoint load takes
    minutes). Cancelling there killed the user's generation mid-load.

    The LBDD branch is driven because it needs no protein on disk; the branch
    under test is shared by both.
    """

    def setUp(self):
        self._saved = {
            name: getattr(server, name)
            for name in (
                "http_requests",
                "_get_worker_url",
                "_ensure_worker_running",
                "_release_worker",
                "_resolve_prior_center",
                "_build_base_worker_payload",
            )
        }
        server._get_worker_url = lambda *a, **k: _WORKER_URL
        server._ensure_worker_running = lambda job: _WORKER_URL
        server._release_worker = lambda *a, **k: None
        server._resolve_prior_center = lambda *a, **k: (None, None)
        server._build_base_worker_payload = lambda *a, **k: {}

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(server, name, value)
        with server._jobs_lock:
            server.JOBS.pop("prox1", None)

    def _run_proxy(self, generate_exc):
        fake = _SubmitFakeRequests("/generate", generate_exc)
        server.http_requests = fake
        job = {"job_id": "prox1", "status": "starting", "workflow_type": "lbdd"}
        with server._jobs_lock:
            server.JOBS["prox1"] = job
        server._proxy_generation("prox1", {"workflow_type": "lbdd"})
        return job, fake

    def test_a_read_timeout_after_submitting_cancels_the_abandoned_run(self):
        job, fake = self._run_proxy(TimeoutError("read timed out"))
        self.assertEqual(
            [u for u, _ in fake.posts if "/cancel/" in u],
            [f"{_WORKER_URL}/cancel/prox1"],
            "a failure after /generate was accepted abandons a live run",
        )
        self.assertEqual(job["status"], "failed")

    def test_a_409_from_the_worker_does_not_cancel_the_run_it_is_protecting(self):
        job, fake = self._run_proxy(_HTTPError(409))
        self.assertEqual(
            [u for u, _ in fake.posts if "/cancel/" in u],
            [],
            "409 means another thread's run owns the worker — it is not ours "
            "to kill",
        )
        # The user is still told the submit failed; only the cancel is skipped.
        self.assertEqual(job["status"], "failed")
        self.assertIn("409", job["error"])

    def test_a_500_from_the_worker_is_still_cancelled(self):
        # Only 409 is special. Any other HTTP error means the run is ours or
        # there is none, and the worker answers 404 to a cancel for a job it
        # does not have, which costs nothing.
        _, fake = self._run_proxy(_HTTPError(500))
        self.assertEqual(
            [u for u, _ in fake.posts if "/cancel/" in u],
            [f"{_WORKER_URL}/cancel/prox1"],
        )


@unittest.skipIf(server is None, "vis extra not installed")
class GenerateRefusesABusyJobTest(unittest.TestCase):
    """The other half of the 409 fix: never send the second submit at all.

    POST /generate used to name three statuses where _BUSY_JOB_STATUSES names
    six, and the one that mattered was ``loading_model``: a cold checkpoint
    load takes minutes, so a second Generate during it passed this guard,
    reached the worker (whose own busy set DOES include loading_model) and came
    back 409 — which is how the handler above came to be cancelling a run it
    had no business touching.

    Driven through the real route, once per status in the set, because that is
    the only thing that cannot be satisfied by a guard that mentions the right
    name and then subtracts from it, or by one the route never reaches. The
    route is a FastAPI handler with a long list of upload/validation
    preconditions in front of this line, so the job and the request are built to
    walk straight past them: an LBDD job needs no protein on disk and its
    ligand_path is never opened before the guard.
    """

    _STUBS = (
        "_get_user_job",
        "_get_user_setting",
        "_check_rate_limit",
        "_proxy_generation",
    )

    def setUp(self):
        self._saved = {name: getattr(server, name) for name in self._STUBS}
        server._get_user_setting = lambda *a, **k: None
        server._check_rate_limit = lambda *a, **k: None
        # The route starts the proxy in a daemon thread; nothing here wants it
        # to run, and the refusal happens before it is ever reached.
        self.started = []
        server._proxy_generation = lambda *a: self.started.append(a)

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(server, name, value)
        with server._jobs_lock:
            server.JOBS.pop("busy1", None)

    def _generate(self, status):
        job = {
            "job_id": "busy1",
            "status": status,
            "workflow_type": "lbdd",
            "ligand_path": "/nowhere/lig.sdf",
        }
        with server._jobs_lock:
            server.JOBS["busy1"] = job
        server._get_user_job = lambda jid, req: job
        request = types.SimpleNamespace(
            state=types.SimpleNamespace(user="anonymous")
        )
        gen_req = server.GenerationRequest(job_id="busy1", workflow_type="lbdd")
        return job, asyncio.run(server.generate(request, gen_req))

    def test_every_busy_status_is_refused_with_the_message_for_it(self):
        # Over the set itself, so a status added to it later is covered here
        # without anyone remembering to add it, and so a guard that narrows the
        # set at the call site fails on the status it dropped.
        for status in sorted(server._BUSY_JOB_STATUSES):
            with self.subTest(status=status):
                self.started.clear()
                with self.assertRaises(server.HTTPException) as caught:
                    self._generate(status)
                self.assertEqual(caught.exception.status_code, 409)
                # Split message: a user told "generation already in progress"
                # while a finetune is running would go looking for a generation
                # there isn't.
                self.assertEqual(
                    caught.exception.detail,
                    "This job is finetuning; generation cannot start until it "
                    "finishes."
                    if status == "finetuning"
                    else "Generation already in progress for this job.",
                )
                self.assertEqual(self.started, [], "nothing may be submitted")

    def test_loading_model_is_one_of_them(self):
        # The specific gap: the worker's own guard includes loading_model, which
        # is what made the server's omission reachable.
        with self.assertRaises(server.HTTPException) as caught:
            self._generate("loading_model")
        self.assertEqual(caught.exception.status_code, 409)

    def test_a_job_that_is_not_busy_still_generates(self):
        # The guard has to refuse the busy statuses and only those: a test that
        # watches for 409s would be just as happy with a route that refuses
        # everything.
        for status in ("completed", "failed", "cancelled", "uploaded"):
            with self.subTest(status=status):
                self.started.clear()
                job, result = self._generate(status)
                self.assertEqual(result["job_id"], "busy1")
                self.assertEqual(job["status"], "starting")
                self.assertEqual(len(self.started), 1)

    def test_the_route_guard_is_the_one_shared_busy_set(self):
        # Kept as a drift check on top of the behaviour above: the route must
        # read the shared frozenset rather than a second copy of the list, which
        # is how the two came apart in the first place.
        for node in ast.walk(SERVER_TREE):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "generate"
            ):
                route = node
                break
        else:
            raise AssertionError("the POST /generate route is gone; re-anchor this")
        names = {n.id for n in ast.walk(route) if isinstance(n, ast.Name)}
        self.assertIn("_BUSY_JOB_STATUSES", names)


@unittest.skipIf(server is None, "vis extra not installed")
class ActiveLearningFailurePathCancelTest(unittest.TestCase):
    """The AL round holds the very same worker semaphore as a generation.

    Generation got both a timeout cancel and a failure-path cancel; AL got only
    the timeout one, so a read timeout on POST /active-learning, the
    RuntimeError raised when the worker reports "failed", or a failure during
    the 600s /al-ckpt download each left a finetune running that nothing would
    ever poll — and every later run on that worker waiting behind it.

    Driven for real rather than read off the source, so the per-round id, the
    worker URL, the ordering and the conditional suffix are all pinned by
    behaviour. ``FLOWR_AL_TIMEOUT=0`` drops the poll loop straight into its
    timeout branch.
    """

    def setUp(self):
        self._saved = {
            name: getattr(server, name)
            for name in (
                "http_requests",
                "_get_worker_url",
                "_ensure_worker_running",
                "_release_worker",
                "_worker_file_url",
                "_finetuned_ckpt_url",
            )
        }
        self._old_timeout = os.environ.get("FLOWR_AL_TIMEOUT")
        os.environ["FLOWR_AL_TIMEOUT"] = "0"
        server._get_worker_url = lambda *a, **k: "http://wrong.test"
        server._ensure_worker_running = lambda job: _WORKER_URL
        server._release_worker = lambda *a, **k: None
        server._worker_file_url = lambda jid, name: f"http://srv.test/{jid}/{name}"
        server._finetuned_ckpt_url = lambda jid, job: None

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(server, name, value)
        if self._old_timeout is None:
            os.environ.pop("FLOWR_AL_TIMEOUT", None)
        else:
            os.environ["FLOWR_AL_TIMEOUT"] = self._old_timeout
        with server._jobs_lock:
            server.JOBS.pop("al1", None)

    def _run_proxy(self, submit_exc=None, cancel_result=None, rounds_started=0):
        fake = _SubmitFakeRequests("/active-learning", submit_exc, cancel_result)
        server.http_requests = fake
        job = {
            "job_id": "al1",
            "status": "starting",
            "protein_path": "/nowhere/prot.pdb",
            "ckpt_path": "/nowhere/base.ckpt",
            "results": [{"sdf": "MOLBLOCK"}],
        }
        if rounds_started:
            job["al_rounds_started"] = rounds_started
        with server._jobs_lock:
            server.JOBS["al1"] = job
        server._proxy_active_learning("al1", {"indices": [0]})
        return job, fake

    def test_the_timeout_cancels_the_per_round_id_on_the_round_s_worker(self):
        job, fake = self._run_proxy(rounds_started=2)
        # Round 3 of this job: "al_al1_r3", never "al_al1". And on the URL the
        # round was submitted to — in SLURM mode _get_worker_url() is some other
        # node, where this run does not exist.
        self.assertEqual(
            [u for u, _ in fake.posts if "/cancel/" in u],
            [f"{_WORKER_URL}/cancel/al_al1_r3"],
        )
        self.assertEqual(job["status"], "failed")
        self.assertIn("timed out", job["error"])
        self.assertIn("asked to stop", job["error"])

    def test_the_suffix_is_dropped_when_the_worker_did_not_take_the_cancel(self):
        job, _ = self._run_proxy(cancel_result=_Resp(404))
        self.assertIn("timed out", job["error"])
        self.assertNotIn(
            "asked to stop",
            job["error"],
            "the page must never claim a stop that did not happen",
        )

    def test_the_timeout_marks_the_job_failed_before_it_waits_on_the_cancel(self):
        seen = {}
        job_box = {}

        class _Watching(_SubmitFakeRequests):
            def post(self, url, **kwargs):
                if "/cancel/" in url:
                    seen["status"] = job_box["job"]["status"]
                return super().post(url, **kwargs)

        fake = _Watching("/active-learning")
        server.http_requests = fake
        job = {
            "job_id": "al1",
            "status": "starting",
            "protein_path": "/nowhere/prot.pdb",
            "ckpt_path": "/nowhere/base.ckpt",
            "results": [{"sdf": "MOLBLOCK"}],
        }
        job_box["job"] = job
        with server._jobs_lock:
            server.JOBS["al1"] = job
        server._proxy_active_learning("al1", {"indices": [0]})
        self.assertEqual(seen["status"], "failed")

    def test_a_failure_after_submitting_cancels_the_abandoned_finetune(self):
        job, fake = self._run_proxy(submit_exc=TimeoutError("read timed out"))
        self.assertEqual(
            [u for u, _ in fake.posts if "/cancel/" in u],
            [f"{_WORKER_URL}/cancel/al_al1_r1"],
            "the except handler used not to cancel at all",
        )
        self.assertEqual(job["status"], "failed")

    def test_the_timeout_does_not_also_cancel_from_the_exception_handler(self):
        # The timeout branch raises into that handler, so without a guard the
        # worker would be told twice to stop the same round.
        _, fake = self._run_proxy()
        self.assertEqual(len([u for u, _ in fake.posts if "/cancel/" in u]), 1)

    def test_a_409_on_the_al_submit_does_not_cancel(self):
        # Near-unreachable (every round carries a fresh id the worker has never
        # seen) but held to the same rule as generation, so the two failure
        # paths cannot be read as disagreeing about what a 409 means.
        _, fake = self._run_proxy(submit_exc=_HTTPError(409))
        self.assertEqual([u for u, _ in fake.posts if "/cancel/" in u], [])

    def test_nothing_is_cancelled_when_the_round_was_never_submitted(self):
        # _ensure_worker_running() failing is before al_job_id exists: there is
        # no worker job to name, and guessing one would cancel a stranger's.
        def _boom(job):
            raise RuntimeError("no GPU node")

        server._ensure_worker_running = _boom
        job, fake = self._run_proxy()
        self.assertEqual(fake.posts, [])
        self.assertEqual(job["status"], "failed")


if __name__ == "__main__":
    unittest.main()
