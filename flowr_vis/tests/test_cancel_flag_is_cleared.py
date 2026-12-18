"""A cancel must not reach past the run it cancelled.

``POST /cancel`` writes two flags on the job — ``cancelled`` and
``cancel_requested_at`` — and nothing used to clear either of them. The job dict
outlives the run (it is the page's whole state: uploads, results, history), so
the flags were read by the NEXT run as well, with two consequences:

  * Generation. ``_poll_worker_loop()`` consults them on every poll. On the
    worker's "completed" it took the cancelled branch, overwrote the job with
    status "cancelled" and threw the results away — a generation that ran to
    the end, on the GPU, and then vanished.
  * Active learning. The AL poll loop breaks on ``job["cancelled"]`` before its
    first sleep, so the round was abandoned seconds after being submitted,
    leaving a finetune nobody was watching holding the worker's single GPU
    semaphore — the very zombie the cancel-forwarding work removed.

The second one also locked the job: that ``break`` leaves the ``while`` without
entering its ``else``, raises nothing, and the ``finally`` only decrements the
active-job count, so no terminal status was ever written and ``status`` stayed
"finetuning" for good. Both routes refuse a finetuning job, so every later
Generate and every later round was answered with "This job is finetuning;
generation cannot start until it finishes." — a wait for a finetune that ended
long ago, with nothing in the UI able to clear it.

Reproduction: Generate → Finetune → Cancel in the AL modal → close the modal →
Finetune again.

The fix clears both flags where each route already clears the rest of the
previous run's state, plus a terminal-status fallback on the AL break path so
that no future break can strand a job in "finetuning" again.

These tests drive the real routes and the real poll loops; two of them pay for
one poll sleep each (2s for generation, 3s for AL), which is what it costs to
show that the loop actually ran rather than that a flag has a value.
"""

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

_WORKER_URL = "http://worker.test:9999"

# What the job looks like the moment POST /cancel has finished with it.
_CANCELLED_BY_USER = {"status": "cancelled", "cancelled": True}


class _Resp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeWorker:
    """Records POSTs, answers every GET with one fixed payload."""

    def __init__(self, poll_payload=None):
        self.posts = []
        self.gets = []
        self._poll_payload = poll_payload or {}

    def post(self, url, **kwargs):
        self.posts.append(url)
        return _Resp(200)

    def get(self, url, **kwargs):
        self.gets.append(url)
        return _Resp(200, payload=self._poll_payload)


class _StubRequest:
    """Stands in for a Starlette Request. `_get_user_job` is stubbed out."""

    def __init__(self, user="anonymous"):
        self.state = types.SimpleNamespace(user=user)


@unittest.skipIf(server is None, "vis extra not installed")
class _Base(unittest.TestCase):
    _STUBS = (
        "http_requests",
        "_get_worker_url",
        "_get_user_job",
        "_get_user_setting",
        "_check_rate_limit",
        "_ensure_worker_running",
        "_release_worker",
        "_worker_file_url",
        "_finetuned_ckpt_url",
        "_proxy_generation",
        "_proxy_active_learning",
    )
    _ENV = ("FLOWR_GENERATION_TIMEOUT", "FLOWR_AL_TIMEOUT")

    def setUp(self):
        self._saved = {n: getattr(server, n) for n in self._STUBS}
        self._old_env = {k: os.environ.get(k) for k in self._ENV}
        server._get_worker_url = lambda *a, **k: _WORKER_URL
        server._get_user_setting = lambda *a, **k: None
        server._check_rate_limit = lambda *a, **k: None
        server._ensure_worker_running = lambda job: _WORKER_URL
        server._release_worker = lambda *a, **k: None
        server._worker_file_url = lambda jid, name: f"http://srv.test/{jid}/{name}"
        server._finetuned_ckpt_url = lambda jid, job: None
        # The routes start the real proxy in a daemon thread. These tests drive
        # the proxy themselves, in this thread, so the route's thread must do
        # nothing; the real function is put back before it is called directly.
        self.threads_started = []
        server._proxy_generation = lambda *a: self.threads_started.append(a)
        server._proxy_active_learning = lambda *a: self.threads_started.append(a)

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(server, name, value)
        for key, value in self._old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        with server._jobs_lock:
            server.JOBS.pop("j1", None)

    def _register(self, **job):
        job.setdefault("job_id", "j1")
        with server._jobs_lock:
            server.JOBS["j1"] = job
        server._get_user_job = lambda jid, req: job
        return job

    def _real(self, name):
        """The unstubbed function, for driving a proxy in this thread."""
        return self._saved[name]


class GenerationAfterACancelTest(_Base):
    def test_a_generation_after_a_cancel_keeps_its_results(self):
        """The cancelled run's flag must not follow the next one to the worker.

        Drives the real POST /generate and then the real ``_poll_worker_loop``
        against a worker that answers "completed". With the flag still set the
        loop takes its cancelled branch on that reply: status "cancelled", no
        results, nothing on screen. Costs one 2s poll sleep.
        """
        os.environ["FLOWR_GENERATION_TIMEOUT"] = "30"
        job = self._register(
            workflow_type="lbdd",
            ligand_path="/nowhere/lig.sdf",
            results=[{"smiles": "CCO", "sdf": "OLD"}],
            cancel_requested_at=1234.0,
            **_CANCELLED_BY_USER,
        )
        server.http_requests = _FakeWorker()

        asyncio.run(
            server.generate(
                _StubRequest(),
                server.GenerationRequest(job_id="j1", workflow_type="lbdd"),
            )
        )
        self.assertEqual(len(self.threads_started), 1)

        fresh = [{"smiles": "CCN", "sdf": "NEW"}]
        server.http_requests = _FakeWorker(
            {"status": "completed", "progress": 100, "results": fresh}
        )
        server._poll_worker_loop(job, "j1", _WORKER_URL)

        self.assertEqual(
            job["status"],
            "completed",
            "a run submitted after a cancel is not the cancelled run",
        )
        self.assertEqual(job["results"], fresh)
        self.assertFalse(job.get("cancelled"))
        self.assertIsNone(job.get("cancel_requested_at"))

    def test_the_previous_round_s_results_are_still_cleared(self):
        # The flags are popped beside the nine keys that were already popped
        # there; clearing them must not stop the rest being cleared.
        job = self._register(
            workflow_type="lbdd",
            ligand_path="/nowhere/lig.sdf",
            results=[{"smiles": "CCO"}],
            metrics=[{"x": 1}],
            error="boom",
            cancel_requested_at=1234.0,
            **_CANCELLED_BY_USER,
        )
        server.http_requests = _FakeWorker()
        asyncio.run(
            server.generate(
                _StubRequest(),
                server.GenerationRequest(job_id="j1", workflow_type="lbdd"),
            )
        )
        for key in ("results", "metrics", "error", "cancelled", "cancel_requested_at"):
            with self.subTest(key=key):
                self.assertNotIn(key, job)


class ActiveLearningAfterACancelTest(_Base):
    _AL_REQ = {"indices": [0]}

    def _job(self, **extra):
        return self._register(
            protein_path="/nowhere/prot.pdb",
            ckpt_path="/nowhere/base.ckpt",
            results=[{"smiles": "CCO", "sdf": "MOLBLOCK"}],
            **extra,
        )

    def _start_round(self, job):
        """The real POST /active-learning, with its thread stubbed out."""
        return asyncio.run(
            server.active_learning(
                "j1",
                server.ActiveLearningRequest(job_id="j1", indices=[0]),
                _StubRequest(),
            )
        )

    def test_a_round_started_after_a_cancel_is_not_abandoned_at_once(self):
        """The flag used to abort the new round before its first sleep.

        What that cost was not visible on the page: the worker had already been
        given the round, so the finetune carried on running while the server
        stopped watching it, holding the GPU semaphore the whole time. Pinned
        by the round being polled at all and by it ending on its own deadline
        rather than on the user's old cancel. Costs one 3s poll sleep.
        """
        os.environ["FLOWR_AL_TIMEOUT"] = "1"
        job = self._job(cancel_requested_at=1234.0, **_CANCELLED_BY_USER)
        server.http_requests = _FakeWorker()
        self._start_round(job)

        fake = _FakeWorker({"status": "finetuning", "progress": 40})
        server.http_requests = fake
        self._real("_proxy_active_learning")("j1", self._AL_REQ)

        self.assertTrue(
            [u for u in fake.gets if "/al-job/" in u],
            "the round was submitted, so it has to be watched",
        )
        self.assertEqual(job["status"], "failed")
        self.assertIn("timed out", job["error"])
        self.assertNotEqual(
            job.get("al_status_message"),
            "Finetuning cancelled by user.",
            "this round was never cancelled — the previous one was",
        )
        self.assertFalse(job.get("cancelled"))
        self.assertIsNone(job.get("cancel_requested_at"))

    def test_a_break_out_of_the_poll_loop_never_strands_the_job(self):
        """Defence in depth, and the lockout itself.

        The cancel break writes no status of its own: it relies on POST /cancel
        having written "cancelled" first. Reached any other way — which is
        exactly what the stale flag did — it left ``status`` on "finetuning"
        with no terminal status ever written, and a finetuning job is refused by
        BOTH routes, so the job could never be used again. The flag is set here
        directly, past the route that now clears it, so the fallback is what is
        under test.
        """
        os.environ["FLOWR_AL_TIMEOUT"] = "60"
        job = self._job(status="finetuning", cancelled=True)
        server.http_requests = _FakeWorker()
        self._real("_proxy_active_learning")("j1", self._AL_REQ)

        self.assertNotEqual(
            job["status"], "finetuning", "a job stuck here can never be used again"
        )
        self.assertNotIn(
            job["status"],
            server._BUSY_JOB_STATUSES,
            "both routes refuse a job whose status is in the busy set",
        )
        # And the user really can start the next round.
        self.assertEqual(self._start_round(job)["status"], "finetuning")

    def test_a_cancel_during_the_round_keeps_the_status_cancel_wrote(self):
        """The fallback must not touch a terminal status that is already right.

        On the legitimate path POST /cancel writes status "cancelled" and the
        error the page shows, and it can land at any moment — here, while the
        round is being submitted, so the loop's first check breaks with the
        right status already on the job. The fallback has to leave both alone.
        """
        os.environ["FLOWR_AL_TIMEOUT"] = "60"
        job = self._job()

        class _CancelAtSubmit(_FakeWorker):
            def post(self, url, **kwargs):
                if url.endswith("/active-learning"):
                    job.update(
                        cancelled=True,
                        cancel_requested_at=1234.0,
                        status="cancelled",
                        error=server._ERR_CANCELLED,
                    )
                return super().post(url, **kwargs)

        server.http_requests = _CancelAtSubmit()
        self._real("_proxy_active_learning")("j1", self._AL_REQ)
        self.assertEqual(job["status"], "cancelled")
        self.assertEqual(job["error"], server._ERR_CANCELLED)


if __name__ == "__main__":
    unittest.main()
