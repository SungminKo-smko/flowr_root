"""The Cancel button has to reach the run that is actually going.

The bug this pins, which predates the timeout-cancel work in
``test_timeout_cancels_worker.py``: ``POST /cancel/{job_id}`` guessed the
worker-side job id instead of knowing it, and the guess was wrong twice over.

  * It built ``al_{job_id}`` for a finetune. Active-learning rounds are
    submitted per-round as ``al_{job_id}_r{n}`` (worker.py registers exactly the
    id the server sends), so NO worker job has ever been called ``al_{job_id}``.
  * It chose between the AL id and the generation id on
    ``job.get("al_indices") is not None``. ``al_indices`` is written when a
    finetune starts and is never cleared, so from the first finetune onwards
    every cancel on that job — generations included — was routed to the AL id.

Either way the worker answered 404, the run carried on holding the single
generation semaphore the worker serialises everything behind, and the page said
"cancelled". The user found out at the next Generate, which was refused with a
message naming nothing they could act on. It sits in the middle of the
active-learning loop, which is the app's main workflow.

The fix records the live worker-side id on the job at both submit sites —
``_proxy_generation`` writes the server's job id, ``_proxy_active_learning``
writes the per-round id — and ``/cancel`` forwards that. With no id recorded
there is nothing to forward, so the job is marked cancelled locally exactly as
before. Note that the two sites record at different moments: generation writes
the id before the GPU allocation and the submit, active learning only once the
round's inputs are assembled, so a recorded id never promises the worker has
the run. The forward is best-effort — an id the worker has no job for answers
404, which costs nothing.

What is pinned below: both writers, the forward, the specific regression (a job
that has finetuned and is now generating must have its cancel routed to the
GENERATION id), and that a job with no recorded id is still cancelled.
"""

import asyncio
import os
import sys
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


class _Resp:
    def __init__(self, status_code=200, raises=None):
        self.status_code = status_code
        self._raises = raises

    def raise_for_status(self):
        if self._raises is not None:
            raise self._raises

    def json(self):
        return {}


class _FakeRequests:
    """Records every POST; `submit_exc` fails the endpoint under test."""

    def __init__(self, submit_path=None, submit_exc=None):
        self.posts = []
        self._submit_path = submit_path
        self._submit_exc = submit_exc

    def post(self, url, **kwargs):
        self.posts.append(url)
        if self._submit_path and url.endswith(self._submit_path):
            return _Resp(200, raises=self._submit_exc)
        return _Resp(200)

    def get(self, url, **kwargs):  # pragma: no cover
        raise AssertionError(f"unexpected poll of {url}")

    @property
    def cancels(self):
        return [u for u in self.posts if "/cancel/" in u]


class _StubRequest:
    """Stands in for a Starlette Request: `_get_user_job` is stubbed out."""

    pass


@unittest.skipIf(server is None, "vis extra not installed")
class _Base(unittest.TestCase):
    _STUBS = (
        "http_requests",
        "_get_worker_url",
        "_get_user_job",
        "_ensure_worker_running",
        "_release_worker",
        "_resolve_prior_center",
        "_build_base_worker_payload",
        "_worker_file_url",
        "_finetuned_ckpt_url",
    )

    def setUp(self):
        self._saved = {n: getattr(server, n) for n in self._STUBS}
        self._old_env = {
            k: os.environ.get(k)
            for k in ("FLOWR_GENERATION_TIMEOUT", "FLOWR_AL_TIMEOUT")
        }
        os.environ["FLOWR_GENERATION_TIMEOUT"] = "0"
        os.environ["FLOWR_AL_TIMEOUT"] = "0"
        server._get_worker_url = lambda *a, **k: _WORKER_URL
        server._ensure_worker_running = lambda job: _WORKER_URL
        server._release_worker = lambda *a, **k: None
        server._resolve_prior_center = lambda *a, **k: (None, None)
        server._build_base_worker_payload = lambda *a, **k: {}
        server._worker_file_url = lambda jid, name: f"http://srv.test/{jid}/{name}"
        server._finetuned_ckpt_url = lambda jid, job: None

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

    def _register(self, job):
        with server._jobs_lock:
            server.JOBS["j1"] = job
        server._get_user_job = lambda jid, req: job
        return job

    def _cancel(self, job):
        """Drive the real POST /cancel route handler."""
        return asyncio.run(server.cancel_job("j1", _StubRequest()))


class CancelReachesTheLiveRunTest(_Base):
    def test_a_generation_cancel_reaches_the_worker_under_the_generation_id(self):
        fake = _FakeRequests()
        server.http_requests = fake
        job = self._register(
            {"job_id": "j1", "status": "generating", "worker_job_id": "j1"}
        )
        self._cancel(job)
        self.assertEqual(fake.cancels, [f"{_WORKER_URL}/cancel/j1"])
        self.assertEqual(job["status"], "cancelled")

    def test_a_finetune_cancel_reaches_the_worker_under_the_per_round_id(self):
        fake = _FakeRequests()
        server.http_requests = fake
        job = self._register(
            {
                "job_id": "j1",
                "status": "finetuning",
                "al_indices": [0, 1],
                "al_rounds_started": 3,
                "worker_job_id": "al_j1_r3",
            }
        )
        self._cancel(job)
        # Not "al_j1": the worker has never registered a job by that name.
        self.assertEqual(fake.cancels, [f"{_WORKER_URL}/cancel/al_j1_r3"])

    def test_a_job_that_has_finetuned_and_is_now_generating_cancels_the_generation(
        self,
    ):
        """The regression itself.

        ``al_indices`` is still on this job — it is never cleared — and a
        previous round left ``al_j1_r1`` behind. Driving the real generation
        submit is what proves the id is re-recorded rather than inherited: the
        old code read ``al_indices``, saw it set, and sent the cancel to
        ``al_j1``, so the generation ran on.
        """
        fake = _FakeRequests("/generate", TimeoutError("read timed out"))
        server.http_requests = fake
        job = self._register(
            {
                "job_id": "j1",
                "status": "starting",
                "workflow_type": "lbdd",
                "al_indices": [0, 1],
                "al_rounds_started": 1,
                "worker_job_id": "al_j1_r1",
            }
        )
        server._proxy_generation("j1", {"workflow_type": "lbdd"})
        self.assertEqual(job["worker_job_id"], "j1")

        fake.posts.clear()
        job["status"] = "generating"
        self._cancel(job)
        self.assertEqual(
            fake.cancels,
            [f"{_WORKER_URL}/cancel/j1"],
            "a generation on a job that has finetuned must cancel the "
            "GENERATION, not the finetune",
        )

    def test_a_job_with_nothing_submitted_is_cancelled_without_a_forward(self):
        """No id recorded, so there is no id to forward.

        For a finetune that genuinely means no round has been submitted
        (``_proxy_active_learning`` pops the key on entry and writes the
        per-round id immediately before the POST). For a generation it means
        the thread has not yet reached the line that records it, which is a
        handful of statements wide — or that this job has never generated at
        all, which is the case built here.

        Skipping the forward and marking it cancelled locally is what happened
        before as well — there is no error to invent here, because there is no
        worker the user failed to reach.
        """
        fake = _FakeRequests()
        server.http_requests = fake
        job = self._register({"job_id": "j1", "status": "allocating_gpu"})
        result = self._cancel(job)
        self.assertEqual(fake.cancels, [])
        self.assertEqual(job["status"], "cancelled")
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(job["error"], server._ERR_CANCELLED)


class SubmitSitesRecordTheWorkerIdTest(_Base):
    def test_the_generation_submit_records_the_server_job_id(self):
        # Recorded before the worker is even reached, so a cancel arriving
        # during GPU allocation cannot be routed to an earlier round's id.
        def _boom(job):
            raise RuntimeError("no GPU node")

        server._ensure_worker_running = _boom
        server.http_requests = _FakeRequests()
        job = self._register(
            {"job_id": "j1", "status": "starting", "worker_job_id": "al_j1_r1"}
        )
        server._proxy_generation("j1", {"workflow_type": "lbdd"})
        self.assertEqual(job["worker_job_id"], "j1")

    def test_the_al_submit_records_the_per_round_id(self):
        server.http_requests = _FakeRequests()
        job = self._register(
            {
                "job_id": "j1",
                "status": "starting",
                "protein_path": "/nowhere/prot.pdb",
                "ckpt_path": "/nowhere/base.ckpt",
                "results": [{"sdf": "MOLBLOCK"}],
                "al_rounds_started": 4,
            }
        )
        server._proxy_active_learning("j1", {"indices": [0]})
        self.assertEqual(job["worker_job_id"], "al_j1_r5")

    def test_a_round_that_never_reached_the_worker_leaves_no_stale_id(self):
        # The id is only meaningful once a round has been submitted under it.
        # Carrying the previous round's forward would have /cancel report a
        # successful stop of a run that had already finished.
        def _boom(job):
            raise RuntimeError("no GPU node")

        server._ensure_worker_running = _boom
        server.http_requests = _FakeRequests()
        job = self._register(
            {
                "job_id": "j1",
                "status": "starting",
                "protein_path": "/nowhere/prot.pdb",
                "ckpt_path": "/nowhere/base.ckpt",
                "results": [{"sdf": "MOLBLOCK"}],
                "worker_job_id": "al_j1_r1",
            }
        )
        server._proxy_active_learning("j1", {"indices": [0]})
        self.assertIsNone(job.get("worker_job_id"))


if __name__ == "__main__":
    unittest.main()
