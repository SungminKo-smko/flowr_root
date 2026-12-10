"""POST /api/session/restore must rebuild the list the user can SEE.

The bug this pins: the endpoint rebuilt `job["results"]` from
`allGeneratedResults[-1]` -- the untouched generation round -- and ignored
`generation.generatedResults`, which the payload has always carried. After Rank &
select those two deliberately diverge: the client replaces `state.generatedResults`
with the /rank-select reply (reordered, possibly truncated, each entry tagged
`_original_idx`) and leaves the round alone.

Every index the client then sends is a position in the list on screen -- the save
checkboxes, the active-learning selection, compute-interactions' `ligand_idx` -- so a
server rebuilt from the round answered about a different molecule. With a round
[A, B, C] ranked to [B, C], checkbox 0 meant B and the server's index 0 meant A: the
user finetuned on ligands they had not picked, Save wrote the wrong SDF, and the
interaction diagram showed the wrong molecule.

This matters twice over. It was always true for restoring from a saved session FILE,
and the forgotten-job recovery in app.js now routes the whole app through this endpoint,
so its fidelity is what keeps a recovered page honest.

Not covered here: the client half (JavaScript), and whether a round that was never
ranked is byte-identical through the round trip -- only that the right LIST is chosen.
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


def _request(payload: dict, user: str = "anonymous"):
    """The parts of a Request that restore_session() actually reads."""
    body = json.dumps(payload).encode()

    async def _body():
        return body

    return types.SimpleNamespace(
        headers={"content-length": str(len(body))},
        body=_body,
        state=types.SimpleNamespace(user=user),
    )


def _lig(name, **extra):
    """One result entry, identified by its SMILES so order is readable."""
    return {"smiles": name, "sdf": f"{name}-sdf", **extra}


@unittest.skipIf(server is None, "vis extra not installed")
class RestoreResultsOrderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_upload_dir = server.UPLOAD_DIR
        server.UPLOAD_DIR = Path(self._tmp.name).resolve()
        self._old_jobs = dict(server.JOBS)
        server.JOBS.clear()
        # restore_session() is rate limited like every other job-creating
        # endpoint (10/minute), and a test file makes far more calls than a
        # person could. Cleared per test, and put back, the same way JOBS is.
        self._old_rate_limits = dict(server._rate_limits)
        server._rate_limits.clear()

    def tearDown(self):
        server.UPLOAD_DIR = self._old_upload_dir
        server.JOBS.clear()
        server.JOBS.update(self._old_jobs)
        server._rate_limits.clear()
        server._rate_limits.update(self._old_rate_limits)
        self._tmp.cleanup()

    def _restore(self, generation: dict):
        payload = {"version": 1, "generation": generation}
        out = asyncio.run(server.restore_session(_request(payload)))
        return server.JOBS[out["job_id"]]

    # ── the bug ──

    def test_a_ranked_list_is_restored_in_the_order_on_screen(self):
        full_round = [_lig("A"), _lig("B"), _lig("C")]
        ranked = [_lig("B", _original_idx=1), _lig("C", _original_idx=2)]
        job = self._restore(
            {
                "allGeneratedResults": [{"iteration": 0, "results": full_round}],
                "generatedResults": ranked,
            }
        )
        self.assertEqual(
            [r["smiles"] for r in job["results"]],
            ["B", "C"],
            "the server's index 0 must be the molecule the user's checkbox 0 is on; "
            "rebuilding from the untouched round put A there instead",
        )

    def test_the_untouched_round_comes_back_as_results_full(self):
        """So /reset-rank works and a second ranking ranks the whole round."""
        full_round = [_lig("A"), _lig("B"), _lig("C")]
        ranked = [_lig("B", _original_idx=1), _lig("C", _original_idx=2)]
        job = self._restore(
            {
                "allGeneratedResults": [{"iteration": 0, "results": full_round}],
                "generatedResults": ranked,
            }
        )
        self.assertEqual([r["smiles"] for r in job["results_full"]], ["A", "B", "C"])

    def test_original_idx_survives_the_round_trip(self):
        """_getSelectedOriginalIndices() and _originalIdxToPosition() both need it:
        the analysis plots carry original indices while the cards are positional."""
        ranked = [_lig("C", _original_idx=2), _lig("A", _original_idx=0)]
        job = self._restore(
            {
                "allGeneratedResults": [
                    {"iteration": 0, "results": [_lig("A"), _lig("B"), _lig("C")]}
                ],
                "generatedResults": ranked,
            }
        )
        self.assertEqual([r.get("_original_idx") for r in job["results"]], [2, 0])

    # ── the unranked case, unchanged ──

    def test_an_unranked_session_restores_the_round_and_sets_no_results_full(self):
        round0 = [_lig("A"), _lig("B")]
        job = self._restore(
            {
                "allGeneratedResults": [{"iteration": 0, "results": round0}],
                "generatedResults": [_lig("A"), _lig("B")],
            }
        )
        self.assertEqual([r["smiles"] for r in job["results"]], ["A", "B"])
        self.assertNotIn(
            "results_full",
            job,
            "with nothing ranked the job must look the way rank_select() expects "
            "before its first run",
        )

    def test_a_payload_without_generated_results_falls_back_to_the_last_round(self):
        """Sessions saved before `generatedResults` was restored, and any payload
        where it is empty, must behave exactly as they did."""
        for generation in (
            {"allGeneratedResults": [{"iteration": 1, "results": [_lig("Z")]}]},
            {
                "allGeneratedResults": [{"iteration": 1, "results": [_lig("Z")]}],
                "generatedResults": [],
            },
            {
                "allGeneratedResults": [{"iteration": 1, "results": [_lig("Z")]}],
                "generatedResults": None,
            },
        ):
            with self.subTest(generatedResults=generation.get("generatedResults")):
                job = self._restore(generation)
                self.assertEqual([r["smiles"] for r in job["results"]], ["Z"])
                self.assertNotIn("results_full", job)

    def test_the_last_round_is_used_not_the_first(self):
        job = self._restore(
            {
                "allGeneratedResults": [
                    {"iteration": 0, "results": [_lig("old")]},
                    {"iteration": 1, "results": [_lig("new")]},
                ]
            }
        )
        self.assertEqual([r["smiles"] for r in job["results"]], ["new"])

    def test_no_generation_block_at_all_is_tolerated(self):
        job = self._restore({})
        self.assertEqual(job["results"], [])
        self.assertNotIn("results_full", job)

    # ── all_results is deliberately left alone ──

    def test_all_results_keeps_every_round_untouched(self):
        """The per-round archive drives the round tabs and the affinity-by-round plot;
        it is the ROUNDS, not the current view, so ranking must not reach it."""
        rounds = [
            {"iteration": 0, "results": [_lig("A"), _lig("B")]},
            {"iteration": 1, "results": [_lig("C"), _lig("D")]},
        ]
        job = self._restore(
            {
                "allGeneratedResults": rounds,
                "generatedResults": [_lig("D", _original_idx=1)],
            }
        )
        self.assertEqual(
            [[r["smiles"] for r in rd["results"]] for rd in job["all_results"]],
            [["A", "B"], ["C", "D"]],
        )
        self.assertEqual([r["smiles"] for r in job["results"]], ["D"])

    def test_generated_history_still_covers_every_round(self):
        """Diversity dedup works off every SMILES ever generated, not the current
        view, so a truncating rank & select must not shrink it."""
        job = self._restore(
            {
                "allGeneratedResults": [
                    {"iteration": 0, "results": [_lig("A"), _lig("B")]},
                    {"iteration": 1, "results": [_lig("C")]},
                ],
                "generatedResults": [_lig("C", _original_idx=0)],
            }
        )
        self.assertEqual(job["generated_history"], ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
