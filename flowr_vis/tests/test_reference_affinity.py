"""The reference ligand's PREDICTED affinity: who computes it, and when it is a lie.

The reference card used to show one number and the generated cards another, and
the two were different quantities -- an experimental value crawled out of the
uploaded SDF's property tags versus the model's own prediction. Running the
affinity head on the reference puts both on one scale. What that costs is a
number whose truth depends on *which molecule* and *which checkpoint* produced
it, so most of this file is about the ways it can go stale.

Pinned here:

* the affinity head is CHECKED before it is used. ``LigandGenerator.forward``
  always writes an ``"affinity"`` key and leaves it ``None`` when the heads are
  absent, so ``predict_affinity_batch``'s own ``assert "affinity" in output``
  passes and the next line raises a bare TypeError. Without the check in front
  of it, a checkpoint trained without ``--predict_affinity`` turns every Generate
  into an internal error instead of a "this model does not predict affinity";
* the scoring runs AFTER sampling and inside a blanket ``except``, because the
  molecules are the product. ``predict_affinity_batch`` calls
  ``L.seed_everything``, so running it first would change which molecules come
  out; raising would turn a finished round into a failed one;
* ``model.inpainting_mode`` -- mutated on the shared model singleton by the
  generation path -- is reset for the scoring pass and restored in a ``finally``,
  so a scaffold-hopping run and a de novo run score the same reference the same;
* every server endpoint that repoints the reference ligand or changes which
  checkpoint runs drops the stored prediction, and the two that only re-render
  hydrogens do NOT (they never touch ``ligand_path``);
* the value survives a session save/restore the way the experimental one does.

NOT covered here, and it needs a GPU: the number itself. Nothing in this file
runs a model, so the arithmetic of ``predict_affinity_batch`` and the pocket that
``load_data_from_pdb`` cuts for it are exercised only by
``flowr/predict/predict_from_pdb.py``, which this code deliberately mirrors.
The client half -- which chip the card draws, which line the plot draws -- is in
tests/js/scenarios_coverage.js.
"""

import ast
import asyncio
import json
import sys
import tempfile
import types
import warnings
import unittest
from pathlib import Path

_VIS_DIR = Path(__file__).resolve().parents[1]
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    import server
except ImportError as exc:  # needs the `vis` extra
    server = None
    _SERVER_IMPORT_ERROR = str(exc)

try:
    import worker
except ImportError as exc:
    worker = None
    _WORKER_IMPORT_ERROR = str(exc)

WORKER_TREE = ast.parse((_VIS_DIR / "worker.py").read_text())
SERVER_TREE = ast.parse((_VIS_DIR / "server.py").read_text())
APP_JS = (_VIS_DIR / "frontend" / "app.js").read_text()

MOL_BLOCK = """\

     RDKit          3D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
    1.5000    0.0000    0.0000 O   0  0
  1  2  1  0
M  END
$$$$
"""


def _function(tree, name):
    # Both kinds: every FastAPI route here is an `async def`, and the helpers
    # around them are not.
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    raise AssertionError(f"{name}() is gone; re-anchor this test or drop it")


def _calls_named(tree, name):
    """Every call in `tree` to `name` or `<something>.name`."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Attribute) and func.attr == name) or (
            isinstance(func, ast.Name) and func.id == name
        ):
            found.append(node)
    return found


def _js_function_body(src: str, name: str) -> str:
    """The text of one top-level function in app.js, by brace matching.

    There is no JS parser here (no node dependency from python, and app.js is
    one 12k-line script with no module system), but the declarations are all at
    column 0, so finding `function <name>(` and counting braces is exact enough
    to answer "does THIS function contain that call" -- which is the question a
    deleted call site needs asking.
    """
    for prefix in ("async function ", "function "):
        head = f"{prefix}{name}("
        start = src.find(f"\n{head}")
        if start != -1:
            break
    else:
        raise AssertionError(f"app.js has no top-level function {name}()")
    # Past the parameter list first: a default value such as `progress = {}`
    # otherwise looks like the start of the body.
    i = src.index("(", start)
    parens = 0
    while True:
        if src[i] == "(":
            parens += 1
        elif src[i] == ")":
            parens -= 1
            if parens == 0:
                break
        i += 1
    open_brace = src.index("{", i)
    depth = 0
    for i in range(open_brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace : i + 1]
    raise AssertionError(f"{name}() in app.js has unbalanced braces")


# ---------------------------------------------------------------------------
#  The affinity-head gate
# ---------------------------------------------------------------------------


def _fake_model(decoder_flag=None):
    """A model object shaped like the only two things the gate reads."""
    gen = types.SimpleNamespace()
    if decoder_flag is not None:
        gen.ligand_dec = types.SimpleNamespace(predict_affinity=decoder_flag)
    return types.SimpleNamespace(gen=gen)


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class AffinityHeadGateTests(unittest.TestCase):
    def test_the_live_decoder_is_believed_over_hparams(self):
        # load_model() builds the decoder from the CHECKPOINT's hyper_parameters,
        # so the decoder is what actually has (or lacks) the heads. An hparams
        # dict that says otherwise -- a warm start, a hand-edited namespace --
        # must not win, in either direction.
        self.assertTrue(
            worker._model_has_affinity_head(_fake_model(True), {"predict_affinity": False})
        )
        self.assertFalse(
            worker._model_has_affinity_head(_fake_model(False), {"predict_affinity": True})
        )

    def test_hparams_is_the_fallback_when_the_decoder_is_not_reachable(self):
        for hp, expected in (
            ({"predict_affinity": True}, True),
            ({"predict_affinity": False}, False),
            ({}, False),  # absent reads as "no head", never as "probably yes"
        ):
            with self.subTest(hparams=hp):
                self.assertEqual(
                    expected, worker._model_has_affinity_head(_fake_model(), hp)
                )

    def test_a_non_bool_decoder_flag_falls_through_rather_than_being_truthy(self):
        # A Mock, a tensor or a string here would make `if flag:` say yes about a
        # model with no heads, which is the crash this whole gate exists to avoid.
        self.assertFalse(
            worker._model_has_affinity_head(
                _fake_model("yes"), {"predict_affinity": False}
            )
        )


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class ReferenceScoringGuardTests(unittest.TestCase):
    """What _predict_reference_affinity answers without ever touching a GPU."""

    def _config(self):
        return worker._GenerationConfig(
            gen_mode="denovo",
            fixed_atoms=[],
            n_samples=1,
            batch_size=1,
            integration_steps=10,
            pocket_cutoff=6.0,
        )

    def _call(self, job, model, hparams):
        return worker._predict_reference_affinity(
            job, self._config(), model, hparams, None, None, None, None
        )

    def test_no_reference_ligand_means_no_answer_at_all(self):
        # De novo / pocket-only: the pocket was not cut around a ligand. None,
        # not a "failed" status -- there is nothing to report, and the card shows
        # no affinity row rather than a dash with an excuse.
        for job in ({}, {"ligand_path": ""}, {"ligand_path": None}):
            with self.subTest(job=job):
                self.assertIsNone(self._call(job, _fake_model(True), {}))

    def test_a_model_without_the_head_says_so_instead_of_being_run(self):
        answer = self._call(
            {"ligand_path": "/tmp/ref.sdf", "protein_path": "/tmp/p.pdb"},
            _fake_model(False),
            {"predict_affinity": False},
        )
        self.assertEqual("unsupported", answer["status"])
        self.assertIsNone(answer["values"])
        self.assertIn("does not predict affinity", answer["detail"])

    def test_the_gate_sits_in_FRONT_of_the_affinity_import(self):
        """Not merely before the call: before the module is even imported.

        The import is the first thing after the gate, so making it explode is a
        way to prove the gate returned first without needing a pocket, a
        dataloader or a model on this machine.
        """
        sentinel = sys.modules.get("flowr.predict.predict")
        sys.modules["flowr.predict.predict"] = None  # `from ... import x` -> error
        try:
            answer = self._call(
                {"ligand_path": "/tmp/ref.sdf", "protein_path": "/tmp/p.pdb"},
                _fake_model(False),
                {},
            )
        finally:
            if sentinel is None:
                del sys.modules["flowr.predict.predict"]
            else:
                sys.modules["flowr.predict.predict"] = sentinel
        self.assertEqual("unsupported", answer["status"])

    def test_a_cancel_is_honoured_before_the_forward_pass_is_paid_for(self):
        """A cancel at 97% must not buy a pocket rebuild and an affinity pass.

        The check sits before the lazy import, so poisoning the import proves it
        raised first (the same trick as the head gate above).
        """
        job = {
            "ligand_path": "/tmp/ref.sdf",
            "protein_path": "/tmp/p.pdb",
            # The flag _raise_if_cancelled() reads; the server sets it on the
            # worker's job when the user presses Cancel.
            "cancelled": True,
        }
        sentinel = sys.modules.get("flowr.predict.predict")
        sys.modules["flowr.predict.predict"] = None
        try:
            with self.assertRaises(worker._JobCancelled):
                self._call(job, _fake_model(True), {"predict_affinity": True})
        finally:
            if sentinel is None:
                del sys.modules["flowr.predict.predict"]
            else:
                sys.modules["flowr.predict.predict"] = sentinel

    def test_the_provenance_rides_along_with_every_answer(self):
        """The two settings that change the number, reported with it.

        The card's tooltip states the pocket cutoff rather than leaving the user
        to guess which one the reference was scored at -- it rides the generation
        slider (6 A by default) and is NOT scripts/predict_aff.sl's 7.
        """
        answer = self._call(
            {"ligand_path": "/tmp/ref.sdf", "protein_path": "/tmp/p.pdb"},
            _fake_model(False),
            {},
        )
        self.assertEqual(6.0, answer["pocket_cutoff"])
        self.assertEqual(worker._REF_AFFINITY_NOISE_SCALE, answer["noise_scale"])

    def test_the_four_keys_are_the_four_the_results_use(self):
        # The reference and the molecules it is compared with have to be keyed
        # identically all the way to the browser, or the card leads with one
        # head's number while the cards beside it lead with another's.
        self.assertEqual(("pic50", "pki", "pkd", "pec50"), worker._AFFINITY_KEYS)
        for key in worker._AFFINITY_KEYS:
            with self.subTest(key=key):
                self.assertIn(f'"{key}"', (_VIS_DIR / "worker.py").read_text())
                self.assertIn(f"{key}:", APP_JS)


# ---------------------------------------------------------------------------
#  Where the scoring sits, read off worker.py's AST
# ---------------------------------------------------------------------------


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
class ScoringPlacementTests(unittest.TestCase):
    def setUp(self):
        self.run_gen = _function(WORKER_TREE, "_run_flowr_generation")
        calls = _calls_named(self.run_gen, "_predict_reference_affinity")
        self.assertEqual(
            1,
            len(calls),
            "_run_flowr_generation must score the reference exactly once per run",
        )
        self.call = calls[0]

    def test_it_runs_after_the_last_molecule_is_sampled(self):
        """Ordering is load-bearing, not tidiness.

        predict_affinity_batch() calls torch.manual_seed and L.seed_everything.
        Scoring the reference BEFORE sampling would therefore move the
        generator's RNG, and the molecules a run produces would differ from the
        same run without this feature -- a silent change to the product.
        """
        sampling = _calls_named(self.run_gen, "generate_ligands_per_target")
        self.assertEqual(1, len(sampling))
        self.assertGreater(
            self.call.lineno,
            sampling[0].lineno,
            "the reference scoring moved above the sampling loop; it reseeds the "
            "RNG, so the generated set would no longer be reproducible",
        )

    def test_a_failure_cannot_fail_the_run(self):
        """The molecules are the product; the reference number is an extra."""
        guarded = False
        for node in ast.walk(self.run_gen):
            if not isinstance(node, ast.Try):
                continue
            if not _calls_named(node, "_predict_reference_affinity"):
                continue
            for handler in node.handlers:
                caught = handler.type
                if isinstance(caught, ast.Name) and caught.id == "Exception":
                    guarded = True
        self.assertTrue(
            guarded,
            "the _predict_reference_affinity() call is no longer inside a "
            "try/except Exception, so a reference that cannot be scored now "
            "throws away a finished round of molecules",
        )

    def test_a_cancel_and_an_OOM_are_NOT_absorbed(self):
        """Two failures that may not be downgraded to a note on the card.

        A cancel: the user asked for the run to stop, and reporting the job as
        completed with "Reference affinity not predicted: <cancel message>" is
        the opposite. An OOM: the GPU is already over budget, and
        _generation_worker rewrites that one message into the actionable "reduce
        batch size!", which a detail string on the reference card never reaches.
        """
        tries = [
            node
            for node in ast.walk(self.run_gen)
            if isinstance(node, ast.Try)
            and _calls_named(node, "_predict_reference_affinity")
        ]
        self.assertEqual(1, len(tries))
        handlers = tries[0].handlers

        cancel = [
            h
            for h in handlers
            if isinstance(h.type, ast.Tuple)
            and {n.id for n in h.type.elts if isinstance(n, ast.Name)}
            == {"_JobCancelled", "GenerationCancelled"}
        ]
        self.assertEqual(1, len(cancel), "no handler re-raises a cancellation")
        self.assertTrue(
            all(isinstance(st, ast.Raise) for st in cancel[0].body),
            "the cancellation handler does something other than re-raise",
        )
        self.assertLess(
            handlers.index(cancel[0]),
            next(
                i
                for i, h in enumerate(handlers)
                if isinstance(h.type, ast.Name) and h.type.id == "Exception"
            ),
            "the cancellation handler is after the blanket one, so it never runs",
        )

        blanket = [
            h
            for h in handlers
            if isinstance(h.type, ast.Name) and h.type.id == "Exception"
        ][0]
        dumped = ast.dump(ast.Module(body=blanket.body, type_ignores=[]))
        self.assertIn("CUDA out of memory", dumped)
        self.assertTrue(
            any(isinstance(node, ast.Raise) for node in ast.walk(blanket)),
            "the blanket handler never re-raises, so an OOM here is swallowed",
        )

    def test_the_result_reaches_the_return_value(self):
        returns = [
            node
            for node in ast.walk(self.run_gen)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
        ]
        self.assertTrue(returns, "_run_flowr_generation no longer returns a dict")
        keys = {
            k.value
            for r in returns
            for k in r.value.keys
            if isinstance(k, ast.Constant)
        }
        self.assertIn("ref_pred_affinity", keys)

    def test_the_inpainting_mode_reset_is_undone_in_a_finally(self):
        """The model is a singleton shared by every job on this worker.

        _run_flowr_generation sets model.inpainting_mode for the run, and
        fm_pocket.forward feeds it into _get_times, so the scoring pass turns it
        off to match flowr/predict/predict_from_pdb.py. Leaving it off would make
        the NEXT inpainting run generate as if it were de novo.
        """
        fn = _function(WORKER_TREE, "_predict_reference_affinity")
        tries = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Try) and node.finalbody
        ]
        self.assertTrue(
            tries,
            "the inpainting-mode reset has no finally: a raise inside the "
            "scoring pass now leaks it onto the shared model",
        )
        restored = ast.dump(ast.Module(body=tries[0].finalbody, type_ignores=[]))
        self.assertIn("inpainting_mode", restored)
        self.assertIn("inpainting_mode_inf", restored)

    def test_the_prop_read_back_is_guarded_against_non_finite_values(self):
        """Pinned on the AST too, because the behavioural test needs examples/.

        UnusableReferenceValueTests below proves what the guard DOES; this one
        survives a checkout without the fixtures, where that class is skipped
        and the regression would otherwise ship unnoticed.
        """
        fn = _function(WORKER_TREE, "_predict_reference_affinity")
        self.assertTrue(
            _calls_named(fn, "isfinite"),
            "the affinity values read off the scored mol are no longer checked "
            "for finiteness; float('nan') parses without raising and Starlette "
            "refuses the response that carries it",
        )

    def test_the_cost_is_reported_in_the_run_metrics(self):
        """"Measure it if you can" -- so it is measured on every run, not once.

        The metrics panel is the only place a user can see what the extra
        forward pass cost on their hardware.
        """
        src = (_VIS_DIR / "worker.py").read_text()
        self.assertIn("Reference affinity (predicted,", src)
        self.assertIn("Reference affinity not predicted:", src)


# ---------------------------------------------------------------------------
#  The plumbing, run for real against a stub model
# ---------------------------------------------------------------------------

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"

# The smallest hparams dict load_util() and load_data_from_pdb() read. Not a
# fixture of a real checkpoint -- `coord_scale: 1.0` in particular is what the
# released checkpoints carry, and load_util leaves `coord_std` UNBOUND for any
# other value, so a run with a scaled checkpoint would NameError inside flowr
# for the generation path too, not just here.
_HPARAMS = {
    "coord_scale": 1.0,
    "val-ligand-prior-type-noise": "uniform-sample",
    "val-ligand-prior-bond-noise": "uniform-sample",
    "val-ligand-type-interpolation": "unmask",
    "flow_interactions": False,
    "predict_interactions": False,
    "interaction_conditional": False,
    "remove_hs": True,
    "remove_aromaticity": True,
    "add_feats": False,
    "predict_affinity": True,
}

_VALUES = {"pic50": 7.125, "pki": 6.8, "pkd": 7.0, "pec50": 6.4}


class _StubModel:
    """Everything predict_affinity_batch() touches, except the network itself.

    The builder is a REAL MolBuilder, so the ligand/pocket extraction, the
    zero-COM bookkeeping and the recovery of the input ligand as an RDKit mol all
    run for real; only the forward pass is replaced. That is the whole part of
    this path that needs a GPU, and the only part a stub can stand in for.
    """

    def __init__(self, builder, predict_affinity=True, values=None):
        import torch

        self._torch = torch
        self.builder = builder
        # What the four heads "predict". Overridden by the tests that need a
        # head to come back broken; a str is passed through to SetProp
        # untouched, which is the only way to reach the unparseable branch.
        self._values = _VALUES if values is None else values
        self.coord_scale = 1.0
        # As _run_flowr_generation leaves them for an inpainting run: the scoring
        # pass has to turn them off and put them back.
        self.inpainting_mode = True
        self.inpainting_mode_inf = "fragment"
        self.gen = types.SimpleNamespace(
            ligand_dec=types.SimpleNamespace(predict_affinity=predict_affinity)
        )
        self.seen_inpainting = []
        # The coordinates the head was actually shown, so a test can assert on
        # the POSE and not only on the number that came back. A stub returning
        # constants cannot otherwise notice anything about its input.
        self.seen_coords = []

    def _predict_affinity(self, ligand_prior, ligand_data, pocket_data, times):
        self.seen_inpainting.append((self.inpainting_mode, self.inpainting_mode_inf))
        self.seen_coords.append(ligand_data["coords"].detach().clone())
        n = ligand_data["coords"].size(0)
        return {
            "coords": ligand_data["coords"],
            "mask": ligand_data["mask"],
            "affinity": {
                k: v if isinstance(v, str) else self._torch.full((n,), float(v))
                for k, v in self._values.items()
            },
        }


class _ScoresTheReferenceForReal:
    """Drives _predict_reference_affinity() end to end against _StubModel.

    A mixin, not a base TestCase, so the two classes below share one pocket
    build and one vocabulary rather than two copies of this boilerplate.
    """

    @classmethod
    def setUpClass(cls):
        from flowr.models.mol_builder import MolBuilder
        from flowr.scriptutil import _build_vocab, _build_vocab_charges

        cls.vocab = _build_vocab()
        cls.vocab_charges = _build_vocab_charges()
        cls.builder = MolBuilder(cls.vocab, cls.vocab_charges)

    def _config(self, **extra):
        return worker._GenerationConfig(
            gen_mode=extra.pop("gen_mode", "scaffold_hopping"),
            fixed_atoms=[],
            n_samples=1,
            batch_size=1,
            integration_steps=10,
            pocket_cutoff=6.0,
            coord_noise_scale=extra.pop("coord_noise_scale", 0.1),
            seed=7,
            **extra,
        )

    def _job(self):
        return {
            "job_id": "refaff-test",
            "protein_path": str(EXAMPLES / "tyk2_protein.pdb"),
            "ligand_path": str(EXAMPLES / "tyk2_ligands.sdf"),
        }

    def _score(self, model, **cfg):
        # flowr's pocket processing emits ~400 numpy/biotite DeprecationWarnings
        # per call. They are not this code's and they bury the suite's own
        # summary, so they are muted here and nowhere else.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            return worker._predict_reference_affinity(
                self._job(),
                self._config(**cfg),
                model,
                _HPARAMS,
                self.vocab,
                self.vocab_charges,
                None,
                None,
            )


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
@unittest.skipUnless(
    (EXAMPLES / "tyk2_protein.pdb").is_file(), "examples/ fixtures are missing"
)
class PlumbingTests(_ScoresTheReferenceForReal, unittest.TestCase):
    """The pocket, the dataloader and the prop read-back, actually executed.

    This is the test that catches the realistic breakage: one key missing from
    the Namespace _predict_reference_affinity() builds, or an interpolant
    configured so the posterior no longer carries what predict_affinity_batch
    reads off it. Everything here runs on CPU in about a second.
    """

    def test_all_four_values_come_back_keyed_as_the_results_are(self):
        model = _StubModel(self.builder)
        answer = self._score(model)
        self.assertEqual("ok", answer["status"])
        self.assertIsNone(answer["detail"])
        self.assertEqual(
            {k: round(v, 4) for k, v in _VALUES.items()},
            answer["values"],
            "the card leads with whichever type the generated cards lead with, so "
            "all four have to be carried, keyed exactly as _build_result_dicts "
            "keys them on the molecules",
        )

    def test_the_pass_runs_with_inpainting_off_and_puts_it_back(self):
        # Both halves matter. Off during the pass, or a scaffold-hopping run
        # would score the reference differently from a de novo one; back on
        # afterwards, or the NEXT inpainting run on this worker generates as if
        # it were de novo, because the model is a singleton.
        model = _StubModel(self.builder)
        self._score(model)
        self.assertEqual([(False, None)], model.seen_inpainting)
        self.assertEqual((True, "fragment"), (model.inpainting_mode, model.inpainting_mode_inf))

    def test_the_pose_is_scored_as_uploaded_whatever_the_run_asked_for(self):
        """The reference pass does not ride the generation's "Add noise" setting.

        ``predict_affinity_batch`` jitters the ligand's coordinates by
        ``noise_scale`` before reading the head. Taking that from the run's own
        ``coord_noise_scale`` -- which is the "Add noise" checkbox, a SAMPLING
        prior setting -- meant an unrelated generation option silently moved the
        reference's number: the same molecule and the same checkpoint reported a
        different affinity depending on a tickbox. See
        worker._REF_AFFINITY_NOISE_SCALE.

        Asserted on the coordinates the head was shown, not on the value, because
        the stub's value is a constant and so could never notice.
        """
        import torch

        quiet = _StubModel(self.builder)
        self._score(quiet, coord_noise_scale=0.0)
        noisy = _StubModel(self.builder)
        self._score(noisy, coord_noise_scale=0.5)
        self.assertEqual(1, len(quiet.seen_coords))
        self.assertTrue(
            torch.equal(quiet.seen_coords[0], noisy.seen_coords[0]),
            "the run's coord_noise_scale must not reach the reference pass",
        )

    def test_the_same_reference_and_checkpoint_give_the_same_number(self):
        # With no jitter the answer is a pure function of (reference file, pocket
        # cutoff, checkpoint), so the card cannot show a different number for the
        # same molecule between rounds. Pinned on the pose as well as the value:
        # the value alone is a stub constant.
        import torch

        first_model = _StubModel(self.builder)
        first = self._score(first_model)
        again_model = _StubModel(self.builder)
        again = self._score(again_model)
        self.assertEqual(first, again)
        self.assertTrue(
            torch.equal(first_model.seen_coords[0], again_model.seen_coords[0])
        )

    def test_the_noise_constant_is_zero(self):
        # A one-line decision, pinned so that changing it is deliberate and shows
        # up in review. scripts/predict_aff.sl uses 0.1 but averages FOUR seeds;
        # the UI scores once, so a non-zero value would put un-averaged variance
        # into a single number compared against a whole distribution.
        self.assertEqual(0.0, worker._REF_AFFINITY_NOISE_SCALE)

    def test_a_model_without_the_head_never_reaches_the_pass(self):
        model = _StubModel(self.builder, predict_affinity=False)
        answer = self._score(model)
        self.assertEqual("unsupported", answer["status"])
        self.assertEqual([], model.seen_inpainting)
        self.assertEqual(
            (True, "fragment"),
            (model.inpainting_mode, model.inpainting_mode_inf),
            "returning early must not disturb the shared model either",
        )

    def test_an_unreadable_protein_raises_for_the_caller_to_absorb(self):
        """It raises HERE; _run_flowr_generation is where it stops.

        Keeping the failure a raise means the reason reaches the user verbatim
        (the worker puts it in the metrics line) instead of being flattened into
        a generic "failed" by a swallow at this level.
        """
        job = self._job()
        job["protein_path"] = str(EXAMPLES / "does-not-exist.pdb")
        with self.assertRaises(Exception):
            worker._predict_reference_affinity(
                job,
                self._config(),
                _StubModel(self.builder),
                _HPARAMS,
                self.vocab,
                self.vocab_charges,
                None,
                None,
            )


# ---------------------------------------------------------------------------
#  Values that must not be passed on
# ---------------------------------------------------------------------------


@unittest.skipIf(worker is None, "flowr_vis worker needs the `vis` extra")
@unittest.skipUnless(
    (EXAMPLES / "tyk2_protein.pdb").is_file(), "examples/ fixtures are missing"
)
class UnusableReferenceValueTests(_ScoresTheReferenceForReal, unittest.TestCase):
    """A head that returns NaN must not take the response down with it.

    ``predict_affinity_batch`` writes every prediction through
    ``mol.SetProp(key, str(val))``, so a NaN arrives here as the string "nan" --
    which ``float()`` parses WITHOUT raising. It therefore slips past
    ``except (ValueError, TypeError)``, and ``round(float("nan"), 4)`` is NaN
    rather than an OverflowError, so the unguarded loop put it straight into the
    answer. Starlette's ``JSONResponse`` then refuses the whole payload with
    ValueError("Out of range float values are not JSON compliant"), which is why
    key absence alone is not the thing worth asserting: the last test here
    serialises for real.

    Same hazard and same guard as _build_result_dicts() on the generated
    molecules (tests/test_generated_affinity.py).
    """

    def _answer(self, **values):
        full = dict.fromkeys(worker._AFFINITY_KEYS, 0.0)
        full.update(values)
        return self._score(_StubModel(self.builder, values=full))

    def test_a_nan_head_yields_no_key_for_itself(self):
        answer = self._answer(pic50=float("nan"))
        self.assertEqual("ok", answer["status"])
        self.assertNotIn(
            "pic50",
            answer["values"],
            "absent, not None: the card and the plot pick the lead key off the "
            "keys that are PRESENT, and a None there draws an empty row",
        )
        self.assertEqual({"pki", "pkd", "pec50"}, set(answer["values"]))

    def test_inf_and_minus_inf_are_skipped_the_same_way(self):
        for bad in (float("inf"), float("-inf")):
            with self.subTest(value=bad):
                answer = self._answer(pic50=bad)
                self.assertEqual("ok", answer["status"])
                self.assertNotIn("pic50", answer["values"])

    def test_an_unparseable_value_is_still_skipped(self):
        # The pre-existing except-clause behaviour, pinned so that reshaping the
        # loop around isfinite() does not quietly lose it.
        answer = self._answer(pic50="abc")
        self.assertEqual("ok", answer["status"])
        self.assertNotIn("pic50", answer["values"])

    def test_a_usable_value_still_round_trips_to_four_places(self):
        answer = self._answer(pic50=7.1234567)
        self.assertEqual(7.1235, answer["values"]["pic50"])

    def test_every_head_non_finite_reports_failed_rather_than_an_empty_ok(self):
        """What the `if not values:` branch does once nothing survives the guard.

        Before the guard this case returned status "ok" carrying four NaNs; now
        every key is skipped, `values` is empty, and the existing branch turns it
        into the same "failed" the rest of this path already uses. That is the
        right answer -- the molecules are untouched, the card draws its
        "pred. failed" chip with the detail in the tooltip, and
        _run_flowr_generation appends "Reference affinity not predicted: ..." to
        the metrics panel. No caller treats "failed" as fatal: worker.py only
        branches on status == "ok", and app.js's _refPredValue() /
        _refCardAffHtml() do the same.
        """
        answer = self._answer(**dict.fromkeys(worker._AFFINITY_KEYS, float("nan")))
        self.assertEqual("failed", answer["status"])
        self.assertIsNone(answer["values"])
        self.assertEqual("the affinity head produced no usable value", answer["detail"])
        self.assertEqual(6.0, answer["pocket_cutoff"], "provenance still rides along")

    def test_the_answer_survives_json_serialisation(self):
        """The failure this guard exists for, reproduced rather than reasoned about.

        /job/{id} hands this dict back inside the completed job, so one NaN here
        used to raise out of the response and take the finished molecules with it.
        """
        from starlette.responses import JSONResponse

        for bad in (float("nan"), float("inf"), float("-inf"), "abc"):
            with self.subTest(value=bad):
                answer = self._answer(pic50=bad)
                JSONResponse({"ref_pred_affinity": answer})  # must not raise
        all_bad = self._answer(**dict.fromkeys(worker._AFFINITY_KEYS, float("nan")))
        JSONResponse({"ref_pred_affinity": all_bad})  # must not raise either


# ---------------------------------------------------------------------------
#  The relay: worker job -> /job/{id} -> server job -> /job/{id}
# ---------------------------------------------------------------------------


class RelayTests(unittest.TestCase):
    """Four hops, and a value dropped at any one of them is invisible."""

    def _kwarg_names(self, tree, func_name, call_name):
        names = set()
        for call in _calls_named(_function(tree, func_name), call_name):
            names.update(kw.arg for kw in call.keywords if kw.arg)
        return names

    def test_the_worker_stores_it_on_the_job(self):
        self.assertIn(
            "ref_pred_affinity",
            self._kwarg_names(WORKER_TREE, "_generation_worker", "update"),
        )

    def test_the_worker_answers_with_it(self):
        self.assertIn(
            "ref_pred_affinity",
            self._kwarg_names(WORKER_TREE, "get_job", "update"),
        )

    def test_the_server_poller_reads_it_off_the_worker_reply(self):
        self.assertIn(
            "ref_pred_affinity",
            self._kwarg_names(SERVER_TREE, "_poll_worker_loop", "update"),
        )

    def test_the_server_answers_with_it(self):
        self.assertIn(
            "ref_pred_affinity",
            self._kwarg_names(SERVER_TREE, "get_job", "update"),
        )

    def test_the_page_reads_it_from_the_completed_job(self):
        self.assertIn("data.ref_pred_affinity", APP_JS)


# ---------------------------------------------------------------------------
#  Invalidation
# ---------------------------------------------------------------------------


@unittest.skipIf(server is None, "vis extra not installed")
class StalenessTests(unittest.TestCase):
    """A prediction is true for one molecule scored by one checkpoint."""

    # (endpoint, why it must drop the prediction)
    MUST_DROP = {
        "upload_ligand": "a different reference molecule",
        "set_reference": "a different reference molecule",
        "select_conformer": "the same molecule in a different pose",
        "swap_checkpoint": "a different model",
        "_proxy_active_learning": "a finetune IS a different model",
    }

    # Deliberately exempt: these two return a re-rendered SDF for the viewer and
    # never repoint job["ligand_path"], so the file the worker would score is
    # unchanged -- and the model strips hydrogens itself before featurising, so
    # the change is invisible to the affinity head either way.
    MUST_NOT_DROP = ("ligand_remove_hs", "ligand_add_hs")

    def test_the_helper_forgets_the_value(self):
        job = {"ref_pred_affinity": {"status": "ok"}, "ligand_path": "/x.sdf"}
        server._drop_ref_pred_affinity(job)
        self.assertNotIn("ref_pred_affinity", job)
        self.assertIn("ligand_path", job, "it must forget nothing else")

    def test_it_is_idempotent_in_what_it_forgets(self):
        job = {}
        server._drop_ref_pred_affinity(job)  # must not KeyError
        self.assertNotIn("ref_pred_affinity", job)

    def test_each_invalidation_moves_the_epoch_a_run_in_flight_is_judged_by(self):
        """Popping alone let the next poll write the value straight back.

        A generation already running was handed the PREVIOUS reference (or will
        run on the previous checkpoint) and answers minutes later, into
        _poll_worker_loop. So the counter moves on every invalidation and the
        poll loop compares the value it snapshotted at submit time.
        """
        job = {"ref_pred_affinity": {"status": "ok"}}
        server._drop_ref_pred_affinity(job)
        first = job["ref_pred_epoch"]
        server._drop_ref_pred_affinity(job)
        self.assertGreater(job["ref_pred_epoch"], first)

    def test_the_poll_loop_takes_the_epoch_and_compares_it(self):
        """Read off the AST: the loop itself needs a live worker to drive.

        What is checked is that the snapshot is a PARAMETER of the poll loop
        (so it is taken at submit time, not read fresh when the reply lands --
        which would always compare equal) and that the stored value is gated on
        it.
        """
        loop = _function(SERVER_TREE, "_poll_worker_loop")
        names = [a.arg for a in loop.args.args]
        self.assertIn(
            "ref_pred_epoch",
            names,
            "the poll loop no longer takes the epoch, so it cannot tell a reply "
            "about the current reference from one about a replaced one",
        )
        body = ast.dump(loop)
        self.assertIn("ref_pred_epoch", body)
        self.assertIn("ref_pred_affinity", body)

        proxy = _function(SERVER_TREE, "_proxy_generation")
        calls = _calls_named(proxy, "_poll_worker_loop")
        self.assertTrue(calls, "_proxy_generation no longer drives the poll loop")
        for call in calls:
            self.assertIn(
                "ref_pred_epoch",
                [kw.arg for kw in call.keywords],
                "a /generate branch starts the poll loop without the snapshot, "
                "so a reference replaced during that run keeps its stale number",
            )

    def test_clearing_the_history_drops_it_too(self):
        # The number is still the reference's and still this checkpoint's, but it
        # is stamped with the round it was computed in and every round has just
        # been deleted.
        self.assertTrue(
            _calls_named(
                _function(SERVER_TREE, "clear_history"), "_drop_ref_pred_affinity"
            ),
            "a value labelled 'round 3' beside an empty history is worse than no "
            "value; the next Generate puts a fresh one back",
        )

    def test_every_endpoint_that_invalidates_it_says_so(self):
        for func, why in self.MUST_DROP.items():
            with self.subTest(endpoint=func, reason=why):
                self.assertTrue(
                    _calls_named(
                        _function(SERVER_TREE, func), "_drop_ref_pred_affinity"
                    ),
                    f"{func}() means {why}, so the reference's predicted affinity "
                    "it leaves behind was computed for something else",
                )

    def test_the_hydrogen_endpoints_leave_it_alone(self):
        for func in self.MUST_NOT_DROP:
            with self.subTest(endpoint=func):
                self.assertFalse(
                    _calls_named(
                        _function(SERVER_TREE, func), "_drop_ref_pred_affinity"
                    ),
                    f"{func}() does not change the ligand file the model scores, "
                    "so dropping the prediction only costs the user the number "
                    "for no gain. If this is now wrong, say why in the comment "
                    "on _drop_ref_pred_affinity().",
                )

    # Every page path that has to forget the value by hand. A change of
    # REFERENCE needs no entry: those paths replace state.ligandData wholesale,
    # which takes the prediction with the rest of the old molecule's data.
    PAGE_MUST_FORGET = {
        "confirmLoadCheckpoint": "the user picked another checkpoint by hand",
        "_pollActiveLearning": "a finetune produced a new model",
        "_repairRecoveredJob": "the finetuned model is gone; this falls back to base",
        "restoreSession": "the saved finetune could not be found on the server",
        "_executeClearAll": "the round the value is stamped with no longer exists",
    }

    def test_the_page_forgets_it_whenever_the_model_changes(self):
        """The server's copy is not the one the card reads.

        app.js keeps its own so the card can draw without a round trip, and
        nothing replaces state.ligandData when only the model changes -- each of
        these has to clear it by hand. Matched on the call, because the four of
        them share one helper (_forgetRefPredAffinity) and a deleted CALL is the
        mutation that used to survive.
        """
        for func, why in self.PAGE_MUST_FORGET.items():
            with self.subTest(fn=func, reason=why):
                body = _js_function_body(APP_JS, func)
                self.assertIn(
                    "_forgetRefPredAffinity()",
                    body,
                    f"{func}() means {why}, so the prediction it leaves on the "
                    "card is attributed to a model that is not running",
                )

    def test_the_helper_is_the_only_writer_of_null_on_the_page(self):
        # One place that clears it, one place that redraws what showed it. Two
        # copies of the clear is how the redraw came to be missing from one.
        self.assertEqual(
            1,
            APP_JS.count("state.ligandData.ref_pred_affinity = null"),  # NOSONAR
            "clearing the value is _forgetRefPredAffinity()'s job; a second "
            "inline clear will not redraw the card or a visible plot",
        )


# ---------------------------------------------------------------------------
#  Save / restore
# ---------------------------------------------------------------------------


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
class SessionRoundTripTests(unittest.TestCase):
    """It has to survive a save and a reload, like the experimental value does."""

    PREDICTION = {
        "status": "ok",
        "values": {"pic50": 7.12, "pki": 6.8, "pkd": 7.0, "pec50": 6.4},
        "detail": None,
        "round": 2,
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name).resolve()
        self._old_upload_dir = server.UPLOAD_DIR
        server.UPLOAD_DIR = root / "uploads"
        server.UPLOAD_DIR.mkdir(parents=True)
        self._old_jobs = dict(server.JOBS)
        server.JOBS.clear()
        self._old_rate_limits = dict(server._rate_limits)
        server._rate_limits.clear()

    def tearDown(self):
        server.UPLOAD_DIR = self._old_upload_dir
        server.JOBS.clear()
        server.JOBS.update(self._old_jobs)
        server._rate_limits.clear()
        server._rate_limits.update(self._old_rate_limits)
        self._tmp.cleanup()

    def _restore(self, ligand: dict):
        out = asyncio.run(
            server.restore_session(_request({"version": 1, "ligand": ligand}))
        )
        return server.JOBS[out["job_id"]]

    def test_the_payload_value_is_what_the_rebuilt_job_holds(self):
        # Nothing re-derives it: it costs a GPU forward pass and only a Generate
        # produces one, so the page's own copy is the only source there is.
        job = self._restore(
            {
                "filename": "ref.sdf",
                "sdfData": MOL_BLOCK,
                "refPredAffinity": self.PREDICTION,
            }
        )
        self.assertEqual(self.PREDICTION, job["ref_pred_affinity"])

    def test_a_session_saved_before_this_existed_restores_to_none(self):
        job = self._restore({"filename": "ref.sdf", "sdfData": MOL_BLOCK})
        self.assertIsNone(job["ref_pred_affinity"])

    def test_junk_in_that_key_is_not_carried(self):
        # The session file is user-supplied. A string there would reach
        # /job/{id} and then the card, where `rp.status` on a string is
        # undefined and the chip silently disappears -- but a number there would
        # also reach Plotly.
        for junk in ("7.4", 7.4, [], {}, True, None):
            with self.subTest(value=junk):
                job = self._restore(
                    {
                        "filename": "ref.sdf",
                        "sdfData": MOL_BLOCK,
                        "refPredAffinity": junk,
                    }
                )
                self.assertIsNone(job["ref_pred_affinity"])

    def test_the_page_saves_and_restores_the_same_key(self):
        self.assertIn("refPredAffinity: state.ligandData.ref_pred_affinity", APP_JS)
        self.assertIn("ref_pred_affinity: ligand.refPredAffinity", APP_JS)


if __name__ == "__main__":
    unittest.main()
