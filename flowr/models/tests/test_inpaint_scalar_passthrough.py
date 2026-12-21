"""Contract for the per-molecule scalar predictions that survive ligand inpainting.

`MolBuilder.inpaint_molecule` builds a BRAND-NEW output dict holding only the keys
inpainting owns (coords, atomics, charges, hybridization, bonds, mask, fragment_mask,
fragment_mode, plus interactions on request). Every other key of the prediction it was
handed used to be dropped on the floor -- including `"affinity"`, which
`fm_pocket._get_predictions` puts there when the checkpoint carries an affinity head.

`fm_pocket._generate` replaces `predicted` with the result of that call when
`final_inpaint` is on and the model is in fragment-inpainting mode, so for every
fragment-inpainting job (scaffold elaboration/hopping, linker, core/fragment growing,
substructure) the affinity vanished before `flowr.gen.generate` could write the pIC50 /
pKi / pKd / pEC50 SD properties, whose `if "affinity" in output` guard never fired.

Affinity and docking score are per-MOLECULE scalars. Inpainting rewrites per-atom geometry
and graph features; it has no bearing on a scalar property prediction, so both keys pass
through unchanged. The key names are the decoder's own: `pocket.LigandDecoder` emits
`"affinity"` and `"docking_score"`. Only the affinity arm is live today -- nothing puts
`"docking_score"` into a prediction dict, because `fm_pocket._get_predictions`
(fm_pocket.py:1504) copies it under the wrong name `"docking"`, a separate upstream defect
-- so the docking_score tests below pin forward-looking behaviour.

Two halves to the contract, and the second is the one that keeps the fix inert:

1. present in -> present out, the SAME object (the downstream consumer reads a dict of
   per-task tensors off it, so identity, not just equality, is what is asserted);
2. ABSENT in -> ABSENT out. `inpaint_molecule`/`inpaint_graph` also run on `curr` and on
   `cond_batch` inside the sampling loop (`fm_pocket._generate`, and the training paths at
   `_generate`'s call sites), and those dicts never hold either key. A `.get(key)` with a
   None default would INSERT a None affinity where there was no key at all and break the
   `if "affinity" in output` guard in `flowr.gen.generate`, so the absence is asserted as
   absence of the KEY, not as a None value.

`inpaint_graph` is a different shape: it mutates and returns the prediction dict it was
given (`prediction.update(out)`), so it already carried both keys. Its tests below are a
regression guard on that shape, not a fix -- they pass against the unfixed builder.
"""

import unittest

import torch

from flowr.models.mol_builder import MolBuilder

N_ATOMS = 6
N_TYPES = 5
N_CHARGES = 3
N_HYB = 4
N_BONDS = 5

# The keys inpaint_molecule owns and therefore always returns.
OWNED_KEYS = {
    "coords",
    "atomics",
    "charges",
    "hybridization",
    "bonds",
    "mask",
    "fragment_mask",
    "fragment_mode",
}


def _builder():
    """inpaint_molecule/inpaint_graph are pure tensor surgery: no vocabulary is touched."""
    return MolBuilder(vocab=None, vocab_charges=None)


def _batch(n_atoms=N_ATOMS, n_fragment=3):
    """A one-molecule batch whose first `n_fragment` atoms are the held-fixed fragment."""
    fragment_mask = torch.zeros(1, n_atoms, dtype=torch.bool)
    fragment_mask[:, :n_fragment] = True
    return {
        "coords": torch.randn(1, n_atoms, 3),
        "atomics": torch.rand(1, n_atoms, N_TYPES),
        "charges": torch.rand(1, n_atoms, N_CHARGES),
        "hybridization": torch.rand(1, n_atoms, N_HYB),
        "bonds": torch.rand(1, n_atoms, n_atoms, N_BONDS),
        "mask": torch.ones(1, n_atoms, dtype=torch.bool),
        "fragment_mask": fragment_mask,
        "fragment_mode": torch.ones(1, dtype=torch.long),
    }


def _affinity():
    """The shape the affinity head returns: one scalar per task, per molecule."""
    return {
        "pic50": torch.tensor([6.2321]),
        "pki": torch.tensor([7.9462]),
        "pkd": torch.tensor([7.9138]),
        "pec50": torch.tensor([6.3086]),
    }


def _docking_score():
    """The shape the docking head returns: one scalar per score, per molecule."""
    return {
        "vina_score": torch.tensor([-9.42]),
        "gnina_score": torch.tensor([-8.17]),
    }


class InpaintMoleculeScalarPassthroughTests(unittest.TestCase):
    def test_affinity_survives_inpaint_molecule(self):
        """The whole defect in one assertion: a predicted pIC50 must come back out."""
        prior, prediction = _batch(), _batch()
        affinity = _affinity()
        prediction["affinity"] = affinity

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertIn("affinity", out)
        self.assertIs(out["affinity"], affinity)
        for task, value in _affinity().items():
            self.assertTrue(torch.equal(out["affinity"][task], value))

    def test_no_affinity_key_is_invented_by_inpaint_molecule(self):
        """De novo SBDD and the in-loop `curr`/`cond_batch` calls carry no affinity.

        Asserted as absence of the KEY: `flowr.gen.generate` guards on `in`, so a None
        value would be WORSE than the drop it replaces.
        """
        prior, prediction = _batch(), _batch()
        self.assertNotIn("affinity", prediction)

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertNotIn("affinity", out)

    def test_a_present_but_none_affinity_is_carried_through_unchanged(self):
        """A checkpoint with no affinity head still yields `"affinity": None`.

        `pocket.LigandDecoder` initialises `affinity_pred = None` and emits the key
        unconditionally, and `fm_pocket._get_predictions` guards on `in`, so `predicted`
        holds the key with a None value. Inpainting used to erase the key; it must now
        carry the None through verbatim, exactly as `inpaint_graph`'s `prediction.update`
        does. The key must be PRESENT and the value must still be None: neither erasing the
        key nor coercing the value is allowed. `flowr.gen.generate` guards the value with
        `if affinity is not None`, so the None is safe downstream.
        """
        prior, prediction = _batch(), _batch()
        prediction["affinity"] = None

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertIn("affinity", out)
        self.assertIsNone(out["affinity"])

    def test_docking_score_survives_inpaint_molecule(self):
        prior, prediction = _batch(), _batch()
        docking_score = _docking_score()
        prediction["docking_score"] = docking_score

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertIn("docking_score", out)
        self.assertIs(out["docking_score"], docking_score)

    def test_no_docking_score_key_is_invented_by_inpaint_molecule(self):
        prior, prediction = _batch(), _batch()
        self.assertNotIn("docking_score", prediction)

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertNotIn("docking_score", out)

    def test_a_present_but_none_docking_score_is_carried_through_unchanged(self):
        """Same contract as the None affinity: `docking_pred` is None without the head."""
        prior, prediction = _batch(), _batch()
        prediction["docking_score"] = None

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        self.assertIn("docking_score", out)
        self.assertIsNone(out["docking_score"])

    def test_inpaint_molecule_returns_a_superset_of_the_scalar_keys_it_was_given(self):
        """Nothing inpainting does not own may be dropped, and the owned keys stay."""
        prior, prediction = _batch(), _batch()
        prediction["affinity"] = _affinity()
        prediction["docking_score"] = _docking_score()

        out = _builder().inpaint_molecule(data=prior, prediction=prediction)

        scalar_keys = {"affinity", "docking_score"}
        self.assertTrue(scalar_keys.issubset(out.keys()))
        self.assertTrue(OWNED_KEYS.issubset(out.keys()))

    def test_interactions_passthrough_is_still_gated_on_the_flag(self):
        """The scalar passthrough must not have loosened the one that was already there."""
        prior, prediction = _batch(), _batch()
        prediction["interactions"] = torch.rand(1, N_ATOMS, N_ATOMS, 4)

        builder = _builder()
        kept = builder.inpaint_molecule(
            data=prior, prediction=dict(prediction), keep_interactions=True
        )
        dropped = builder.inpaint_molecule(
            data=prior, prediction=dict(prediction), keep_interactions=False
        )

        self.assertIn("interactions", kept)
        self.assertNotIn("interactions", dropped)


class InpaintGraphScalarPassthroughTests(unittest.TestCase):
    """`inpaint_graph` updates and returns the caller's dict, so it never had the hole."""

    def test_affinity_survives_inpaint_graph(self):
        prior, prediction = _batch(n_fragment=N_ATOMS), _batch(n_fragment=N_ATOMS)
        affinity = _affinity()
        prediction["affinity"] = affinity

        out = _builder().inpaint_graph(prior, prediction)

        self.assertIn("affinity", out)
        self.assertIs(out["affinity"], affinity)

    def test_no_affinity_key_is_invented_by_inpaint_graph(self):
        prior, prediction = _batch(n_fragment=N_ATOMS), _batch(n_fragment=N_ATOMS)
        self.assertNotIn("affinity", prediction)

        out = _builder().inpaint_graph(prior, prediction)

        self.assertNotIn("affinity", out)

    def test_docking_score_survives_inpaint_graph(self):
        prior, prediction = _batch(n_fragment=N_ATOMS), _batch(n_fragment=N_ATOMS)
        docking_score = _docking_score()
        prediction["docking_score"] = docking_score

        out = _builder().inpaint_graph(prior, prediction)

        self.assertIn("docking_score", out)
        self.assertIs(out["docking_score"], docking_score)

    def test_no_docking_score_key_is_invented_by_inpaint_graph(self):
        prior, prediction = _batch(n_fragment=N_ATOMS), _batch(n_fragment=N_ATOMS)
        self.assertNotIn("docking_score", prediction)

        out = _builder().inpaint_graph(prior, prediction)

        self.assertNotIn("docking_score", out)

    def test_affinity_survives_inpaint_graph_with_a_partial_fragment(self):
        """The `full_fragment_molecules.any()` branch is skipped; the keys still carry."""
        prior, prediction = _batch(n_fragment=2), _batch(n_fragment=2)
        affinity = _affinity()
        prediction["affinity"] = affinity

        out = _builder().inpaint_graph(prior, prediction)

        self.assertIs(out["affinity"], affinity)


if __name__ == "__main__":
    unittest.main()
