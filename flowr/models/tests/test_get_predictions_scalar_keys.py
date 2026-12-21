"""Contract for the per-molecule scalar keys `fm_pocket._get_predictions` forwards.

`LigandPocketCFM._get_predictions` turns one raw decoder output dict into the `predicted`
dict every inference path returns (`_generate`, `_generate_with_guidance`,
`_predict_affinity`, ...). It owns the per-atom fields and rebuilds them as probabilities;
the per-MOLECULE scalar predictions it only forwards.

`pocket.LigandDecoder.forward` emits those scalars under `"affinity"` and
`"docking_score"` (pocket.py, the `out = {...}` at the end of `forward`), both
unconditionally, both None unless the matching head is on. `_get_predictions` used to look
for `"docking"`, a name nothing in the repo produces, so the branch never fired and the
docking head's prediction was dropped on every inference path while affinity survived.
`"docking_score"` is the name used by every other consumer of a prediction dict --
`losses.compute_docking_loss`, `MolBuilder.extract_ligand_from_complex`,
`MolBuilder.inpaint_molecule` -- so the lookup is what was wrong, not the decoder.

Two halves to the contract, mirroring `test_inpaint_scalar_passthrough.py`:

1. present in -> present out under the decoder's own name, the SAME object (downstream
   reads a dict of per-task tensors off it, so identity is what is asserted);
2. ABSENT in -> ABSENT out, and no `"docking"` key is ever invented. Presence, not a
   `.get(..., None)`: `flowr.gen.generate` and `flowr.predict.predict` guard on
   `if "affinity" in output`, and `MolBuilder.inpaint_molecule` guards the same way, so
   inserting a None where there was no key would be worse than the drop.

The method is exercised unbound against a stub `self`. Building a real `LigandPocketCFM`
needs a full architecture plus vocabularies, and `_get_predictions` reads exactly four
attributes off `self`, all of them plain flags.
"""

import types
import unittest

import torch

from flowr.models.fm_pocket import LigandPocketCFM

N_ATOMS = 6
N_TYPES = 5
N_CHARGES = 3
N_BONDS = 5

# The per-atom fields `_get_predictions` always rebuilds and returns.
OWNED_KEYS = {"coords", "atomics", "bonds", "charges", "mask"}


def _self():
    """The only four `self` attributes `_get_predictions` touches, all defaults-off."""
    return types.SimpleNamespace(
        predict_interactions=False,
        flow_interactions=False,
        sc_charges=False,
        self_condition_mode="none",
    )


def _decoder_out():
    """A raw `LigandDecoder.forward` output for a one-molecule batch, scalars omitted.

    Logits, not probabilities: `_get_predictions` is what applies the softmax.
    """
    return {
        "coords": torch.randn(1, N_ATOMS, 3),
        "atomics": torch.randn(1, N_ATOMS, N_TYPES),
        "bonds": torch.randn(1, N_ATOMS, N_ATOMS, N_BONDS),
        "charges": torch.randn(1, N_ATOMS, N_CHARGES),
        "interactions": None,
        "mask": torch.ones(1, N_ATOMS, dtype=torch.bool),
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


class GetPredictionsScalarKeyTests(unittest.TestCase):
    def test_docking_score_survives_get_predictions(self):
        """The whole defect in one assertion: a predicted docking score must come out."""
        out = _decoder_out()
        docking_score = _docking_score()
        out["docking_score"] = docking_score

        predicted, _ = LigandPocketCFM._get_predictions(_self(), out)

        self.assertIn("docking_score", predicted)
        self.assertIs(predicted["docking_score"], docking_score)
        for score, value in _docking_score().items():
            self.assertTrue(torch.equal(predicted["docking_score"][score], value))

    def test_no_docking_key_is_invented_by_get_predictions(self):
        """`"docking"` is not a name anything in the repo produces or reads.

        The only remaining mention is commented-out dead code in
        `fm_pocket._generate_mols`. Forwarding under that name put the value somewhere no
        consumer looks, which is what made the drop silent.
        """
        out = _decoder_out()
        out["docking_score"] = _docking_score()

        predicted, _ = LigandPocketCFM._get_predictions(_self(), out)

        self.assertNotIn("docking", predicted)

    def test_both_scalars_survive_get_predictions_together(self):
        """`LigandDecoder` emits both keys in the same dict; both must be forwarded."""
        out = _decoder_out()
        affinity, docking_score = _affinity(), _docking_score()
        out["affinity"] = affinity
        out["docking_score"] = docking_score

        predicted, _ = LigandPocketCFM._get_predictions(_self(), out)

        self.assertIs(predicted["affinity"], affinity)
        self.assertIs(predicted["docking_score"], docking_score)

    def test_a_present_but_none_docking_score_is_carried_through_unchanged(self):
        """A checkpoint with no docking head still yields `"docking_score": None`.

        `LigandDecoder` initialises `docking_pred = None` and emits the key
        unconditionally, so the None must arrive as a PRESENT key with a None value:
        neither dropping the key nor coercing the value is allowed. This matches how
        `"affinity"` already behaves, and `MolBuilder.inpaint_molecule` then carries the
        None through verbatim.
        """
        out = _decoder_out()
        out["affinity"] = None
        out["docking_score"] = None

        predicted, _ = LigandPocketCFM._get_predictions(_self(), out)

        for key in ("affinity", "docking_score"):
            with self.subTest(key=key):
                self.assertIn(key, predicted)
                self.assertIsNone(predicted[key])

    def test_no_scalar_key_is_invented_when_the_decoder_emits_none(self):
        """`_get_predictions` also runs on outputs that carry no scalar key at all.

        Asserted as absence of the KEY: the consumers guard on `in`, so a None value here
        would propagate an "affinity was predicted" signal that is false.
        """
        out = _decoder_out()
        self.assertNotIn("affinity", out)
        self.assertNotIn("docking_score", out)

        predicted, _ = LigandPocketCFM._get_predictions(_self(), out)

        self.assertNotIn("affinity", predicted)
        self.assertNotIn("docking_score", predicted)
        self.assertEqual(set(predicted), OWNED_KEYS)

    def test_forwarded_scalars_do_not_leak_into_the_self_conditioning_batch(self):
        """`cond_batch` is fed back into the model as per-atom features only.

        A per-molecule scalar there would be a shape error at the next forward pass, so the
        scalars must be forwarded to `predicted` alone.
        """
        out = _decoder_out()
        out["affinity"] = _affinity()
        out["docking_score"] = _docking_score()

        _, cond_batch = LigandPocketCFM._get_predictions(_self(), out)

        self.assertNotIn("affinity", cond_batch)
        self.assertNotIn("docking_score", cond_batch)
        self.assertNotIn("docking", cond_batch)


if __name__ == "__main__":
    unittest.main()
