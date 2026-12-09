"""Ligand-only generation must honour the same mode settings as the pocket path.

`load_util_mol` used to drop `grow_size` and `ring_system_index`. Without a grow size,
fragment growing keeps a random piece of the input instead of growing the whole of it.

The second half of this file pins the *frame* the growing prior is built in. Without a
pocket, `LigandDecoder.forward` re-centres its whole output (`zero_com`) on every forward
pass while the sampling loop pins the kept fragment back to its prior position, so a
prior whose whole-molecule CoM is not zero loses part of the growth distance during
integration. The re-centring is restricted to the whole-ligand growing prior, the one
case whose translation `flowr_vis/worker.py` can undo exactly when it returns the
molecules to the input file's frame.

`PocketGrowingPriorTests` pins the other side of that: with a pocket the same re-centring
would be a silent loss of pocket registration, so it must stay off, and the ligand-only
entry point that turns it on must be unreachable from `ComplexInterpolant`.
"""

import contextlib
import random
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from rdkit import Chem

import flowr.util.functional as smolF
from flowr.data.interpolate import ComplexInterpolant, extract_cores
from flowr.gen.utils import (
    check_substructure_match,
    load_data_from_sdf_mol,
    load_util_mol,
)
from flowr.models.integrator import Integrator
from flowr.scriptutil import _build_vocab, _build_vocab_charges

LIGANDS = Path(__file__).resolve().parents[3] / "examples" / "cdk2_ligands.sdf"
COORD_SCALE = 2.5
HPARAMS = {
    "coord_scale": COORD_SCALE,
    "val-prior-type-noise": "uniform-sample",
    "val-prior-bond-noise": "uniform-sample",
    "val-type-interpolation": "unmask",
}
# A growth centre well away from the ligand, in the input file's coordinates.
GROWTH_OFFSET = torch.tensor([4.0, -3.0, 2.0])


def _carve(mol, keep):
    """The reference molecule reduced to `keep`, the way the substructure filter does."""
    mol = Chem.Mol(mol)
    Chem.SanitizeMol(mol)
    editable = Chem.RWMol(mol)
    for idx in sorted(set(range(mol.GetNumAtoms())) - set(keep), reverse=True):
        editable.RemoveAtom(idx)
    return editable.GetMol()


class _LigandFixture(unittest.TestCase):
    """Shared setup: the example ligand plus a real interpolant for one mode."""

    def setUp(self):
        mol = next(iter(Chem.SDMolSupplier(str(LIGANDS))))
        self.ref_mol = Chem.RemoveHs(mol)
        self.reference = torch.tensor(mol.GetConformer().GetPositions()).float()

    def setup_mode(self, mode, **extra):
        # A new folder every time: the dataset caches next to the file.
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        modes = (
            "scaffold_hopping scaffold_elaboration linker_inpainting core_growing "
            "fragment_inpainting fragment_growing substructure_inpainting"
        ).split()
        # `extra` overrides, so a test can switch on sample_mol_sizes.
        settings = {
            **{m: m == mode for m in modes},
            "categorical_strategy": "uniform-sample",
            "use_cosine_scheduler": False,
            "max_fragment_cuts": 3,
            "substructure": None,
            "graph_inpainting": None,
            "sample_mol_sizes": False,
            "rotation_alignment": False,
            "permutation_alignment": False,
            "sdf_path": shutil.copy(LIGANDS, folder),
            "ligand_idx": 0,
            "gpus": 1,
            "mp_index": 0,
        }
        settings.update(extra)
        args = Namespace(**settings)
        transform, interpolant = load_util_mol(
            args, HPARAMS, _build_vocab(virtual_nodes=False), _build_vocab_charges()
        )
        molecules = load_data_from_sdf_mol(
            args, remove_hs=True, remove_aromaticity=False, transform=transform
        )
        return interpolant, molecules[:1]

    def prior(self, interpolant, molecules):
        return interpolant.interpolate(molecules)[0][0]


class LoadUtilMolTests(_LigandFixture):
    def growing_prior(self, grow_size=5, centre=True):
        """A fragment-growing prior for the whole input ligand, as the UI builds it."""
        interpolant, molecules = self.setup_mode(
            "fragment_growing", grow_size=grow_size
        )
        if centre:
            ref_com = self.reference.mean(0)
            interpolant.set_prior_center(
                (ref_com + GROWTH_OFFSET).numpy(), ref_com.numpy(), COORD_SCALE
            )
        return self.prior(interpolant, molecules)

    def test_fragment_growing_keeps_the_whole_ligand_and_adds_grow_size(self):
        n = len(self.reference)
        prior = self.prior(*self.setup_mode("fragment_growing", grow_size=5))
        self.assertEqual(n + 5, prior.seq_length)
        self.assertEqual([True] * n + [False] * 5, prior.fragment_mask.tolist())
        torch.testing.assert_close(
            prior.coords[:n] * COORD_SCALE + self.reference.mean(0),
            self.reference,
            atol=1e-3,
            rtol=0.0,
        )

    def test_without_a_grow_size_the_old_behaviour_stays(self):
        prior = self.prior(*self.setup_mode("fragment_growing"))
        self.assertEqual(len(self.reference), prior.seq_length)

    def test_the_growth_centre_is_converted_to_the_model_frame(self):
        prior = self.growing_prior()
        kept = prior.fragment_mask.bool()
        # The offset between the kept ligand and the new atoms is what the centre
        # means; the pair is then re-centred as a whole (see the zero-CoM test
        # below), so the absolute position of either half is not pinned here.
        torch.testing.assert_close(
            (prior.coords[~kept].mean(0) - prior.coords[kept].mean(0)) * COORD_SCALE,
            GROWTH_OFFSET,
            atol=1e-3,
            rtol=0.0,
        )

    def test_the_growing_prior_is_centred_for_the_ligand_only_decoder(self):
        # LigandDecoder.forward applies zero_com over all atoms when there is no
        # pocket, so the prior has to arrive in that frame.
        prior = self.growing_prior(grow_size=20)
        torch.testing.assert_close(
            prior.coords.mean(0), torch.zeros(3), atol=1e-5, rtol=0.0
        )

    def test_a_kept_sub_fragment_is_left_in_its_own_frame(self):
        # Without a grow size the kept part is a piece of the input with a CoM of its
        # own, so the re-centring translation is no longer (n_grow / n_total) * centre
        # and nothing downstream could undo it for display (`flowr_vis/worker.py`
        # `_mol_growing_translations`). So the correction is gated on `grow_size` as
        # well as on the mode, and this path keeps the frame it always had.
        random.seed(0)
        torch.manual_seed(0)
        prior = self.growing_prior(grow_size=None)
        kept = int(prior.fragment_mask.bool().sum())
        self.assertTrue(0 < kept < prior.seq_length, f"kept {kept} atoms")
        self.assertGreater(float(prior.coords.mean(0).norm()), 1e-2)

    def integrate(self, prior, steps=100):
        """Run the ligand-only sampling loop with a perfect coordinate predictor.

        Mirrors `fm_mol._generate`: the model's coordinate output is zero-CoM'd over
        every atom (`pocket.py`, no pocket conditioning) and the kept fragment is
        pinned back to its prior position after each integrator step.
        """
        start = prior.coords.unsqueeze(0)
        kept = prior.fragment_mask.bool()
        mask = torch.ones(1, prior.seq_length)
        integrator = Integrator(steps=steps, coord_noise_std=0.0)
        times = torch.linspace(0, 1, steps + 1)
        curr = start.clone()
        for i in range(steps):
            predicted = smolF.zero_com(start, node_mask=mask)
            curr = integrator.coord_step(
                curr,
                predicted,
                mask=mask,
                times=times[i : i + 1],
                step_size=(times[i + 1] - times[i]).item(),
            )
            curr[0][kept] = start[0][kept]
        return curr[0]

    def test_the_growth_offset_survives_the_integration_steps(self):
        # Regression test: with a prior whose whole-molecule CoM was not zero the new
        # atoms were pulled towards the kept fragment by
        # (n_grown / n_total) * |centre - fragment CoM| -- 2.39 A for these 20 atoms.
        prior = self.growing_prior(grow_size=20)
        kept = prior.fragment_mask.bool()
        final = self.integrate(prior)
        torch.testing.assert_close(
            (final[~kept].mean(0) - final[kept].mean(0)) * COORD_SCALE,
            GROWTH_OFFSET,
            atol=1e-2,
            rtol=0.0,
        )

    def test_core_growing_uses_the_chosen_ring_system(self):
        kept = [
            self.prior(*self.setup_mode("core_growing", ring_system_index=i))
            for i in (0, 1)
        ]
        first, second = (p.coords[p.fragment_mask] for p in kept)
        self.assertFalse(first.shape == second.shape and torch.allclose(first, second))

    def test_core_growing_prior_and_filter_agree_on_the_ring_system(self):
        # The prior keeps ring system 1 ...
        prior = self.prior(*self.setup_mode("core_growing", ring_system_index=1))
        core = extract_cores([self.ref_mol], ring_system_index=1)[0]
        core = core.nonzero().flatten().tolist()
        torch.testing.assert_close(
            prior.coords[prior.fragment_mask.bool()] * COORD_SCALE
            + self.reference.mean(0),
            self.reference[core],
            atol=1e-3,
            rtol=0.0,
        )
        # ... so the substructure filter only accepts the result at the same index.
        # Called with the default 0 (what worker.py used to do) it throws the whole
        # batch away: "No valid molecules generated".
        grown = _carve(self.ref_mol, core)
        self.assertTrue(
            check_substructure_match(
                grown, self.ref_mol, "core_growing", ring_system_index=1
            )
        )
        self.assertFalse(
            check_substructure_match(
                grown, self.ref_mol, "core_growing", ring_system_index=0
            )
        )


class PocketGrowingPriorTests(_LigandFixture):
    """The pocket-conditioned growing prior must keep the complex's frame.

    `ComplexInterpolant` inherits `_build_inference_prior`, so the ligand-only zero-CoM
    correction is one attribute away from the pocket path. It would translate the ligand
    off the pocket by `(n_grow / n_total) * |centre - fragment CoM|` with nothing in the
    output to show it. Both the flag and the only method that sets it are pinned here.
    """

    GROW_SIZE = 20

    def setUp(self):
        super().setUp()
        # Borrow the ligand-only setup for a real prior sampler and a real molecule;
        # ComplexInterpolant only differs in how it is driven.
        ligand_interpolant, molecules = self.setup_mode(
            "fragment_growing", grow_size=self.GROW_SIZE
        )
        self.to_mol = molecules[0]
        self.interpolant = ComplexInterpolant(
            ligand_interpolant.prior_sampler,
            fragment_growing=True,
            grow_size=self.GROW_SIZE,
            prior_center=self.reference.mean(0) + GROWTH_OFFSET,
            inference=True,
        )

    def pocket_prior(self):
        """What `interpolate` does for one complex whose CoM is the ligand's."""
        self.interpolant._transformed_prior_center = (
            self.interpolant.prior_center - self.reference.mean(0)
        )
        return self.interpolant._build_inference_prior(
            self.to_mol,
            None,  # unused once the mask is known
            "fragment_growing",
            torch.ones(self.to_mol.seq_length, dtype=torch.bool),
            False,
        )

    def test_the_pocket_path_leaves_the_kept_fragment_where_the_complex_put_it(self):
        prior = self.pocket_prior()
        kept = prior.fragment_mask.bool()
        torch.testing.assert_close(
            prior.coords[kept], self.to_mol.coords, atol=1e-6, rtol=0.0
        )
        # The whole-molecule CoM is deliberately *not* zero here: the new atoms sit out
        # at the growth centre and nothing is allowed to pull the complex after them.
        self.assertGreater(float(prior.coords.mean(0).norm()), 1e-2)

    def offer_the_growth_centre(self):
        """Push the growth centre through the ligand-only entry point, if it takes it."""
        with contextlib.suppress(NotImplementedError):
            self.interpolant.set_prior_center(
                (self.reference.mean(0) + GROWTH_OFFSET).numpy(),
                self.reference.mean(0).numpy(),
                COORD_SCALE,
            )

    def test_no_route_through_set_prior_center_can_move_the_pocket_frame(self):
        # The strong form of the above: whatever a caller does with the ligand-only
        # entry point, the whole-molecule re-centring must not become reachable here.
        self.assertFalse(self.interpolant._zero_com_growing_prior)
        self.offer_the_growth_centre()
        self.assertFalse(self.interpolant._zero_com_growing_prior)
        prior = self.pocket_prior()
        torch.testing.assert_close(
            prior.coords[prior.fragment_mask.bool()],
            self.to_mol.coords,
            atol=1e-6,
            rtol=0.0,
        )

    def test_set_prior_center_is_refused_with_a_pocket(self):
        with self.assertRaises(NotImplementedError) as caught:
            self.interpolant.set_prior_center(
                (self.reference.mean(0) + GROWTH_OFFSET).numpy(),
                self.reference.mean(0).numpy(),
                COORD_SCALE,
            )
        self.assertIn("prior_center", str(caught.exception))
        self.assertIsNone(self.interpolant._transformed_prior_center)


if __name__ == "__main__":
    unittest.main()
