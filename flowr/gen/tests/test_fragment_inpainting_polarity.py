"""The fragment_inpainting filter must require what the generator kept, not what it replaced.

``fragment_inpainting`` is one of the interpolant's LOCAL modes
(``flowr/data/interpolate.py``, ``local_modes``). For those,
``_determine_modes_and_extract_masks`` inverts the extracted mask before it builds the
prior -- "For local modes, INVERT mask (generate selected part, keep rest)" -- so the
generator REPLACES the fragment ``extract_fragments`` selected and holds the rest fixed.

``check_substructure_match`` re-derived that mask from the reference but applied no
inversion for this one mode (its ``substructure_inpainting`` and ``linker_inpainting``
siblings both pass ``invert_mask=True``). The filter therefore required the fragment the
generator was told to replace: with ``--filter_cond_substructure`` it kept exactly the
molecules that ignored the request and discarded the ones that obeyed it.

These tests pin the polarity behaviourally. ``extract_fragments`` picks its fragment with
``random.choice`` from the global ``random`` module, so seeding before the call fixes
which fragment is "the one the generator replaced"; the probe below reads that choice back
rather than hard-coding it, and both candidate fragments of the reference are exercised so
the result cannot be an artefact of one lucky seed.

Right polarity is not the same as a right answer. ``NestedFragmentFalseAcceptanceTests``
pins the hole the fix leaves open: because the filter re-draws from the same NESTED MMPA
set the generator drew from, a large draw requires only a small remainder of the reference
and lets through a molecule that destroyed what was actually held fixed. The match rate is
therefore a bound in neither direction.

Matching is topological (``HasSubstructMatch``), so no conformers are needed.
"""

import random
import unittest

from rdkit import Chem

from flowr.data.interpolate import extract_fragments
from flowr.gen.utils import check_substructure_match, filter_substructure

# 4-phenylpyridine. Its only cuttable bond is the biaryl bond, so MMPA offers exactly two
# fragments: the benzene ring (atoms 0-3, 10, 11) and the pyridine ring (atoms 4-9).
# Both are large enough to tell apart by substructure, which is what makes the two
# polarities distinguishable at all -- with a methyl fragment the "wrong" query is a bare
# carbon and matches everything.
REF_SMILES = "c1ccc(-c2ccncc2)cc1"
BENZENE_ATOMS = (0, 1, 2, 3, 10, 11)
PYRIDINE_ATOMS = (4, 5, 6, 7, 8, 9)

# Keeps the benzene ring, has no pyridine.
KEPT_BENZENE = "CCCc1ccccc1"
# Keeps the pyridine ring, has no benzene.
KEPT_PYRIDINE = "CCCc1ccncc1"
# Keeps neither ring.
KEPT_NEITHER = "CCCCCCO"

MAX_CUTS = 3

# A reference whose MMPA fragments NEST, for the false-acceptance tests below.
#
# 4-phenylpyridine has one cuttable bond, so its two possible draws are complements of
# each other: whichever one the filter draws, the atoms it requires are exactly the atoms
# the other draw would have replaced, and they are disjoint. The re-draw can only ever be
# too STRICT there, which is why the tests above cannot see the other half of the problem.
#
# 4-methoxy-N-phenylbenzamide (17 heavy atoms) has several cuttable bonds, so MMPA offers
# small fragments together with the multi-cut fragments that contain them -- 11 distinct
# draws over seeds 0..199. A large draw leaves a tiny required remainder, which is the
# false-acceptance path.
NESTED_REF_SMILES = "O=C(Nc1ccccc1)c1ccc(OC)cc1"
# Formanilide: one connected, chemically plausible molecule that keeps only the anilide
# end of the reference and none of the methoxyphenyl half.
NESTED_GEN_SMILES = "O=CNc1ccccc1"
# Seeds searched when enumerating the draws this reference admits. 200 is ample (11 draws
# are already found well inside it) and keeps the whole class under a second.
NESTED_SEED_BUDGET = 200


def _ref():
    mol = Chem.MolFromSmiles(REF_SMILES)
    assert mol is not None and mol.GetNumAtoms() == 12
    return mol


def _gen(smiles):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return mol


def _fragment_drawn_at(seed):
    """Which fragment ``extract_fragments`` selects from this seed.

    The same call from the same seed is what ``check_substructure_match`` makes, so this
    is the fragment the generator would have replaced -- read back instead of assumed.
    """
    random.seed(seed)
    mask = extract_fragments([_ref()], maxCuts=MAX_CUTS, fragment_mode="fragment")[0]
    return tuple(mask.nonzero().flatten().tolist())


def _seed_for(fragment):
    """A seed whose draw selects *fragment*, so the generator would keep the complement."""
    for seed in range(64):
        if _fragment_drawn_at(seed) == fragment:
            return seed
    raise AssertionError(f"no seed in 0..63 selects fragment {fragment}")


class FragmentInpaintingPolarityTests(unittest.TestCase):
    """What the generator preserved is what the filter must demand."""

    def _verdict(self, gen_smiles, seed):
        random.seed(seed)
        return check_substructure_match(
            _gen(gen_smiles),
            _ref(),
            "fragment_inpainting",
            max_fragment_cuts=MAX_CUTS,
        )

    def test_the_reference_offers_exactly_the_two_rings(self):
        # Guards the premise of every test below: if MMPA ever stops cutting the biaryl
        # bond, or starts offering a third fragment, these molecules no longer isolate
        # the polarity and the failures would be misleading.
        drawn = {_fragment_drawn_at(seed) for seed in range(64)}
        self.assertEqual(drawn, {BENZENE_ATOMS, PYRIDINE_ATOMS})

    def test_the_molecule_that_kept_what_was_fixed_is_accepted(self):
        # Pyridine drawn => the generator replaces the pyridine and holds the benzene
        # fixed, so a molecule that came back with the benzene did what was asked.
        seed = _seed_for(PYRIDINE_ATOMS)
        self.assertTrue(
            self._verdict(KEPT_BENZENE, seed),
            "the generator was told to keep the benzene ring and this molecule kept it",
        )
        # And the mirror image, so the result is not an artefact of one fragment.
        seed = _seed_for(BENZENE_ATOMS)
        self.assertTrue(
            self._verdict(KEPT_PYRIDINE, seed),
            "the generator was told to keep the pyridine ring and this molecule kept it",
        )

    def test_the_molecule_that_kept_what_was_replaced_is_rejected(self):
        # The converse: keeping the fragment that was selected for replacement, and
        # losing the part that was supposed to stay, is the failure the flag exists to
        # discard. The unfixed filter accepted precisely these.
        seed = _seed_for(PYRIDINE_ATOMS)
        self.assertFalse(
            self._verdict(KEPT_PYRIDINE, seed),
            "this molecule kept the fragment the generator was told to replace",
        )
        seed = _seed_for(BENZENE_ATOMS)
        self.assertFalse(
            self._verdict(KEPT_BENZENE, seed),
            "this molecule kept the fragment the generator was told to replace",
        )

    def test_a_molecule_that_kept_nothing_is_rejected_either_way(self):
        for fragment in (BENZENE_ATOMS, PYRIDINE_ATOMS):
            with self.subTest(replaced=fragment):
                self.assertFalse(self._verdict(KEPT_NEITHER, _seed_for(fragment)))

    def test_the_whole_reference_is_always_accepted(self):
        # Trivially contains both rings, so it survives whichever fragment was drawn.
        for fragment in (BENZENE_ATOMS, PYRIDINE_ATOMS):
            with self.subTest(replaced=fragment):
                self.assertTrue(self._verdict(REF_SMILES, _seed_for(fragment)))


class FilterSubstructureFragmentInpaintingTests(unittest.TestCase):
    """The batch entrypoint keeps the same molecules the per-molecule check accepts.

    ``filter_substructure`` re-draws the fragment once per row and never re-seeds, so a
    multi-row batch consumes one global RNG stream and each row's draw depends on its
    POSITION in the batch. A test that seeds once and then asserts on a mixed batch is
    really asserting the stream order (``random.seed(0)`` happens to give pyridine,
    pyridine, benzene here) -- it would start failing on an RDKit or CPython change that
    shifted the draw order, without anything being wrong. Neither test below depends on
    that order: the first sends one molecule per call so exactly one draw happens and
    ``_seed_for`` pins it, the second uses only molecules whose verdict is the same for
    every possible draw.
    """

    def _filter_one(self, gen_smiles, seed):
        """Run the batch entrypoint on a single row, with that row's draw pinned."""
        random.seed(seed)
        return filter_substructure(
            [_gen(gen_smiles)],
            [_ref()],
            inpainting_mode="fragment_inpainting",
            max_fragment_cuts=MAX_CUTS,
        )

    def test_each_molecule_is_kept_exactly_when_its_own_draw_demands_it(self):
        # Replaced fragment -> the molecule that kept the complement (compliant, must
        # survive) and the one that kept the replaced fragment instead (must not).
        for replaced, compliant, non_compliant in (
            (PYRIDINE_ATOMS, KEPT_BENZENE, KEPT_PYRIDINE),
            (BENZENE_ATOMS, KEPT_PYRIDINE, KEPT_BENZENE),
        ):
            seed = _seed_for(replaced)
            with self.subTest(replaced=replaced, gen=compliant):
                self.assertEqual(
                    [Chem.MolToSmiles(m) for m in self._filter_one(compliant, seed)],
                    [Chem.MolToSmiles(_gen(compliant))],
                )
            with self.subTest(replaced=replaced, gen=non_compliant):
                self.assertEqual(self._filter_one(non_compliant, seed), [])
            with self.subTest(replaced=replaced, gen=KEPT_NEITHER):
                self.assertEqual(self._filter_one(KEPT_NEITHER, seed), [])

    def test_the_batch_loop_keeps_the_survivors_in_input_order(self):
        # Order preservation and filtering in one multi-row call, with no dependence on
        # which fragment each row drew: the whole reference contains both rings and so is
        # accepted under either draw, and KEPT_NEITHER contains neither and is rejected
        # under either. Any seed, and any draw order within the batch, gives this answer.
        gens = [_gen(REF_SMILES), _gen(KEPT_NEITHER), _gen(REF_SMILES)]
        random.seed(0)
        kept = filter_substructure(
            gens,
            [_ref()] * 3,
            inpainting_mode="fragment_inpainting",
            max_fragment_cuts=MAX_CUTS,
        )
        self.assertEqual([id(m) for m in kept], [id(gens[0]), id(gens[2])])


class NestedFragmentFalseAcceptanceTests(unittest.TestCase):
    """The re-drawn mask is unsound in BOTH directions, not merely over-strict.

    ``check_substructure_match`` and the generator each draw a fragment independently from
    the same MMPA set, and that set is NESTED. When the filter's draw is LARGE, the
    complement it requires is a small remainder of the reference; a molecule that destroyed
    almost everything the generator actually held fixed still contains that remainder and
    is ACCEPTED. So the match rate is neither a lower nor an upper bound on compliance.

    These tests pin that hole deliberately: they assert the CURRENT, known-unsound
    behaviour so it is on the record. They are expected to FAIL if someone closes the hole
    (good -- delete them and say so) and they stop anyone from re-asserting one-sidedness
    in the comments without noticing. The draws are discovered by reading back what
    ``extract_fragments`` selected at each seed rather than hard-coded, so a change in
    RDKit's MMPA enumeration order cannot turn them into false failures; if no accepting
    draw turns up inside the budget they skip instead.
    """

    def _draws(self):
        """Every distinct fragment this reference admits -> one seed that selects it."""
        seen = {}
        for seed in range(NESTED_SEED_BUDGET):
            random.seed(seed)
            mask = extract_fragments(
                [Chem.MolFromSmiles(NESTED_REF_SMILES)],
                maxCuts=MAX_CUTS,
                fragment_mode="fragment",
            )[0]
            seen.setdefault(tuple(mask.nonzero().flatten().tolist()), seed)
        # An all-False mask is the "nothing extractable" branch, which returns True without
        # ever building a query. Counting it as an acceptance would prove nothing.
        seen.pop((), None)
        return seen

    def _verdict(self, seed):
        random.seed(seed)
        return check_substructure_match(
            Chem.MolFromSmiles(NESTED_GEN_SMILES),
            Chem.MolFromSmiles(NESTED_REF_SMILES),
            "fragment_inpainting",
            max_fragment_cuts=MAX_CUTS,
        )

    def test_the_fragments_of_this_reference_nest(self):
        # The premise of the whole class: without a strict containment among the draws
        # there is no large draw to leave a small remainder, and nothing below means
        # anything.
        draws = set(self._draws())
        self.assertGreater(len(draws), 2, "premise: this reference admits many draws")
        nested = [
            (small, large)
            for small in draws
            for large in draws
            if set(small) < set(large)
        ]
        self.assertTrue(nested, f"premise: no draw strictly contains another in {draws}")

    def test_a_large_draw_accepts_a_molecule_that_destroyed_the_fixed_atoms(self):
        draws = self._draws()
        accepting = {frag: seed for frag, seed in draws.items() if self._verdict(seed)}
        rejecting = {frag: seed for frag, seed in draws.items() if frag not in accepting}

        if not accepting:
            self.skipTest(
                "no accepting draw found for "
                f"{NESTED_GEN_SMILES} against {NESTED_REF_SMILES} within "
                f"{NESTED_SEED_BUDGET} seeds; MMPA enumeration may have changed"
            )
        self.assertTrue(
            rejecting,
            "every draw accepted, so this molecule is compliant with all of them and "
            "proves nothing about false acceptance",
        )

        # Non-compliance, established without trusting the filter's own verdict: there is
        # a draw the GENERATOR could just as well have made under which this molecule is
        # rejected. Pick the largest accepting draw -- the clearest instance of the
        # mechanism -- and show the required remainder is a small rump of the reference.
        # The size relation only illustrates the mechanism, so it skips rather than fails
        # if MMPA stops offering a fragment larger than its own complement.
        n_atoms = Chem.MolFromSmiles(NESTED_REF_SMILES).GetNumAtoms()
        replaced = max(accepting, key=len)
        required = [i for i in range(n_atoms) if i not in replaced]
        if len(required) >= len(replaced):
            self.skipTest(
                f"the largest accepting draw {replaced} does not leave a small remainder "
                f"(requires {tuple(required)}); MMPA enumeration may have changed"
            )
        self.assertTrue(
            self._verdict(accepting[replaced]),
            f"{NESTED_GEN_SMILES} is accepted when the filter draws {replaced} and so "
            f"requires only {tuple(required)}",
        )
        other = min(rejecting, key=len)
        self.assertFalse(
            self._verdict(rejecting[other]),
            f"...yet the same molecule is rejected when the draw is {other}, i.e. the "
            "generator could have held atoms fixed that this molecule does not have",
        )

    def test_the_verdict_depends_only_on_which_draw_the_filter_made(self):
        # One molecule, one reference, two verdicts: nothing about the molecule decides
        # the outcome, only the independent draw. That is the whole defect in one
        # assertion, and it is what makes the match rate uninterpretable as a bound.
        draws = self._draws()
        verdicts = {frag: self._verdict(seed) for frag, seed in draws.items()}
        if len(set(verdicts.values())) < 2:
            self.skipTest(
                "all draws agree on this molecule within "
                f"{NESTED_SEED_BUDGET} seeds; MMPA enumeration may have changed"
            )
        self.assertTrue([f for f, v in verdicts.items() if v])
        self.assertTrue([f for f, v in verdicts.items() if not v])
        # And the draw alone decides it, reproducibly: replaying a seed gives the same
        # answer, so the split above is the check's own behaviour and not leftover RNG
        # state carried in from whatever ran before.
        for frag, verdict in verdicts.items():
            with self.subTest(replaced=frag):
                self.assertEqual(self._verdict(draws[frag]), verdict)


class NoFragmentExtractableTests(unittest.TestCase):
    """A reference MMPA cannot cut is a de novo run, not a demand for the whole molecule.

    With no fragment found the interpolant's mask is all-False; inverted for the local
    mode it becomes "every atom fixed", which drives ``_build_inference_prior`` into its
    ``N_variable == 0`` branch -- it prints "All atoms are marked as fixed, nothing to
    generate. Falling back to de novo." and returns an empty ``fragment_mask``. Nothing
    was conditioned on, so nothing may be required of the result.

    Before the inversion this case produced an empty ``expected_mask`` and fell into the
    "No substructure found" raise, aborting the whole run.
    """

    def test_an_uncuttable_reference_requires_nothing(self):
        benzene = Chem.MolFromSmiles("c1ccccc1")
        self.assertFalse(
            extract_fragments([benzene], maxCuts=MAX_CUTS, fragment_mode="fragment")[
                0
            ].any(),
            "premise: MMPA finds no fragment in benzene",
        )
        for smiles in (KEPT_BENZENE, KEPT_PYRIDINE, KEPT_NEITHER):
            with self.subTest(smiles=smiles):
                self.assertTrue(
                    check_substructure_match(
                        _gen(smiles),
                        benzene,
                        "fragment_inpainting",
                        max_fragment_cuts=MAX_CUTS,
                    )
                )


if __name__ == "__main__":
    unittest.main()
