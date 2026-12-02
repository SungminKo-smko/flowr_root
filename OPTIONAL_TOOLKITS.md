# Optional toolkits

`pyproject.toml` deliberately leaves a handful of toolkits undeclared, because they are not
installable from PyPI (see the "NOT PACKAGED HERE" block there for the reason behind each).
This file records how they were actually installed and verified on macOS (Apple Silicon,
macOS 15, Python 3.12), and what each one unlocks.

Everything below is additive: the plain `uv sync` environment keeps working without it.

## Summary

| Toolkit | Enables | Installed into | Verified |
| --- | --- | --- | --- |
| **xTB 6.7.1** | `--optimize_gen_mols_xtb`, `flowr/eval/evaluate_xtb.py` | conda env `xtb671`, wrapper on `PATH` | yes |
| **PyMOL** | the PyMOL branch of `PocketComplex.write_complex_pdb()` and `write_ligand_pocket_complex_pdb()` | `.venv` (PyPI wheel) | yes |
| **PoseCheck** | `evaluate_posecheck` (clashes, strain energy), `PoseCheckStrainEnergy` | `.venv` (`--no-deps`) | yes |
| **openff-toolkit + ambertools + openmmforcefields** | `flowr/util/minimize_energy.py` (in-pocket energy minimisation) | conda env `flowr-tools` | yes |
| **OpenEye** | `flowr/util/sampling/openeye.py`, `flowr_vis/oe_conformer.py` | not installed (commercial licence) | — |

Two environments, on purpose:

- **`.venv`** (uv, the one the README describes) stays the primary environment. CLI tools it
  shells out to only need to be on `PATH`, so xTB works here; PyMOL and PoseCheck install
  into it from PyPI.
- **`~/mamba/envs/flowr-tools`** (conda-forge) exists only because `openff-toolkit`,
  `ambertools` and `openmmforcefields` are not on PyPI in a usable state and are *imported*
  rather than shelled out to, so they must live in the same interpreter as `flowr`. `flowr`
  is installed there with `pip install -e . --no-deps`.

## xTB

Installed from conda-forge into its own env, with a wrapper at `~/.local/bin/xtb`:

```bash
micromamba create -y -n xtb671 -c conda-forge xtb=6.7.1
```

Two things the wrapper handles, both found the hard way:

- **Version 6.7.1, not 6.8.0.** The conda-forge 6.8.0 osx-arm64 build aborts in geometry
  optimisation on every drug-sized ligand with
  `mctc_lapack_potrf: Factorisation of matrix failed`, while 6.7.1 converges on the same
  input. Water optimises fine on 6.8.0, so a smoke test does not catch this.
- **`OMP_STACKSIZE`.** Without a large OpenMP stack the SCF itself fails to converge on a
  ~45-atom ligand. The wrapper sets `OMP_STACKSIZE=4G`, `OMP_NUM_THREADS=1` and
  `ulimit -s unlimited`, and points `XTBPATH` at the env's parameter files.

Verified: `flowr.gen.utils.optimize_molecule_xtb` on a generated CDK2 ligand returned an
energy gain of −14.89 kcal/mol at RMSD 1.25 Å.

## PyMOL

```bash
uv pip install --prerelease=allow pymol-open-source
```

The README warns that this wheel's macOS-arm64 build is mis-linked and dies on
`libpng16.16.dylib`. That is no longer true of the current build
(`3.2.0a0.post5859`): it imports and runs as-is, no `install_name_tool` repair needed.
Homebrew's `pymol` is *not* usable here — it is built against `python@3.15`, so `.venv`
(3.12) cannot import it.

Verified: `write_ligand_pocket_complex_pdb` wrote protein+ligand complex PDBs.

## PoseCheck

```bash
uv pip install --no-deps posecheck
```

`--no-deps` is what makes this work: posecheck pins `pandas==2.0.0`, which has no cp312
wheel and fails to build, and every other dependency it needs is already present.

Note that posecheck 1.3.1 protonates the protein with **`hydride`**, not with `reduce` —
its `reduce_path` argument is vestigial, so the `reduce` binary the README asks for is not
actually needed by this code path. (`reduce` 4.17 was built from
[rlabduke/reduce](https://github.com/rlabduke/reduce) into `~/.local/bin` anyway, for the
other tools that do want it.)

This is also why `biotite` is now pinned `<1.7`; see below.

Verified: `evaluate_posecheck` on three generated ligands gave mean clashes 3.67 and mean
strain 10.6 kcal/mol.

## Energy minimisation (openff / ambertools / openmmforcefields)

```bash
micromamba create -y -n flowr-tools -c conda-forge python=3.12 \
    openff-toolkit ambertools openmmforcefields openmm pdbfixer \
    rdkit openbabel pymol-open-source xtb biopython scipy
~/mamba/envs/flowr-tools/bin/pip install -e . --no-deps
```

**Always run this env through `micromamba run`**, never by calling its `bin/python`
directly:

```bash
micromamba run -n flowr-tools python -c "from flowr.util.minimize_energy import minimize_energy"
```

`ambertools` sets `AMBERHOME` from a conda activation script. Skip activation and
`antechamber` silently fails to produce its mol2 file, which surfaces only as
`Complex relaxation was not fully successful due to: antechamber failed to produce output
mol2 file`.

Verified on a generated CDK2 ligand against `cdk2_protein_with_hs.pdb`:

- default path (`relax_protein=False`, SMIRNOFF): 933032.98 → 932961.79 kJ/mol
- `relax_protein=True` (GAFF 2.11 via `SystemGenerator`): wrote the relaxed protein and the
  complex PDB, `e_final` −337.33

Both paths needed source fixes to run at all against a current openff stack; see
`flowr/util/minimize_energy.py` for the comments.

## OpenEye

Not installed: it needs a commercial licence and OpenEye's own package index. Install the
`OpenEye-toolkits` wheel from that index and point `OE_LICENSE` at the licence file if you
get one.

What that costs you here:

- **`/interaction-diagram/{job_id}`** (FLOWR.ui's 2D interaction diagram, `server.py`) is the
  only *feature* that needs OpenEye. It answers 501 and the UI shows "OpenEye not available
  for interaction diagrams." The ProLIF-based `/compute-interactions` endpoint is
  unaffected.
- **Conformer generation** (`server.py`) tries Omega first but falls back to RDKit ETKDG, so
  it works as-is.
- `flowr/util/sampling/openeye.py`, `flowr_vis/oe_conformer.py` and
  `flowr_vis/tools/interact_openeye.py` are un-importable without a licence, and nothing in
  the repo imports them: `server.py` re-implements the Omega and oedepict logic it needs
  inline, and the ROCS helpers have no caller at all.

`flowr/util/sampling/shape_align.py` reimplements the two ROCS overlay entry points
(`ROCS_shape_overlap`, `ROCS_color_overlap`) on RDKit's Gaussian shape alignment
(`rdkit.Chem.rdShapeAlign`), with the same arguments and the same dict keys, so the overlay
is usable without a licence. The scores are RDKit's, not ROCS's — see that module's
docstring for what is and is not comparable, and `flowr/util/tests/test_shape_align.py` for
the pinned contract.

## Gotchas that bite later

- **`uv sync` removes PoseCheck and PyMOL.** They are installed with `uv pip install`, not
  declared in `pyproject.toml`, so a sync prunes them. Re-run the two `uv pip install` lines
  above afterwards.
- **`biotite` is pinned `<1.7`** because biotite 1.7 breaks `hydride`, which *is* a declared
  dependency: it hands hydride's Cython `int32` buffers `int64` arrays, so
  `hydride.relax_hydrogen` and the `hydride` CLI die with
  `Buffer dtype mismatch, expected 'int32' but got 'long'`. That is the protein-protonation
  path in `flowr/util/functional.py`, `flowr/util/loading.py` and
  `flowr/data/preprocess_pdbs.py` — i.e. dataset preprocessing, not just PoseCheck. There is
  no newer hydride; 1.2.3 is the latest release.
- **`obabel` and `vina` CLIs are not installed.** `openbabel-wheel` ships Python bindings
  only, so the `obabel=True` branch of `write_complex_pdb()` and the Vina docking helpers
  still shell out to binaries that are absent. `brew install open-babel` and a Vina install
  would cover them.
