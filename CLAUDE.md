# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

FLOWR.root is a research codebase: a flow-matching model that jointly generates 3D ligands in a protein pocket and predicts binding affinity (pIC50/pKi/pKd/pEC50). `flowr_vis/` is FLOWR.ui, a browser app on top of it (separate source-available license, see `flowr_vis/LICENSE`).

## Environment and commands

Dependencies are managed with **uv** (Python 3.12, exact versions in the committed `uv.lock`). There is no conda and no `PYTHONPATH`: the package is installed into `.venv`, so run modules as `python -m flowr.<module>`.

```bash
uv sync --extra cpu --extra dev          # macOS / CPU-only (cpu and gpu extras are mutually exclusive)
uv sync --extra gpu --extra dev          # Linux + CUDA 13
# other extras: vis (FLOWR.ui), notebooks, eval, plinder

uv run --no-sync pytest                                   # all tests
uv run --no-sync pytest flowr/util/tests/test_valence_repair.py           # one file
uv run --no-sync pytest flowr/models/tests/test_integrator_noise_guard.py -k <name>  # one test
uv run --no-sync python -m flowr.gen.generate_from_pdb --help
```

- Always use `uv run --no-sync`. Without `--no-sync`, uv re-resolves to the no-extra dependency set and replaces the CUDA torch build. After changing extras, re-run `uv sync`.
- On macOS, any run with `--num_workers > 0` fails (`cannot pickle '_thread.lock'`: spawn multiprocessing can't pickle the open LMDB handle). Use `--num_workers 0` locally.
- Device: CUDA if present, else CPU. `--gpus` is a device *count* (`--gpus 0` forces CPU). MPS is opt-in only via `FLOWR_DEVICE=mps` (see `flowr/util/device.py`).
- No linter/formatter is configured in `pyproject.toml`.
- Several optional dependencies (OpenEye, PyMOL, openff/openmmforcefields, posecheck, oddt, xtb/vina CLIs) are deliberately not declared; the reasons are documented in comments in `pyproject.toml`. Code that uses them must import them lazily inside the function, so every entrypoint still imports without them. `OPTIONAL_TOOLKITS.md` records how they were installed and verified on this machine, including the two-environment split (uv `.venv` plus a conda env for the openff stack) and why `uv sync` prunes PoseCheck and PyMOL.
- `biotite` is pinned `<1.7`: 1.7 breaks `hydride`, a declared dependency, on the protein-protonation path used by dataset preprocessing. Don't relax that bound without re-checking `hydride.relax_hydrogen`.
- `posebusters/` is a vendored, locally modified fork. It is excluded from dependency resolution (`exclude-dependencies`) so the upstream PyPI version can never shadow it; don't add it as a dependency.

`scripts/*.sl` / `scripts/train.sh` are SLURM/bash templates with `YOUR_*` placeholders that show the canonical flag sets for training, finetuning (full and LoRA), generation and affinity prediction. Don't put comments inside a `\`-continued command in these scripts: a comment line ends the command, and the next flag then runs as a separate shell command.

## Architecture

**Entry points** (all argparse CLIs, run with `python -m`):
- Training: `flowr/train.py` (pocket-conditioned, `--arch pocket`), `flowr/train_mol.py` (ligand-only), `flowr/finetune.py` (full or LoRA, `flowr/models/lora.py`).
- Generation: `flowr/gen/generate_from_pdb.py` (main SBDD path: protein PDB/CIF + reference ligand → pocket cut → sample), plus `generate_from_lmdb*.py`, `generate_from_sdf_mol.py`, `generate_from_smol.py`, `generate_from_pdb_selective.py`. The shared sampling loop is `flowr/gen/generate.py` (`generate_ligands_per_target`); post-hoc filters are in `flowr/gen/mol_filter.py` and `flowr/gen/utils.py`.
- Affinity prediction: `flowr/predict/predict_from_pdb.py`, `predict_from_lmdb.py`.
- Data preprocessing to LMDB: `flowr/data/preprocess_data/` (chunk → merge → statistics; SLURM templates in `custom_data/`).

**`flowr/scriptutil.py` is the hub.** Every entrypoint goes through it: `build_model`/`build_mol_model` (from CLI args, for training), `load_model`/`load_mol_model` (from checkpoint, for inference), `build_dm`/`load_dm` (datamodules + interpolants), `build_trainer` (Lightning trainer, EMA, MLflow, checkpoint callbacks), vocabularies, and LoRA injection.
- When loading, architecture comes from the checkpoint's `hyper_parameters`, but sampling/inpainting/decode settings are **overwritten from CLI args** (`hparams[...] = args...`). New inference-time options must be added there, and in `load_mol_model` too.
- When warm-starting training from a checkpoint (`--load_pretrained_ckpt`), it's the reverse: the model is built from CLI architecture flags, and nothing is read back from the checkpoint. The README has a table of which flags (`--d_model`, `--use_crossproducts`, `--predict_affinity`) each released checkpoint needs.
- `flowr_vis/worker.py` builds a partial `Namespace` instead of going through argparse, which is why `scriptutil` reads newer options with `getattr(args, name, default)`. Keep that pattern for new options.

**Model stack (`flowr/models/`)**:
- `fm_pocket.py` `LigandPocketCFM` (LightningModule): training step, losses (`losses.py`), sampling, SMC guidance, affinity head. `fm_mol.py` is the ligand-only counterpart.
- `pocket.py`: `PocketEncoder`, `LigandDecoder`, `LigandGenerator`, confidence head. The equivariant backbone is `semla.py` (default); `sph.py` is the alternative e3nn backbone, which needs float64.
- `integrator.py` `Integrator`: ODE/SDE Euler steps for coordinates and categorical (`uniform-sample`) steps for atom types, charges and bonds.
- `mol_builder.py` `MolBuilder`: turns head outputs into RDKit mols. Atom type, charge and bond are argmaxed independently. If the build fails, `flowr/util/valence_repair.py` re-decodes to the most probable valence-valid assignment.

**Data (`flowr/data/`)**: `dataset.py` (LMDB/SDF/npz datasets; `PocketComplexLMDBDataset` is the main training set), `datamodules.py` (`GeometricInterpolantDM`), and `interpolate.py`. `interpolate.py` holds the priors (isotropic / anisotropic / ref-ligand-COM), noise schedules, `ComplexInterpolant`, and every inpainting mask mode (scaffold hopping/elaboration, core/fragment growing, linker, interaction-conditional, substructure). These inpainting modes are both training flags and generation flags. Molecule and complex representations are in `flowr/util/molrepr.py` and `flowr/util/pocket.py`.

**Inference-default invariants guarded by tests**: `--ligand_valence_repair` and `--cat_noise_euler_guard` default ON, and `--ligand_valence_repair_allow_bond_deletion` defaults OFF. They must be declared identically in all eight generation/prediction entrypoints and in `scriptutil` (both `build_*` and `load_*`). `flowr/gen/tests/test_flag_defaults.py` checks this by parsing the entrypoints' AST. When you add a new entrypoint or change a default, update every layer and that test's `ENTRYPOINTS` list.

## FLOWR.ui (`flowr_vis/`)

Two tiers: `server.py` (FastAPI, CPU: UI, parsing, properties, SLURM lifecycle) proxies to `worker.py` (GPU: model load and generation); on HPC the server auto-submits the worker as a SLURM job. Run both locally with `flowr_vis/run_local.sh` (needs `--extra vis`; serves on port 8787). The worker picks its device via `flowr.util.device.get_device`, so on a Mac it runs on CPU unless launched as `FLOWR_DEVICE=mps ./flowr_vis/run_local.sh` (despite the script's comment saying it uses MPS). The 3D viewer is Mol* 5.7.0 (vendored in `flowr_vis/frontend/lib/molstar/`); `app.js` only talks to it through `flowr_vis/frontend/viewer-adapter.js`, so new viewer behaviour goes there. The landing page only scans `ckpts/sbdd/` and `ckpts/lbdd/` at the repo root for checkpoints. See `flowr_vis/README.md`.
