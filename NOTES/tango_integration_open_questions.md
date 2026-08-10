# TANGO integration — open questions, bugs, and meeting prep (running list)

Collected during Phase 0 investigation (see `MISOB_TANGO_integration_brief.md`).
To be brought to the 12 Aug 2026 meeting with Peter Daish. Update as we go through
Phase 1–3.

## [TB-CONFIRM] Open questions

1. **CLI arg bug — `--sens-attr` / `--hidden-sizes` (`run_misob.py:934`, `:944`)**:
   both use `argparse`'s `nargs='?'` (accepts 0 or 1 token), but the code treats
   `sens_attr` as a list (`train_social_burden`/`test_recourse` iterate over it,
   `run_misob.py:148`) and `hidden_sizes` as a list of layer sizes. Passing
   `--sens-attr race sex` on the CLI raises `unrecognized arguments: sex`; passing
   `--sens-attr race` alone makes `args.sens_attr` the *string* `"race"`, which
   then gets iterated character-by-character downstream (`KeyError: 'r'`
   reproduced locally). The only way to run the script today without hitting this
   is to omit both flags and rely on their hardcoded list defaults
   (`["race","sex"]`, `[128,128]`). Do we (a) document this limitation as-is in
   the README's Quick Start (i.e. "these two flags cannot currently be
   overridden via CLI"), or (b) fix `nargs='?'` → `nargs='+'` first? Ground rule 4
   says don't touch core MISOB logic without asking — this is a one-line
   argparse fix, not the algorithm, but flagging before touching per ground rule
   in "Catatan kecil".

2. **Python version mismatch for Phase 2**: `tango-interfaces` (the actual PyPI
   package backing `TangoModel`, confirmed via
   `pip download tango-interfaces --extra-index-url https://gitlab.com/api/v4/projects/61393873/packages/pypi/simple`)
   requires **Python ≥3.11**. The current MISOB `.venv` is **Python 3.9.6**
   (`.venv/pyvenv.cfg`), and `.readthedocs.yaml` even pins docs builds to Python
   3.7. Phase 2's adaptor will need a separate environment (or an upgraded one)
   from the one used to run `run_misob.py` today. Confirm whether Phase 2 should
   live in a fresh venv, and whether the currently-vendored CARLA fork is known
   to work under 3.11 (untested — CARLA's own `setup.py` still lists Python 3.7
   as its target classifier).

3. **`model-codes/misob` already exists on GitLab**: found during Phase 0 that
   `gitlab.com/tango-ecosystem/tango-library/model-codes/misob` already exists,
   generated from the cookiecutter template (`git log` shows a single "initial
   setup" commit, README still says "TODO add project description", all
   `predict()`/`map_request()`/`map_response()` methods are `pass`/`TODO`). This
   satisfies action item #4's "generate skeleton" step already. Questions: who
   created it (Peter? someone on the TANGO team?), is this the repo we're meant
   to fill in for Phase 2, and do we have push access to it? (We only cloned it
   read-only over HTTPS during Phase 0 — never pushed anything.)

4. **Model-card "skill" (action item #5)**: no automated generator/skill was
   found in the `tango-ecosystem` GitLab group during Phase 0. What *was* found
   is a concrete, filled-in example: `MODEL_CARD.md` in the `performativegym`
   reference repo (11 top-level sections: Overview, Intended Use, Inputs/Outputs,
   Training Data, Training Procedure, Evaluation incl. subgroup/fairness,
   Risks/Limitations, Privacy/Compliance, Deployment, Access, Sign-Off). Is this
   template the "dedicated skill" Peter meant, or is there a separate tool
   (e.g. a Claude/LLM skill, a CLI generator) we haven't found access to yet?

5. **README target and structure for Phase 1**: action item #3 ("Lengkapi
   README... jadi dokumentasi resmi TANGO Library") targets
   `github.com/wearepal/MISOB`'s own README — a research/paper repo. But both
   reference READMEs we were asked to mirror (Sliders, PerformativeGYM) document
   *TANGO-packaged, MLflow-servable projects*, not research repos — see
   `ref/README_structure_notes.md` for the full section-by-section comparison.
   Neither reference has a Citation, Reproducing-experiments, or a fully-fleshed
   Input/Output-spec section of the depth Peter is asking for. Plan is to use
   the brief's own proposed 9-section structure (more complete than either
   reference, per ground rule 2) rather than a literal mirror — flagging this
   choice explicitly rather than silently deciding it matters.

## Bugs / things that look off (per "Catatan kecil" — flagging, not silently fixing)

- See TB-CONFIRM #1 above (`--sens-attr` / `--hidden-sizes` CLI bug).
- `test_recourse`'s `recourse_map` (`run_misob.py:705`) only supports `GS`,
  `CCHVAE`, `WT` — `AR` and `FACE` are supported at training time
  (`train_social_burden`'s `recourse_map`, `run_misob.py:210`) but not at test
  time. Worth confirming whether this is intentional (some methods unsuitable
  for batch test-time evaluation) or an oversight, before documenting which
  methods are usable where in the README.
- **`setup.py`'s `install_requires` is missing `pyyaml`.** `carla/__init__.py`
  does `import yaml` unconditionally, but `yaml` isn't in `setup.py` or
  `requirements-dev.txt`. Verified by installing into a genuinely fresh venv
  (`python -m venv .venv && pip install -e .`) on 2026-08-10: `import carla`
  fails with `ModuleNotFoundError: No module named 'yaml'` until `pyyaml` is
  installed manually. This went unnoticed in the original working copy because
  its `.venv` had accumulated packages from unrelated prior work. Documented as
  a manual extra `pip install pyyaml` step in the README for now (Installation
  section) rather than editing `setup.py`, pending confirmation this should be
  a real packaging fix.
- **`--random-state` doesn't make runs reproducible.** It only seeds the
  `train_test_split` in `__main__` (`run_misob.py:1032`) and the training-metrics
  subsampling (`run_misob.py:406`). It does **not** seed PyTorch's model weight
  initialization or the per-epoch batch permutation
  (`np.random.permutation(dataset_len)`, `run_misob.py:304` — no `np.random.seed`
  or `torch.manual_seed` call exists anywhere in the file). Verified: running
  the identical Quick Start command twice (`--dataset-name adult --pre-epoch 1
  --total-epoch 2 --n-eval-train-metrics 20 --train-recourse-method GS
  --random-state 42`) produced different metric values both times (e.g.
  `group_accuracy/race_White_0.0` = 0.8497 vs 0.8431), same CSV shape/columns
  though. README now documents this caveat instead of implying exact
  reproducibility. `[TB-CONFIRM]` whether full reproducibility (fixing
  torch/numpy global seed) is expected/wanted, since that would be a one-line
  fix but touches training behavior, not just argparse.

## For the 12 Aug meeting (per brief section 7)

- Full TB-CONFIRM list above.
- Repo location decision for Phase 2: fill in the existing
  `model-codes/misob` skeleton vs. starting fresh — need confirmation of
  ownership/access (TB-CONFIRM #3).
- Env mismatch (Python 3.9 vs tango-interfaces' 3.11 requirement) — may need
  guidance from the TANGO team on the expected serving environment.
- Access confirmed working during Phase 0: GitLab clone (HTTPS, read-only) for
  `sliders`, `performativegym`, `model-codes/misob`, `templates/tango-model-template`,
  and `pip download` for `tango-interfaces` — no blockers hit, no permission
  issues to escalate to Peter at this point.
