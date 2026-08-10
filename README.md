# MISOB — MInimax SOcial Burden

**MISOB** is a lightweight training method for **algorithmic recourse** — the practice of telling a
person who received a negative model decision *what to change* to get a positive one. Instead of only
minimizing the average cost of recourse, MISOB minimizes the **worst-case social burden across
groups**, so that fixing an unfair outcome for one group doesn't come at the expense of another.

This repository is the reference implementation used in the paper accepted as an **oral presentation**
at the **40th AAAI Conference on Artificial Intelligence (AAAI-26)**:

> **Revisiting (Un)Fairness in Recourse by Minimizing Worst-Case Social Burden**
> Ainhize Barrainkua, Giovanni De Toni, Jose A. Lozano, Novi Quadrianto — AAAI-26 (oral)
> Extended version: *"Who Pays for Fairness? Rethinking Recourse under Social Burden"*

The core entry point is [`run_misob.py`](run_misob.py). MISOB is **built on top of** the
[CARLA (Counterfactual And Recourse Library)](https://github.com/carla-recourse/CARLA), vendored under
[`carla/`](carla/) and modified/updated to run on current versions of PyTorch, pandas, and scikit-learn.
We acknowledge the original CARLA authors and their foundational work in the field of recourse.

---

## 1. Overview

Given a classifier that denies someone a favorable outcome (a loan, a job callback, etc.), a *recourse
method* searches for the nearest **counterfactual** — a version of that person's features that would
flip the decision — and reports the **cost** of getting there (how far they'd have to move). Standard
recourse-fairness metrics compare the *average* cost per group, which can look balanced while hiding
that very different *fractions* of each group are burdened in the first place (e.g. 10/100 people ≈
100/1000 people, same average cost, wildly different scale of harm).

MISOB instead tracks each group's **social burden**: `P(negative decision | group) × cost of recourse`,
aggregated per group. During training, MISOB periodically computes recourse for currently-rejected
individuals in a batch, turns their (empirically estimated) social burden into a **per-instance loss
weight**, and re-weights the classifier's training loss accordingly — so the model is nudged to reduce
the *worst-case* group burden rather than the population average. Sensitive-attribute labels are **not**
required to make predictions or recourse suggestions at inference time; they are only used to compute
the fairness metrics and re-weighting during training/evaluation.

```
input (tabular data + sensitive attribute) ──▶ MISOB training loop (base classifier + recourse method)
                                                         │
                                                         ├─▶ trained classifier (PyTorch)
                                                         └─▶ per-group fairness/burden metrics (CSV)
```

## 2. Installation / Environment

The repository was developed and is validated in this documentation against **Python 3.9**, with
`torch==2.8.0`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `numpy==2.0.2` (the exact combination the Quick
Start below was run against). `setup.py` does not pin these versions itself — if you hit incompatibilities
on a different combination, pin to the versions above. `[TB-CONFIRM]`: the project has not been validated
on Python ≥3.10.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .                    # installs carla-recourse + MISOB's runtime deps (see setup.py)
pip install pyyaml                  # required by carla/__init__.py but missing from setup.py's
                                     # install_requires — verified: `pip install -e .` alone raises
                                     # `ModuleNotFoundError: No module named 'yaml'` on import. [TB-CONFIRM]
pip install -r requirements-dev.txt # optional: dev/test/docs tooling
```

## 3. Quick start / Usage

`run_misob.py` is a CLI script, not a library API — there is no `pip`-installable `misob` package to
`import`. It expects the raw dataset CSV to be present in the working directory, and it writes its
metrics logs under `results_num/`, **which is not tracked in git and must be created first**:

```bash
mkdir -p results_num

python run_misob.py \
  --dataset-name adult \
  --pre-epoch 1 \
  --total-epoch 2 \
  --n-eval-train-metrics 20 \
  --train-recourse-method GS \
  --random-state 42
```

This is the exact command used to produce the example input/output shown below, and it has been
verified to run end-to-end in a clean environment (fresh venv, `pip install -e .`) — see §4.2 for a
caveat on exact numeric reproducibility. It will:
1. split `adult.csv` into `adult_train.csv` / `adult_test.csv` (`--test-size`, default 0.3),
2. train the base classifier with MISOB's social-burden re-weighting, logging per-epoch metrics to
   `results_num/adult_GS_burden_pretrain1_total2_sensrace_sex_rs42_training_metrics_log.csv`,
3. evaluate the trained classifier's recourse fairness on the held-out test split, logging to
   `results_num/adult_trainGS_testGS_burden_pretrain1_total2_sensrace_sex_rs42_test_metrics_log.csv`.

**⚠️ `--sens-attr` and `--hidden-sizes` currently cannot be overridden from the CLI** — they are declared
with `argparse`'s `nargs='?'` (accepts at most one token), while the code expects a *list* (multiple
sensitive attributes, multiple hidden-layer sizes). Passing `--sens-attr race sex` raises `unrecognized
arguments: sex`; passing `--sens-attr race` alone silently iterates the string character-by-character
downstream and crashes. Until this is fixed, omit both flags and rely on their defaults
(`sens_attr=["race", "sex"]`, `hidden_sizes=[128, 128]`). `[TB-CONFIRM]`.

## 4. Input specification

### 4.1 Data format

`run_misob.py` reads a **raw, un-preprocessed CSV** (one row per individual) from the working directory.
Three datasets are hardcoded (selected via `--dataset-name`); their column roles are defined directly
in [`run_misob.py`](run_misob.py) (`train_social_burden`/`test_recourse`, both datasets blocks):

| `--dataset-name` | Expected file | Target column | Continuous features | Categorical features | Immutable features (excluded from recourse search) |
|---|---|---|---|---|---|
| `adult` | `adult.csv` | `income` (0/1) | `age, fnlwgt, education-num, capital-gain, hours-per-week, capital-loss` | `marital-status, native-country, occupation, race, relationship, sex, workclass` | `age, sex, race` |
| `givemesomecredit` | `givemesomecredit.csv` | `no_dlq` (derived from `SeriousDlqin2yrs`, see below) | `RevolvingUtilizationOfUnsecuredLines, age, NumberOfTime30-59DaysPastDueNotWorse, DebtRatio, MonthlyIncome, NumberOfOpenCreditLinesAndLoans, NumberOfTimes90DaysLate, NumberRealEstateLoansOrLines, NumberOfTime60-89DaysPastDueNotWorse, NumberOfDependents` | *(none)* | `age` |
| `credit` | `german_categorical-binsensitive.csv` (note: **not** `credit.csv`) | `credit` (recoded to 0/1) | `month, credit_amount, investment_as_income_percentage, residence_since, number_of_credits, people_liable_for` | `status, credit_history, purpose, savings, employment, sex, other_debtors, property, age_bin, installment_plans, housing, skill_level, telephone, foreign_worker` | `age_bin, sex` |

**The CSV files themselves are not shipped in the repository** (`*.csv` is git-ignored) — you must
supply your own copy of the UCI Adult / Census Income data, the Kaggle "Give Me Some Credit" data, and
the German Credit ("Statlog") data respectively, under exactly the filenames above, in the directory you
run `run_misob.py` from. `givemesomecredit` additionally goes through an in-script cleaning step
(`fix_give_me_credit`: clips outliers in `DebtRatio`/`MonthlyIncome`/`RevolvingUtilizationOfUnsecuredLines`,
caps late-payment counters) and class-balancing (downsampling the majority class) before training.
`[TB-CONFIRM]`: exact expected source/version of each raw file.

Internally, `CsvCatalog` (from the vendored CARLA) preprocesses the raw CSV before training/recourse:
continuous columns are scaled to `[0, 1]` (min-max), and categorical columns are one-hot encoded, with
a **binary** category collapsed to a single indicator column (e.g. `race` → `race_White`,
`sex` → `sex_Male`) rather than two redundant columns. All three built-in datasets happen to have only
binary categorical columns, so every categorical column becomes exactly one 0/1 column.

Sensitive attribute(s) are selected via `--sens-attr` (default `["race", "sex"]` for `adult`; only
meaningful combinations are those with a hardcoded mapping in `run_misob.py`, e.g. `age` is binarized
as `age > 30` directly from the raw (unprocessed) column, not from the one-hot output). When more than
one sensitive attribute is given, MISOB also automatically evaluates every **intersectional** group
(e.g. `race_White_&_sex_Male`) via `itertools.combinations`.

**Example raw input** (`adult.csv`, first 3 of 3,174 rows):

```csv
age,workclass,fnlwgt,education-num,marital-status,occupation,relationship,race,sex,capital-gain,capital-loss,hours-per-week,native-country,income
25,Non-Private,257064,10,Married,Managerial-Specialist,Husband,Non-White,Male,0,0,38,US,0
19,Private,181546,10,Non-Married,Managerial-Specialist,Non-Husband,White,Female,0,0,40,US,0
33,Private,89360,9,Married,Other,Husband,Non-White,Male,5178,0,55,US,1
```

### 4.2 Inference parameters (CLI)

All parameters are passed as CLI flags to `run_misob.py` (`parse_args()`); the underlying Python
functions `train_social_burden()` / `test_recourse()` accept the same concepts as keyword arguments if
you call them directly instead of via the CLI.

| Flag | Type | Default | Description |
|---|---|---|---|
| `--dataset-name` | str | `adult` | Dataset to use: `adult`, `givemesomecredit`, or `credit`. |
| `--sens-attr` | list[str] | `["race", "sex"]` | Sensitive attribute(s) to track/re-weight on. ⚠️ Cannot currently be overridden via CLI — see §3. |
| `--random-state` | int | `1234` | Seed for the train/test split and the training-metrics subsampling **only**. ⚠️ It does **not** seed PyTorch's model weight initialization or the per-epoch batch order (`np.random.permutation` in `train_social_burden`), so re-running the same command does **not** reproduce bit-identical output — verified by running the exact Quick Start command in §3 twice, which produced different (though same-shape) metrics. `[TB-CONFIRM]`. |
| `--test-size` | float | `0.3` | Fraction of data held out for the test split. |
| `--base-model` | str | `ann` | Base classifier: `ann` (PyTorch MLP) or `linear`. |
| `--hidden-sizes` | list[int] | `[128, 128]` | Hidden layer sizes for `ann`. Ignored for `linear`. ⚠️ Cannot currently be overridden via CLI — see §3. |
| `--activation` | str | `relu` | Activation for `ann`: `relu`, `tanh`, `sigmoid`, `leaky_relu`, `elu`, or `gelu`. |
| `--learning-rate` | float | `0.001` | SGD learning rate for the classifier. |
| `--batch-size` | int | `256` | Mini-batch size for training. |
| `--pre-epoch` | int | `3` | Warm-up epochs before MISOB's burden-based re-weighting kicks in. |
| `--total-epoch` | int | `6` | Total training epochs (must be ≥ `--pre-epoch`). |
| `--n-eval-train-metrics` | int | `100` | Number of training instances sampled each epoch to compute the logged training metrics. |
| `--train-recourse-method` | str | `WT` | Recourse method used during training's re-weighting step: `GS` (Growing Spheres), `WT` (Wachter), or `CCHVAE`. `AR` (Actionable Recourse) and `FACE` are implemented in `train_social_burden`'s internal method map but **not wired up in the CLI's `__main__` block** (no corresponding `recourse_hyperparam` preset), so passing them via CLI currently raises `NameError`. `[TB-CONFIRM]`. |
| `--test-recourse-method` | str | `None` (falls back to `--train-recourse-method`) | Recourse method used at test-time evaluation: `GS`, `WT`, or `CCHVAE` only — `AR`/`FACE` are not supported at test time at all (`test_recourse`'s method map omits them). |
| `--fair-strategy` | str | `burden` | Only `burden` (MISOB) is currently wired to run training+testing in `__main__`; the flag exists but no alternative branch is implemented. `[TB-CONFIRM]`. |

## 5. Output specification

`run_misob.py` writes **two CSV files per run** under `results_num/` (the directory must already exist —
see §3), plus `{dataset}_train.csv` / `{dataset}_test.csv` (the raw train/test split it created).

### 5.1 Training metrics — `results_num/{dataset}_{train_recourse_method}_{fair_strategy}_pretrain{N}_total{M}_sens{attrs}_rs{seed}_training_metrics_log.csv`

**Wide format**, one row per training epoch (56 columns for the `adult` example with 2 sensitive
attributes — column count scales with the number of sensitive-attribute groups/intersections):

| Column pattern | Meaning |
|---|---|
| `epoch` | Epoch index (0-based). |
| `accuracy` | Classifier accuracy on the sampled training-metrics subset (`--n-eval-train-metrics` instances). |
| `cost_gap_<attr>` | `max − min` of mean recourse cost across the groups of sensitive attribute `<attr>` (or intersection, e.g. `race_White_&_sex_Male`). |
| `burden_gap_<attr>` | `max − min` of mean social burden across the same groups. |
| `acc_<attr>_<group>` | Accuracy restricted to individuals in `<attr>=<group>`. |
| `tpr_<attr>_<group>` | True positive rate restricted to that group. |
| `fpr_<attr>_<group>` | False positive rate restricted to that group. |
| `ar_<attr>_<group>` | **Acceptance rate**: fraction of that group predicted positive (i.e. `P(ŷ=1)`; used as a demographic-parity-style metric, not literally "AR" the recourse method). |
| `burden_<attr>_<group>_group_<id>` | Mean social burden (`0` if `y_true=1`, else the recourse cost) for that group. |
| `cost_<attr>_<group>_group_<id>` | Mean recourse cost (Euclidean distance between the preprocessed factual and counterfactual) for that group, over currently-rejected individuals in the sampled subset. |

Example (first 2 epochs of the verified run — `--pre-epoch 1 --total-epoch 2`):

```csv
epoch,accuracy,cost_gap_race_White,burden_gap_race_White,acc_race_White_0.0,acc_race_White_1.0
0,0.75,0.464026660207834,0.2238850249469819,1.0,0.6875
1,0.55,0.2618718847397479,0.3631602634906444,0.3333333333333333,0.5882352941176471
```

### 5.2 Test metrics — `results_num/{dataset}_train{X}_test{Y}_{fair_strategy}_pretrain{N}_total{M}_sens{attrs}_rs{seed}_test_metrics_log.csv`

**Long/"tidy" format**, one row per `(metric, group)` pair, columns `metric/group,value` (41 rows for the
`adult` example). Note the asymmetry with §5.1: `fpr` is computed internally during test evaluation but
**not exported** here — only `accuracy`, `ar`, `tpr`, `cost`, and `burden` are. `[TB-CONFIRM]` whether
this omission is intentional.

| `metric/group` prefix | Meaning |
|---|---|
| `overall_accuracy/all` | Classifier accuracy on the full test split. |
| `group_accuracy/<group>` | Accuracy restricted to `<group>` (single attribute value or `attr1_val1_&_attr2_val2` intersection). |
| `group_ar/<group>` | Acceptance rate (`P(ŷ=1)`) for `<group>`. |
| `group_tpr/<group>` | True positive rate for `<group>`. |
| `group_cost/<group>` | Mean recourse cost for rejected individuals in `<group>`. |
| `group_burden/<group>` | Mean social burden for `<group>` (`0` for `y_true=1` individuals, else recourse cost). |

Example (real, non-fabricated values from one actual run of the §3 command — but note the
reproducibility caveat on `--random-state` above: re-running the identical command will produce
slightly different numbers, not these exact ones. `race_White=0.0` means "not White" given the
dataset's one-hot encoding, per §4.1):

```csv
metric/group,value
overall_accuracy/all,0.7806925498426023
group_accuracy/race_White_0.0,0.8496732026143791
group_accuracy/race_White_1.0,0.7675
group_accuracy/race_White_0.0_&_sex_Male_1.0,0.7974683544303798
group_ar/race_White_0.0,0.0588235294117647
group_ar/race_White_1.0,0.0625
group_cost/race_White_0.0,1.6080376870490791
group_cost/race_White_1.0,1.330615685694835
group_burden/race_White_0.0,0.1611647764200983
group_burden/race_White_1.0,0.1983885124680779
```

`run_misob.py`'s `__main__` also prints this final `results_df` to stdout at the end of the run.

## 6. Reproducing paper experiments

The CLI defaults in `parse_args()` (`--pre-epoch 3 --total-epoch 6 --test-size 0.3 --train-recourse-method
WT --fair-strategy burden --base-model ann`) correspond to the paper's general training setup, but exact
per-dataset/per-method hyperparameters used to produce the paper's tables are not otherwise checked into
this repo (no experiment-sweep config beyond `experimental_setup.yaml`, which holds CARLA's own generic
recourse-method hyperparameter defaults, not MISOB's paper-specific sweep). There is also a known
discrepancy between the paper (Table 2 reports the burden/accuracy trade-off weight α=0.3) and the code
(hardcoded `0.2` at `run_misob.py:377`, not exposed via CLI at all) — see
[`NOTES/open_questions_for_novi.md`](NOTES/open_questions_for_novi.md) item 1. `[TB-CONFIRM]` with the
authors before treating any single CLI invocation as "the" paper reproduction.

## 7. Citation

```bibtex
@inproceedings{barrainkua2026misob,
  title     = {Revisiting (Un)Fairness in Recourse by Minimizing Worst-Case Social Burden},
  author    = {Barrainkua, Ainhize and De Toni, Giovanni and Lozano, Jose A. and Quadrianto, Novi},
  booktitle = {Proceedings of the 40th AAAI Conference on Artificial Intelligence (AAAI-26)},
  year      = {2026},
  note      = {Oral presentation}
}
```

Extended version (arXiv): [arxiv.org/abs/2509.04128](https://arxiv.org/abs/2509.04128).
`[TB-CONFIRM]`: exact AAAI proceedings page range/DOI/volume were not yet visible in the local paper PDF
(only the AAAI-26 first-page stamp, page 19693) and should be filled in once the official proceedings
entry is published. Also note the paper PDF lists the code URL as `github.com/abarrainkua/MISOB`, while
this repository is `github.com/wearepal/MISOB` — `[TB-CONFIRM]` whether the paper's camera-ready should
be updated, or whether one is a fork/mirror of the other.

## 8. License & Acknowledgements

Licensed under [Apache License 2.0](LICENSE).

Built on top of [CARLA (Counterfactual And Recourse Library)](https://github.com/carla-recourse/CARLA) —
we acknowledge the original CARLA authors and their foundational work in the field of recourse. This
integration into the **TANGO Library** is supported by the TANGO project (Horizon Europe, GA 101120763).
