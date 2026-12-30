# Baseline comparisons: installation and clean run

The updated pipeline has no dependency on the previous exploratory notebooks, caches, NN diagnostic archives, concordance job or subcluster results. It uses the ordinary TF files, five-fold split JSONs, frozen model predictions and canonical loss exports. The update does not retrain scLEMBAS or CPA. MLP is refitted once if its new canonical cell-level artifact is missing.

The two summary notebooks are now:

- `notebooks/baseline_comparisons/01_baseline_lollipop_summary.ipynb`
- `notebooks/baseline_comparisons/02_condition_deeper_exploration.ipynb`

All nine requested baseline-specific files and the existing CPA class-weight test moved into this directory. New shared modules are `distribution_metric_utils.py` and `condition_analysis_utils.py`. Caller notebooks and the CPA class-weight test use the new location. Existing `01B_psuedobulk_baselines/02_psuedobulk_baseline_quantification.ipynb` statistics are unchanged; only import setup was added. Modified notebooks are delivered without old execution outputs.

## Transfer and install

On your local computer:

```bash
scp ~/Downloads/scLEMBAS_condition_baseline_update.zip hmbaghda@orcd-login.mit.edu:/home/hmbaghda/Projects/
```

On ORCD, unpack the relative paths over the existing repo:

```bash
REPO_DIR=/home/hmbaghda/Projects/scLEMBAS
DATA_DIR=/home/hmbaghda/orcd/pool/scLEMBAS/analysis
unzip -o /home/hmbaghda/Projects/scLEMBAS_condition_baseline_update.zip -d "$REPO_DIR"
```

Remove the obsolete root copies **after** installing the moved versions:

```bash
rm -f -- \
  "$REPO_DIR/notebooks/CPA_training_correction_changes.json" \
  "$REPO_DIR/notebooks/CPA_training_weights_fix.md" \
  "$REPO_DIR/notebooks/baseline_lollipop_summary.ipynb" \
  "$REPO_DIR/notebooks/baseline_metric_utils.py" \
  "$REPO_DIR/notebooks/baseline_summary_utils.py" \
  "$REPO_DIR/notebooks/cpa_comparison_utils.py" \
  "$REPO_DIR/notebooks/cpa_training_weights.py" \
  "$REPO_DIR/notebooks/pseudobulk_DRF_reference_selection.ipynb" \
  "$REPO_DIR/notebooks/pseudobulk_utils.py" \
  "$REPO_DIR/notebooks/tests/test_cpa_training_weights.py"
```

An equivalent root-copy cleanup is included as `remove_obsolete_root_copies.sh` in this directory. Restart notebook kernels after installing; already-imported modules otherwise remain in memory.

## Remove the old exploratory work

These commands target the exploratory files previously supplied in this chat and their output directories. They do not remove canonical model checkpoints, TF data, prediction files, DRF selection, native loss files, or the new follow-up outputs. They are provided for you to run; they were not executed against your ORCD data.

```bash
REPO_DIR=/home/hmbaghda/Projects/scLEMBAS
DATA_DIR=/home/hmbaghda/orcd/pool/scLEMBAS/analysis

rm -f -- \
  "$REPO_DIR/notebooks/condition_baseline_exploration.ipynb" \
  "$REPO_DIR/notebooks/condition_baseline_exploration_v2.ipynb" \
  "$REPO_DIR/notebooks/condition_baseline_exploration_v2_README.md" \
  "$REPO_DIR/notebooks/condition_baseline_exploration_v2_validation.json" \
  "$REPO_DIR/notebooks/scLEMBAS_condition_exploration_v2.zip" \
  "$REPO_DIR/notebooks/condition_baseline_v2_assessment.md" \
  "$REPO_DIR/notebooks/scLEMBAS_condition_exploration_checkpoint_2026-12-29.md" \
  "$REPO_DIR/notebooks/condition_baseline_exploration_checkpoint.md" \
  "$REPO_DIR/notebooks/condition_baseline_exploration_checkpoint.zip" \
  "$REPO_DIR/notebooks/run_condition_concordance.py" \
  "$REPO_DIR/notebooks/run_condition_concordance.sbatch"

rm -rf -- \
  "$DATA_DIR/processed/condition_baseline_exploration_v1" \
  "$DATA_DIR/processed/condition_baseline_exploration_v2"

rm -f -- \
  "$DATA_DIR/processed/condition_baseline_tasks_1_2.tar.gz" \
  "$DATA_DIR/processed/condition_baseline_nn_diagnostics.tar.gz"
```

If old Slurm logs are no longer needed, these narrowly named log patterns can also be removed from the original submission directory:

```bash
rm -f -- "$REPO_DIR"/notebooks/concordance_*.out "$REPO_DIR"/notebooks/concordance_*.err
```

## Run order

Use your usual allocated compute node and the appropriate existing Python/CPA kernels. Python-only loss calculations use the scLEMBAS environment; no R kernel or concordance Slurm job is involved. The notebooks retain your usual project/data paths. The relocated summary notebooks also accept `SCLEMBAS_REPO` and `SCLEMBAS_DATA_PATH` overrides.

| Order | Notebook, for each dataset unless noted | What to run |
| --- | --- | --- |
| 1 | McCauley `05_Training/05Biv_train_psuedobulk_baselines.ipynb`; Kang `04_Training/04Biv_train_psuedobulk_baselines.ipynb` | Run from a fresh kernel. Missing cell-level MLP outputs force its fit. Existing pseudobulk CSV format is preserved. Keep Kang `condition_include_control=True`. |
| 2 | `baseline_comparisons/pseudobulk_DRF_reference_selection.ipynb` | Run the current reference-selection pipeline after prediction CSVs are finalized. This notebook covers both datasets. |
| 3 | McCauley `06_assess_predictions/06B_get_DE_genes.ipynb`; Kang `05_assess_predictions/05B_get_DE_genes.ipynb` | Regenerate observed DE after the selected-reference run. |
| 4 | McCauley `06_assess_predictions/06C_get_scLEMBAS_losses.ipynb`; Kang `05_assess_predictions/05C_get_scLEMBAS_losses.ipynb` | Calculate native profile losses and the extended canonical prediction exports, now including EMD and EnergyMMD in all three feature modes. The pre-existing ablation blocks still require their usual canonical predictions if you execute those blocks. |
| 5 | Each dataset’s `01_test_accuracy/01B_psuedobulk_baselines/00A_get_psuedobulk_baseline_losses.ipynb` | Recalculate ordinary baseline losses and the new final **Condition distribution losses** section. This is where MLP cell outputs and repeated point predictions are scored. |
| 6 | Each dataset’s `01_test_accuracy/01B_psuedobulk_baselines/00B_get_LEMBASbulk_losses.ipynb` | Refresh the existing bulk loss exports after the reference-selection run, so the main summary has matching provenance. No new bulk distributional analysis is added. |
| 7 | Each dataset’s `01_test_accuracy/01C_cpa_comparison.ipynb` | Generate the ordinary CPA predictions if absent, then run the extended canonical loss-export section and downstream details. CPA’s corrected trained checkpoint can be reused. The companion legacy MMD section also exports full/PLS scores using the same already-fitted transforms as legacy EMD. |
| 8 | `baseline_comparisons/01_baseline_lollipop_summary.ipynb` | Restart and Run All. Existing comparisons remain, and CPA now includes EnergyMMD. Configuration now precedes its first use. |
| 9 | `baseline_comparisons/02_condition_deeper_exploration.ipynb` | Restart and Run All. It computes the two separate count correlations, the 20-split real-cell control, statistics and both new lollipop figures. |

Orders 4–7 must all complete before the main summary; run sequentially when sharing a GPU. Steps 2–6 refresh the canonical reference/DE/loss provenance after the MLP CSV is regenerated. You do not need to run the old pseudobulk quantification notebooks to obtain the new comparisons.

If the canonical scLEMBAS or CPA prediction artifacts do not exist, first generate them through their usual prediction notebooks/checkpoints. No exploratory prediction artifact is accepted as a substitute. If CPA predictions already exist, its extended metric export can be rerun without retraining the model or regenerating those predictions; run the ordinary setup/data-loading cells needed by the section.

## Outputs and statistical definitions

- scLEMBAS/CPA metric files: `processed/{author}_{scLEMBAS|CPA}_comparison_losses.csv` plus JSON provenance. The new schema requires both model exports to be regenerated together.
- Condition-baseline metric files: `processed/{author}_condition_baseline_distribution_losses.csv` plus JSON provenance and an observed DE audit.
- MLP outputs: `interim/{author}_fold{fold}_MLPbaseline_single_cell.npz`, `.json`, and `.pt`. The NPZ holds cell outputs/source barcodes; the PT holds frozen weights. The usual `*_MLPbaseline_prediction.csv` still holds repeated condition means for all existing consumers.
- Main summary: its existing `processed/baseline_lollipop_summary` and figure routes.
- New follow-up tables: `processed/condition_deeper_exploration/`.
- New follow-up figures: `figures/condition_deeper_exploration/`.

The new notebook saves separate rows for `same_perturbation` and `same_cell_type` training counts, using actual fold training barcodes. Counts are correlated separately with weighted MSE and DE-filtered RMSE, for scLEMBAS and MLP. Spearman tests are two-sided; BH includes four model/count-definition tests within each dataset × error metric. Manuscript sentences are computed from the actual results, including nonsignificant or positive associations.

Part A includes scLEMBAS and four baselines, global/weighted/DE-filtered features and both distribution metrics. Its positive effects favor independent real cells. Repetitions are averaged within condition, and BH includes five models within dataset × metric × feature mode.

Part B includes three condition baselines, weighted/DE-filtered features and both distribution metrics. EnergyMMD is primary; EMD is a sensitivity endpoint. Positive effects favor scLEMBAS. BH includes three baselines within dataset × metric × feature mode. CPA’s main-summary correction remains across feature modes within each metric family. All paired tests default to two-sided, q ≤ .10, and the existing paired standardized mean-gain effect.

Methods wording is in `condition_distribution_methods.md`. No subclustering, shuffled-label tests, DE-concordance rerun or GAMM is part of this new analysis.

## Return the new results

On ORCD, after both summary notebooks finish:

```bash
DATA_DIR=/home/hmbaghda/orcd/pool/scLEMBAS/analysis
tar -czf "$DATA_DIR/processed/condition_deeper_exploration_results.tar.gz" \
  -C "$DATA_DIR" processed/condition_deeper_exploration \
  processed/baseline_lollipop_summary figures/condition_deeper_exploration
```

On your local computer:

```bash
scp hmbaghda@orcd-login.mit.edu:/home/hmbaghda/orcd/pool/scLEMBAS/analysis/processed/condition_deeper_exploration_results.tar.gz ~/Downloads/
scp hmbaghda@orcd-login.mit.edu:/home/hmbaghda/Projects/scLEMBAS/notebooks/baseline_comparisons/02_condition_deeper_exploration.ipynb ~/Downloads/
```

Upload the result archive and executed notebook for assessment.

## Validation

The CPU synthetic integration test fits canonical MLPs, saves/loads both output resolutions, exercises both datasets and all five folds, generates native errors, exports CPA/scLEMBAS/baseline distributional losses, and executes the new notebook from an empty namespace. It also checks metric definitions, constant-vector equivalence, source alignment, family sizes and stale-artifact rejection. With `SCLEMBAS_ORIGINAL_REPO` set to an unmodified archive, it additionally checks exact original MLP mean predictions and observed-selector parity. It writes only temporary synthetic data.

```bash
python notebooks/baseline_comparisons/tests/test_condition_distributions.py
```

The biological data and GPU/CPA runtime remain on ORCD; the delivered notebook contains no precomputed scientific findings.
