# Baseline comparison notebook run order

Paths are relative to `notebooks/`. Run author-specific steps for both McCauley and Kang.

| Order | Location | Notebooks / action |
| --- | --- | --- |
| 1 | Author-specific training | McCauley `05_Training/`; Kang `04_Training/`: train the required scLEMBAS, CPA, bulk and pseudobulk baseline models. Reuse existing fitted models when available. |
| 2 | `baseline_comparisons/` | **Selection/calibration section** of `pseudobulk_DRF_reference_selection.ipynb`: select and save the reference–contrast pairs **after training and before loss calculations**. Its final model-comparison section belongs later, at step 6. |
| 3 | Author-specific assessment | Generate scLEMBAS predictions (`06A` McCauley / `05A` Kang), then observed DE (`06B_get_DE_genes.ipynb` / `05B_get_DE_genes.ipynb`). |
| 4 | Author-specific assessment | Calculate scLEMBAS losses in `06C_get_scLEMBAS_losses.ipynb` / `05C_get_scLEMBAS_losses.ipynb`. Under each author's `01_test_accuracy/`, calculate baseline losses in `01B_psuedobulk_baselines/00A_get_psuedobulk_baseline_losses.ipynb`, bulk losses in `01B_psuedobulk_baselines/00B_get_LEMBASbulk_losses.ipynb`, and CPA losses in `01C_cpa_comparison.ipynb`. These loss notebooks can run in either order once their inputs are ready. |
| 5 | Author-specific assessment | If needed, run the existing native statistics in `01_test_accuracy/01B_psuedobulk_baselines/02_psuedobulk_baseline_quantification.ipynb`. No new distributional statistics are added there. |
| 6 | `baseline_comparisons/` | Optional: run **Calculate model comparisons for DRF ranks 1–4** in `pseudobulk_DRF_reference_selection.ipynb`, loading the saved rankings without rerunning selection/calibration. |
| 7 | `baseline_comparisons/` | Run `01_baseline_lollipop_summary.ipynb` after the required loss exports are complete. |
| 8 | `baseline_comparisons/` | Run the retained distributional sections of `02_condition_deeper_exploration.ipynb`: independent-real-cell calibration and EMD/energy-MMD condition-baseline comparisons. The NN–training-count analyses have been removed. |

Assessment roots are `McCauley_2024/06_assess_predictions/` and `Kang_2017/05_assess_predictions/`.

**For updates:** reuse unchanged training, predictions, observed DE, DRF selection and bulk losses. Adding MMD does not require rerunning them. Refit MLP only if its single-cell prediction artifact is missing. Refresh the affected loss exports, then the downstream summaries.
