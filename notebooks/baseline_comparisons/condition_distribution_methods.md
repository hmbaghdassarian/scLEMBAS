# Condition-baseline follow-up methods

## Weighted and DE-filtered distributional metrics

For each held-out cell type–perturbation condition, observed and predicted TF-activity populations were compared using the condition reference–contrast selection from the canonical DRF pipeline. The same observed-only DE selector was applied to every model. Mann–Whitney tests with BH adjustment identified eligible TFs using adjusted p ≤ .05 and absolute Cliff’s delta ≥ .15. The DE-filtered analysis retained at most the top 20% of all TFs by absolute effect size and required at least ten eligible TFs. Both effect directions were included.

For weighted scores, absolute observed Cliff’s deltas were min–max scaled, squared, and normalized to weights summing to one; equal magnitudes yielded uniform weights. Each activity coordinate was transformed as

\[
\widetilde x_j=\sqrt{d w_j}\,x_j,
\]

where \(d\) is the full number of TFs. Thus, uniform weights recover the global coordinate geometry. DE-filtered scores used the selected TF coordinates without additional scaling. The same transformation was applied to observations and predictions. No mean subtraction, variance normalization, or cluster alignment was performed; the delta reference was recorded but not subtracted.

EMD retained the existing debiased GeomLoss Sinkhorn implementation with p=2, blur=.05, uniform unit-total-mass populations, and ground cost \(\|x-y\|_2^2/2\). Energy-MMD used `SamplesLoss('energy')`, retaining GeomLoss’s default numerical stabilization. This energy-distance MMD uses unsquared Euclidean distances and is half the conventional energy-distance expression. Its empirical expression, before numerical stabilization, is

\[
\frac{1}{nm}\sum_{i,j}\|x_i-y_j\|_2
-\frac{1}{2n^2}\sum_{i,i'}\|x_i-x_{i'}\|_2
-\frac{1}{2m^2}\sum_{j,j'}\|y_j-y_{j'}\|_2.
\]

This follows the energy-MMD metric family used by [PerturBench, §4.2.2](https://arxiv.org/html/2408.10609v4#S4.SS2.SSS2), evaluated here in TF-activity space. Implementation conventions are described in the [GeomLoss API](https://www.kernel-operations.io/geomloss/api/pytorch-api.html).

## Independent real-cell positive control

For each condition, two disjoint samples A/B were drawn from the observed evaluation cells. Each sample contained the minimum of half the observed condition count (rounded down) and the available model prediction counts. A and each model were compared against the same B, with matched nominal sample sizes and identical observed-condition masks/weights. Predictions used matched source-cell draws across models. Twenty repetitions were averaged within each condition before statistical testing. These are technical cell splits rather than independent donors or experiments. Global, weighted and DE-filtered scores were evaluated for scLEMBAS, MLP, PerturbMean, Condition Linear and CPA. Positive effects in the calibration plots favor the real-cell sample.

## Condition-baseline outputs and statistical comparisons

The original pooled MLP architecture, sampling, seed and stopping rules were retained. Its canonical training fit additionally saved frozen weights and cell-specific source-to-target predictions before averaging; its original mean-prediction CSV remained available to all existing analyses. MLP sources were matched to the held-out cell type and prediction direction, including both Kang arms. The other condition baselines repeated their single predicted vector to match the scLEMBAS prediction count. Identical repetitions can be compressed to the equivalent point measure when evaluating either metric. Cell variation was retained for scLEMBAS and CPA.

Ordinary losses were calculated in the canonical model-specific notebooks. Conditions were paired using the existing main-summary Wilcoxon and paired standardized-effect helpers. Tests were two-sided, with q ≤ .10. BH correction included five models within each dataset × metric × feature mode for the positive control and three condition baselines for the scLEMBAS comparisons. Part B included weighted and DE-filtered scores; energy-MMD was primary and EMD was retained as a sensitivity endpoint. CPA’s main summary retained its existing correction family across feature modes within metric, with energy-MMD added as a separate metric family.

## Training support

For each held-out condition, actual training barcodes sharing its perturbation/state and sharing its cell type were counted separately. These counts were correlated with held-out condition-mean weighted MSE and DE-filtered RMSE for scLEMBAS and MLP using two-sided Spearman tests. BH included two models × two count definitions within each dataset × error metric. Conditions were the observations; these associations were not interpreted as causal training-size effects.
