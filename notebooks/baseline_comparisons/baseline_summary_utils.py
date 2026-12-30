"""Fresh paired statistics and detailed comparison plots from individual loss rows."""
import numpy as np
import pandas as pd
from scipy import stats

def paired_statistics(frame, model, higher_is_better, loss_source='pertestgroup', test_type='one-sided'):
    if frame.duplicated(['fold', 'group', 'model_type']).any():
        raise ValueError('Duplicate model/group scores before pairing.')
    pairs = frame.pivot(index=['fold', 'group'], columns='model_type', values='loss')
    pairs = pairs.reindex(columns=['actual', model])
    usable = pairs.loc[np.isfinite(pairs).all(axis=1)]
    n_test_groups = len(usable)
    if loss_source == 'mean':
        usable = usable.groupby(level='fold').mean()
    gain = (usable.actual - usable[model]) * (1 if higher_is_better else -1)
    mean_gain = float(gain.mean()) if len(gain) else np.nan
    effect, pval = np.nan, np.nan
    if len(gain) >= 2:
        sd = gain.std(ddof=1)
        effect = (float(mean_gain/sd) if sd > 0 else
                  0. if mean_gain == 0 else float(np.copysign(np.inf, mean_gain)))
        alternative = 'greater' if test_type == 'one-sided' else 'two-sided'
        pval = 1. if gain.eq(0).all() else float(stats.wilcoxon(gain, alternative=alternative).pvalue)
    return dict(n_total=len(pairs), n_pairs=len(gain), n_test_groups=n_test_groups,
                mean_sclembas=usable.actual.mean(), mean_baseline=usable[model].mean(),
                mean_gain=mean_gain, d_gain=effect, pval=pval)


def correct_statistics(table, correction, fdr_alpha=.10, uncorrected_alpha=.05,
                       loss_source='pertestgroup', test_type='one-sided'):
    """One BH family per dataset; retain the actual family sizes in the export."""
    if correction not in ['across_models', 'within_metric', 'within_feature', 'none']:
        raise ValueError('Unknown correction: {}'.format(correction))
    result = table.copy().reset_index(drop=True)
    valid_p = result.pval.dropna()
    if not valid_p.between(0, 1).all():
        raise ValueError('Invalid comparison p-values.')
    result['bh_fdr'] = np.nan
    result['family_n_p'] = 0
    result['correction'] = correction
    keys = ['author', 'comparison']
    if correction == 'across_models':
        keys += ['grouping', 'metric']
    elif correction == 'within_metric':
        keys += ['metric_family']
    elif correction == 'within_feature':
        keys += ['feature_mode']
    if correction != 'none':
        for indices in result.groupby(keys, sort=False).groups.values():
            valid = result.loc[indices, 'pval'].dropna()
            result.loc[indices, 'family_n_p'] = len(valid)
            if len(valid):
                result.loc[valid.index, 'bh_fdr'] = stats.false_discovery_control(valid.to_numpy(), method='bh')
    result['significance_type'] = 'p' if correction == 'none' else 'q'
    result['significance_alpha'] = uncorrected_alpha if correction == 'none' else fdr_alpha
    result['significance_value'] = result.pval if correction == 'none' else result.bh_fdr
    result['is_significant'] = (result.pval.lt(uncorrected_alpha) if correction == 'none'
                                else result.bh_fdr.le(fdr_alpha))
    result['direction_win'] = result.mean_gain.gt(0) & result.n_pairs.ge(2)
    result['significant_win'] = result.direction_win & result.is_significant
    result['effect_status'] = np.select([result.d_gain.isna(), np.isinf(result.d_gain)],
                                        ['unavailable', 'infinite'], default='finite')
    result['test_type'], result['loss_source'] = test_type, loss_source
    return result


NATIVE_METRICS = {
    'RMSE': ('RMSE', 'Global', False),
    'PearsonDelta': ('PearsonDelta', 'Global', True),
    'WMSE': ('MSE', 'Weighted', False),
    'WR2Delta': ('R2Delta', 'Weighted', True),
    'RMSEDE': ('RMSE', 'DE-filtered', False),
    'PearsonDeltaDE': ('PearsonDelta', 'DE-filtered', True),
}


def summarize_prediction_scores(scores, correction='within_metric', fdr_alpha=.10,
                                uncorrected_alpha=.05, loss_source='pertestgroup', test_type='one-sided'):
    rows = []
    for author in scores.author.drop_duplicates():
        for metric in ['EMD', 'EnergyMMD', 'Rank', 'Cosine residual']:
            for mode in ['Global', 'Weighted', 'DE-filtered']:
                subset = scores.loc[scores.author.eq(author) & scores.metric.eq(metric) & scores.feature_mode.eq(mode)]
                result = paired_statistics(subset, 'CPA', metric == 'Rank', loss_source, test_type)
                unit = 'fold' if metric == 'Rank' else 'perturbation' if metric == 'Cosine residual' else 'condition'
                grouping = 'condition' if metric in ['EMD','EnergyMMD'] else 'perturbation'
                result.update(author=author, comparison='CPA', baseline='CPA', grouping=grouping, scoring_unit=unit,
                              metric=metric, metric_family=metric, feature_mode=mode,
                              reason='; '.join(sorted(set(subset.reason.dropna())-{''})))
                for column in ['drf_run_id', 'de_contrast', 'selected_delta_reference']:
                    if column in subset and subset[column].nunique(dropna=False) == 1:
                        result[column] = subset[column].iloc[0]
                rows.append(result)
    return correct_statistics(pd.DataFrame(rows), correction, fdr_alpha, uncorrected_alpha, loss_source, test_type)


def combine_prediction_scores(sclembas, cpa):
    keys = ['author', 'fold', 'group', 'metric', 'feature_mode']
    if sclembas.duplicated(keys).any() or cpa.duplicated(keys).any():
        raise ValueError('Duplicate prediction metric rows.')
    a, b = sclembas.set_index(keys).sort_index(), cpa.set_index(keys).sort_index()
    if not a.index.equals(b.index):
        raise ValueError('The scLEMBAS and CPA scoring targets do not match.')
    for column in ['scoring_unit', 'n_features', 'de_contrast', 'cosine_origin', 'drf_run_id']:
        if not a[column].equals(b[column]):
            raise ValueError('The scLEMBAS and CPA {} definitions differ.'.format(column))
    return pd.concat([sclembas, cpa], ignore_index=True)


def prepare_native_bulk_scores(scores):
    result = scores.loc[scores['groupby'].eq('perturbation') &
                        scores.model_type.isin(['actual', 'LEMBASbulk_baseline'])].copy()
    result['metric'] = result.loss_type.str.replace(r'_perturbation$', '', regex=True)
    result = result.loc[result.metric.isin(NATIVE_METRICS)].copy()
    result['feature_mode'] = result.metric.map(lambda m: NATIVE_METRICS[m][1])
    return result


def summarize_bulk_scores(scores, author, correction='within_metric', fdr_alpha=.10,
                          uncorrected_alpha=.05, loss_source='pertestgroup', test_type='one-sided'):
    scores = prepare_native_bulk_scores(scores)
    rows = []
    for metric, (family, mode, higher) in NATIVE_METRICS.items():
        subset = scores.loc[scores.metric.eq(metric)]
        row = paired_statistics(subset, 'LEMBASbulk_baseline', higher, loss_source, test_type)
        row.update(author=author, comparison='Bulk LEMBAS', baseline='LEMBASbulk', grouping='perturbation',
                   scoring_unit='perturbation', metric=metric, metric_family=family, feature_mode=mode,
                   model_type_1='actual', model_type_2='LEMBASbulk_baseline')
        rows.append(row)
    return correct_statistics(pd.DataFrame(rows), correction, fdr_alpha, uncorrected_alpha, loss_source, test_type)


def plot_detailed_comparison(scores, comparisons, panels, model, title, ncols=3,
                             loss_source='pertestgroup'):
    import matplotlib.pyplot as plt
    import seaborn as sns
    nrows = int(np.ceil(len(panels)/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 3.8*nrows), squeeze=False,
                              constrained_layout=True)
    for panel, (metric, mode, label) in zip(axes.flat, panels):
        subset = scores.loc[scores.metric.eq(metric) & scores.feature_mode.eq(mode)].copy()
        row = comparisons.loc[comparisons.metric.eq(metric) & comparisons.feature_mode.eq(mode)]
        if len(row) != 1:
            raise ValueError('Expected one statistic for a detailed comparison panel.')
        row = row.iloc[0]
        if loss_source == 'mean':
            subset = subset.groupby(['fold', 'model_type'], as_index=False).loss.mean()
        subset = subset.loc[np.isfinite(subset.loss)]
        panel.set_title(label, fontsize=12, pad=28)
        panel.set_xlabel('')
        panel.set_ylabel(metric)
        if subset.empty:
            panel.text(.5, .5, 'Unavailable', ha='center', va='center', transform=panel.transAxes)
            panel.set_xticks([])
            continue
        order = ['actual', model]
        sns.violinplot(data=subset, x='model_type', y='loss', order=order, cut=0, ax=panel)
        sns.stripplot(data=subset, x='model_type', y='loss', order=order,
                      color='black', alpha=.35, size=3, ax=panel)
        panel.set_xticks([0, 1], ['scLEMBAS', 'CPA' if model == 'CPA' else 'Bulk LEMBAS'])
        panel.set_xlabel('')
        value = row.significance_value
        statistic = 'p' if row.significance_type == 'p' else 'BH q'
        text = ('{} = {:.3g}; d(gain) = {:+.2f}; n = {}'.format(statistic, value, row.d_gain, int(row.n_pairs))
                if pd.notna(value) else 'Insufficient paired scores')
        panel.text(.5, 1.015, text, ha='center', va='bottom', transform=panel.transAxes, fontsize=9)
    for panel in list(axes.flat)[len(panels):]:
        panel.set_visible(False)
    fig.suptitle(title, fontsize=16)
    return fig, axes
