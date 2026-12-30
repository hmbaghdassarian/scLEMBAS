"""Shared preparation for the pseudobulk baseline comparisons."""

import os
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.linear_model import LinearRegression

from notebook_utils import pb_y_pred
from scLEMBAS.metrics import distances
from scLEMBAS.metrics.differential_expression import get_de, get_weighting
REFERENCE_SCHEMA = 'datasetwide_direct_group_v2'
SELECTION_PANEL = 'exploratory_six_controls_three_drf'
DELTA_CODES = {'delta_A': '3i', 'delta_B': '3ii', 'delta_C': '3iii'}
CONTRAST_CODES = {'contrast_A': '3i', 'contrast_B': '3ii', 'contrast_C': '3iii', 'contrast_D': '3iv'}
DELTA_DESCRIPTIONS = {
    'delta_A': 'source-state cells in other cell types',
    'delta_B': 'non-source, non-target perturbations in other cell types',
    'delta_C': 'source state plus non-target perturbations in other cell types',
}
CONTRAST_DESCRIPTIONS = {
    'contrast_A': 'source-state cells within the target cell type',
    'contrast_B': 'non-source, non-target perturbations within the target cell type',
    'contrast_C': 'source-state cells in other cell types',
    'contrast_D': 'non-source, non-target perturbations in other cell types',
}
GROUPINGS = ['perturbation', 'cell_type', 'condition']
PROTOCOL_VARIANTS = ['primary']


def read_reference_rankings(path = None, data_path = None):
    """Read the CSV written by pseudobulk_DRF_reference_selection.ipynb."""
    if path is None:
        if data_path is None:
            raise ValueError('Pass data_path to read the DRF rankings from data_path/processed/.')
        path = Path(data_path) / 'processed' / 'pseudobulk_DRF_rankings.csv'
    else:
        path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Run pseudobulk_DRF_reference_selection.ipynb first: {}'.format(path))
    rankings = pd.read_csv(path)
    required = {'grouping', 'pair', 'delta_reference', 'de_contrast', 'rank', 'vote_share',
                'rank_eligible', 'is_main', 'run_complete', 'run_id',
                'reference_schema', 'profile_aggregation', 'selection_panel', 'selection_run_id',
                'scoring_signature', 'criteria', 'tie_rule', 'generation_mode'}
    if rankings.empty:
        raise ValueError('The DRF rankings CSV contains no rows: {}'.format(path))
    missing = sorted(required - set(rankings.columns))
    if missing:
        raise ValueError('Outdated DRF export at {}. Missing columns: {}. Run the final DRF notebook to calculate and export the six-control calibration.'.format(path, missing))
    if (not rankings.reference_schema.eq(REFERENCE_SCHEMA).all()
        or not rankings.profile_aggregation.eq('pooled_cells_before_metric').all()
        or not rankings.selection_panel.eq(SELECTION_PANEL).all()
        or not rankings.criteria.eq('maximin_drf;median_drf;mean_drf').all()
        or not rankings.tie_rule.eq('split_primary_ties').all()
        or not rankings.generation_mode.eq('clean_final_six').all()):
        raise ValueError('Run the updated DRF notebook to export the six-control, three-criterion selection.')
    for column in ['rank_eligible', 'is_main', 'run_complete']:
        rankings[column] = rankings[column].astype(str).str.lower().eq('true')
    if (not rankings.run_complete.all() or rankings.run_id.isna().any() or rankings.run_id.nunique() != 1
        or rankings.selection_run_id.isna().any() or rankings.selection_run_id.nunique() != 1
        or rankings.scoring_signature.isna().any() or rankings.scoring_signature.nunique() != 1):
        raise ValueError('The DRF rankings are incomplete or mix different runs.')
    if set(rankings.grouping) != set(GROUPINGS) or rankings.duplicated(['grouping', 'pair']).any():
        raise ValueError('Invalid grouping/pair rows in the DRF rankings.')
    for grouping in GROUPINGS:
        for column in ['is_main']:
            choice = rankings.loc[rankings.grouping.eq(grouping) & rankings[column]]
            if len(choice) != 1 or not choice.rank_eligible.all():
                raise ValueError('Missing or unavailable {} pair for {}'.format(column, grouping))
    return rankings


def load_reference_protocol(path = None, variant = 'primary', data_path = None):
    """Read the selected primary pair from the final DRF rankings CSV."""
    if variant not in PROTOCOL_VARIANTS:
        raise ValueError('Unknown reference protocol: {}'.format(variant))
    rankings = read_reference_rankings(path, data_path = data_path)
    flag = {'primary': 'is_main'}[variant]
    choices = rankings.loc[rankings[flag]].set_index('grouping')
    return choices.delta_reference.to_dict(), choices.de_contrast.to_dict()


def load_reference_protocols(path = None, include_sensitivity = True, data_path = None):
    """Load the selected primary scheme; ranks 1–4 are reported separately."""
    variants = PROTOCOL_VARIANTS if include_sensitivity else ['primary']
    return {
        variant: dict(zip(['delta_references', 'de_contrasts'], load_reference_protocol(path, variant, data_path = data_path)))
        for variant in variants
    }


def reference_protocol_metadata(path = None, data_path = None):
    """Describe each grouping's selected primary scheme and its DRF rank."""
    rankings = read_reference_rankings(path, data_path = data_path)
    flags = {'primary': 'is_main'}
    rows = []
    for grouping in GROUPINGS:
        seen = {}
        group = rankings.loc[rankings.grouping.eq(grouping)]
        for variant in PROTOCOL_VARIANTS:
            choice = group.loc[group[flags[variant]]].iloc[0]
            delta, contrast, pair = choice.delta_reference, choice.de_contrast, choice.pair
            rows.append(dict(grouping = grouping, reference_protocol = variant,
                delta_reference = delta, de_contrast = contrast, pair = pair,
                drf_rank = int(choice['rank']), drf_vote_share = float(choice.vote_share),
                drf_rank_ties = int(np.isclose(group.loc[group.rank_eligible, 'vote_share'],
                    choice.vote_share, rtol = 0, atol = 1e-10).sum()),
                same_pair_as = seen.get(pair, ''), drf_run_id = choice.run_id,
                delta_description = DELTA_DESCRIPTIONS[delta],
                contrast_description = CONTRAST_DESCRIPTIONS[contrast]))
            seen.setdefault(pair, variant)
    return pd.DataFrame(rows)


def reference_loss_path(data_path, author, model, suffix = 'per_testgroup',
                        variant = 'primary'):
    """Keep primary filenames and store each sensitivity scheme separately."""
    if variant not in PROTOCOL_VARIANTS:
        raise ValueError('Unknown reference protocol: {}'.format(variant))
    suffix = '' if suffix is None else '_' + suffix
    variant_suffix = '' if variant == 'primary' else '_' + variant
    return Path(data_path) / 'processed' / '{}_{}_losses{}{}.csv'.format(
        author, model, suffix, variant_suffix)

def source_and_rest(obs, condition, author, cat_col, pert_col, ctrl_pert):
    """Return the source arm and eligible comparison states for one target.

    Kang CTRL targets reverse the source arm to STIM. With only two arms,
    the across-cell-type analogue of a remaining perturbation is the target
    arm in other cell types; a within-cell-type remaining arm is unavailable.
    """
    context, target = str(condition).split('^', 1)
    source = 'STIM' if author == 'Kang' and target == ctrl_pert else ctrl_pert
    states = set(obs[pert_col].dropna().astype(str))
    rest = {target} if author == 'Kang' else states - {source, target}
    return context, target, source, rest

def reference_mask(obs, condition, code, author, cat_col, pert_col, ctrl_pert):
    """Identify comparison cells for a single target condition."""
    target = obs.loc[obs['condition'].astype(str).eq(str(condition))]
    if target.empty:
        raise ValueError('Unknown target condition: {}'.format(condition))
    return grouped_reference_mask(obs, target, code, author, cat_col, pert_col, ctrl_pert)

def summarize_condition_losses(losses, grouping):
    """Reject post-metric aggregation; pool raw cells with pseudobulk_profiles."""
    raise ValueError('Pool raw cells by {} before scoring; condition-score averaging is obsolete.'.format(grouping))

def validate_reference_losses(losses, data_path = None):
    """Reject old aggregation, mixed protocols and stale calibration runs."""
    required = {'reference_schema', 'reference_scope', 'scoring_unit', 'groupby',
                'profile_aggregation', 'drf_run_id', 'reference_protocol'}
    if (not required.issubset(losses) or losses.empty
        or not losses.reference_schema.eq(REFERENCE_SCHEMA).all()
        or not losses.reference_scope.eq('datasetwide').all()
        or not losses.scoring_unit.eq(losses['groupby']).all()
        or not losses.profile_aggregation.eq('pooled_cells_before_metric').all()
        or losses.drf_run_id.isna().any() or losses.drf_run_id.nunique() != 1):
        raise ValueError('Rerun DE and losses: raw cells must be pooled by the requested grouping before metrics.')
    if data_path is not None:
        rankings = read_reference_rankings(data_path = data_path)
        if set(losses.drf_run_id) != set(rankings.run_id):
            raise ValueError('Rerun losses after the current DRF reference selection.')


groupings = ['perturbation', 'cell_type', 'condition']
primary_metrics = ['WMSE', 'WR2Delta', 'RMSEDE', 'PearsonDeltaDE']
global_metrics = ['RMSE', 'PearsonDelta']

baseline_labels = {
    'actual': 'scLEMBAS',
    'RF': 'RF',
    'linear': 'Linear',
    'mean': 'Training Mean',
    'ContextMean': 'ContextMean',
    'NoPerturb': 'NoPerturb',
    'PerturbMean': 'PerturbMean',
    'MLP': 'MLP',
    'ConditionLinear': 'Condition Linear',
    'LEMBASbulk': 'Bulk LEMBAS',
}


def comparison_baselines(author, grouping):
    baselines = {
        'perturbation': ['RF', 'linear', 'mean'],
        'cell_type': ['ContextMean', 'NoPerturb'],
        'condition': ['MLP', 'PerturbMean'],
    }[grouping]
    if grouping == 'condition' and author in ['McCauley', 'Kang']:
        baselines.append('ConditionLinear')
    return baselines


def baseline_model_type(baseline):
    if baseline == 'actual':
        return baseline
    if baseline == 'LEMBASbulk':
        return 'LEMBASbulk_baseline'
    return 'psuedobulk_{}_baseline'.format(baseline)


def baseline_prediction_path(data_path, author, fold, baseline):
    return os.path.join(data_path, 'interim', '{}_fold{}_{}baseline_prediction.csv'.format(
        author, fold, baseline))


def save_baseline_prediction(prediction, path):
    """Publish a complete CSV so a restarted notebook can reuse it."""
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with NamedTemporaryFile(dir = os.path.dirname(path), delete = False) as tmp:
        tmp_path = tmp.name
    try:
        prediction.to_csv(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def get_group_col(grouping, cat_col, pert_col):
    return {'perturbation': pert_col, 'cell_type': cat_col, 'condition': 'condition'}[grouping]


def get_group_mask(obs, grouping, pert_col, ctrl_pert, condition_include_control = False):
    """Optionally retain CTRL targets for the bidirectional condition comparison."""
    if grouping == 'perturbation' or (grouping == 'condition' and condition_include_control):
        return pd.Series(True, index = obs.index)
    return obs[pert_col].ne(ctrl_pert)


def get_test_adata(tf_adata, split, grouping, pert_col, ctrl_pert, condition_include_control = False):
    tf_adata_test = tf_adata[split['test_barcodes'], :]
    return tf_adata_test[get_group_mask(tf_adata_test.obs, grouping, pert_col, ctrl_pert,
                                      condition_include_control), :]


def get_saved_predictions(tf_adata_merged, split, grouping, pert_col, ctrl_pert,
                          condition_include_control = False):
    pred_mask = tf_adata_merged.obs['batch'].eq('predicted')
    pred_mask &= tf_adata_merged.obs['condition'].isin(split['test_conds'])
    predictions = tf_adata_merged[pred_mask, :]
    assert set(predictions.obs['condition']) == set(split['test_conds']), (
        'Saved predictions must match the test conditions')
    return predictions[get_group_mask(predictions.obs, grouping, pert_col, ctrl_pert,
                                     condition_include_control), :]


def perturbation_reference_pool(tf_adata_train, test_conds, cat_col, pert_control_grouping):
    if pert_control_grouping == 'all train':
        return tf_adata_train
    if pert_control_grouping == 'test contexts':
        test_cats = {cond.split('^', 1)[0] for cond in test_conds}
        return tf_adata_train[tf_adata_train.obs[cat_col].isin(test_cats), :]
    raise ValueError('Incorrect pert_control_grouping specified')


def get_actual_profiles(tf_adata, split, author, grouping, cat_col, pert_col, ctrl_pert,
                        pert_control_grouping = 'datasetwide', condition_delta_reference = None,
                        condition_include_control = False, delta_reference = None):
    """Pseudobulk observed cells by the requested grouping and align references.

    The target profile is the raw-cell mean within perturbation, cell type or
    condition in this fold. Its reference is one dataset-wide raw-cell mean
    defined using every target label in that group, before metric calculation.
    """
    if delta_reference not in DELTA_CODES:
        raise ValueError('Load delta A–C from the current DRF rankings first.')
    test = get_test_adata(tf_adata, split, grouping, pert_col, ctrl_pert, condition_include_control)
    group_col = get_group_col(grouping, cat_col, pert_col)
    y_actual = pseudobulk_profiles(test, group_col)
    references, audit = {}, []
    for group in y_actual.index:
        target = test.obs.loc[test.obs[group_col].astype(str).eq(str(group))]
        mask = grouped_reference_mask(tf_adata.obs, target, delta_reference,
                                      author, cat_col, pert_col, ctrl_pert)
        references[group] = (tf_adata[mask, :].to_df().astype(float).mean()
                             if mask.any() else pd.Series(np.nan, index = tf_adata.var_names))
        audit.append(dict(group = str(group), n_target = len(target),
            n_conditions = target['condition'].nunique(), n_reference = int(mask.sum()),
            target_conditions = json.dumps(sorted(target['condition'].astype(str).unique())),
            target_cell_types = json.dumps(sorted(target[cat_col].astype(str).unique())),
            target_perturbations = json.dumps(sorted(target[pert_col].astype(str).unique()))))
    y_actual.attrs['group_audit'] = pd.DataFrame(audit)
    y_reference = pd.DataFrame(references).T.reindex(index = y_actual.index, columns = y_actual.columns)
    return y_actual, y_reference


def get_de_path(data_path, author, contrast, pert_control_grouping = 'datasetwide'):
    """Return the native-group DE table for one category-3 contrast."""
    if contrast not in CONTRAST_CODES:
        raise ValueError('Expected contrast A–D from the current DRF rankings.')
    return os.path.join(data_path, 'processed', '{}_actual_de_groups_datasetwide_{}.csv'.format(
        author, contrast))


def get_fold_de(tf_adata, split, fold, author, cat_col, pert_col, ctrl_pert, alpha, rank_by,
                pert_control_grouping = 'datasetwide', de_contrasts = None, condition_include_control = False,
                additional_de_contrasts = None):
    """Quantify DE and full-feature weights for each requested held-out group."""
    return get_fold_condition_de(tf_adata, split, fold, author, cat_col, pert_col, ctrl_pert,
        alpha, rank_by, de_contrasts, condition_include_control, additional_de_contrasts)


def get_fold_condition_de(tf_adata, split, fold, author, cat_col, pert_col, ctrl_pert,
                          alpha, rank_by, de_contrasts, condition_include_control = False,
                          additional_de_contrasts = None):
    """Compute DE separately at each requested grouping, before scoring.

    The historical function name is retained for callers. Each target is the
    union of eligible held-out cells in its requested group, not a table of
    condition-level tests. Distinct contrasts are calculated once per group.
    """
    tf_adata = tf_adata[:, sorted(tf_adata.var_names)]
    rows = []
    additional = [] if additional_de_contrasts is None else (
        [additional_de_contrasts] if isinstance(additional_de_contrasts, dict) else additional_de_contrasts)
    for grouping in groupings:
        test = get_test_adata(tf_adata, split, grouping, pert_col, ctrl_pert, condition_include_control)
        group_col = get_group_col(grouping, cat_col, pert_col)
        contrasts = list(dict.fromkeys([de_contrasts[grouping]] + [x[grouping] for x in additional]))
        for group in sorted(test.obs[group_col].astype(str).unique()):
            target = test.obs.loc[test.obs[group_col].astype(str).eq(group)]
            observed = test[target.index, :].to_df().to_numpy(dtype = float)
            for contrast in contrasts:
                mask = grouped_reference_mask(tf_adata.obs, target, contrast,
                                              author, cat_col, pert_col, ctrl_pert)
                if not mask.any():
                    raise ValueError('Unavailable DE reference: {} | {} | {} | {}'.format(
                        author, grouping, group, contrast))
                reference = tf_adata[mask, :].to_df().to_numpy(dtype = float)
                de = get_de(observed, reference, tf_adata.var_names, alpha, rank_by)
                assert len(de) == tf_adata.n_vars and de.features.is_unique
                rows.append(de.assign(fold = fold, groupby = grouping, group = group,
                    de_contrast = contrast, comparison = '{} vs {}'.format(group, contrast),
                    rank = np.arange(1, len(de) + 1), n_test = len(observed), n_reference = len(reference),
                    n_conditions = target['condition'].nunique(),
                    target_conditions = json.dumps(sorted(target['condition'].astype(str).unique())),
                    target_cell_types = json.dumps(sorted(target[cat_col].astype(str).unique())),
                    target_perturbations = json.dumps(sorted(target[pert_col].astype(str).unique())),
                    weight = get_weighting(de.cliffs_delta), reference_scope = 'datasetwide',
                    scoring_unit = grouping, profile_aggregation = 'pooled_cells_before_metric',
                    reference_schema = REFERENCE_SCHEMA))
    return rows


def load_de_features(data_path, author, feature_names, de_contrast, pert_control_grouping,
                     alpha, rank_by, effect_size, frac_de, effect_direction, min_features,
                     de_contrasts = None, groupings_to_load = None, condition_include_control = False):
    """Align full-feature weights and filter features separately for each test group."""
    if not 0 < frac_de <= 1 or rank_by not in ['effect_size', 'fdr', 'significance']:
        raise ValueError('Incorrect DE rank or fraction specified')
    if effect_direction not in ['both', 'upregulated']:
        raise ValueError('Incorrect DE effect_direction specified')

    feature_names = pd.Index(feature_names)
    feature_weights, de_masks = {}, {}
    if de_contrasts is None:
        de_contrasts = {'perturbation': de_contrast, 'cell_type': 'cell_type_vs_rest', 'condition': de_contrast}
    requested_groups = groupings if groupings_to_load is None else groupings_to_load
    for contrast in dict.fromkeys(de_contrasts[grouping] for grouping in requested_groups):
        path = get_de_path(data_path, author, contrast, pert_control_grouping)
        table = pd.read_csv(path, dtype = {'group': str, 'features': str})
        if contrast in CONTRAST_CODES:
            if ('reference_schema' not in table or not table.reference_schema.eq(REFERENCE_SCHEMA).all()
                or not table.reference_scope.eq('datasetwide').all()
                or not table.scoring_unit.eq(table['groupby']).all()
                or 'profile_aggregation' not in table
                or not table.profile_aggregation.eq('pooled_cells_before_metric').all()):
                raise ValueError('Rerun the DE notebook for the current reference schema: {}'.format(path))
        current_run_id = read_reference_rankings(data_path = data_path).run_id.iloc[0]
        if 'drf_run_id' not in table or not table.drf_run_id.eq(current_run_id).all():
            raise ValueError('Rerun DE after the current DRF selection: {}'.format(path))
        if 'weight' not in table or not table.de_contrast.eq(contrast).all():
            raise ValueError('Rerun the DE notebook for {}'.format(path))
        selected_groups = [grouping for grouping in requested_groups if de_contrasts[grouping] == contrast]
        table = table.loc[table['groupby'].isin(selected_groups)]
        if not set(selected_groups).issubset(set(table['groupby'])):
            raise ValueError('Missing requested DE groupings in {}'.format(path))
        if author == 'Kang' and condition_include_control and 'condition' in selected_groups:
            conditions = table.loc[table['groupby'].eq('condition')]
            for fold, entries in conditions.groupby('fold', sort = False):
                if not {'CTRL', 'STIM'}.issubset(set(entries['group'].str.split('^', n = 1).str[1])):
                    raise ValueError('Rerun 05B: fold {} needs CTRL and STIM condition DE tables'.format(fold))
        for key, de in table.groupby(['fold', 'groupby', 'group'], sort = False):
            assert de.features.is_unique and set(de.features) == set(feature_names), (
                'Mismatched features for {}'.format(key))
            feature_weights[key] = de.set_index('features').loc[feature_names, 'weight']
            de = de.assign(abs_effect = de.cliffs_delta.abs())
            if rank_by == 'effect_size':
                de = de.sort_values(['abs_effect', 'rank'], ascending = [False, True])
            else:
                de = de.sort_values(['MWU_fdr', 'abs_effect', 'rank'], ascending = [True, False, True])

            eligible = de.MWU_fdr.le(alpha) & de.abs_effect.ge(effect_size)
            if effect_direction == 'upregulated':
                eligible &= de.cliffs_delta.gt(0)
            n_requested = int(np.floor(frac_de * len(de)))
            selected = de.loc[eligible, 'features'].iloc[:n_requested]
            if len(selected) >= min_features:
                de_masks[key] = pd.Series(feature_names.isin(selected), index = feature_names)

    return feature_weights, de_masks


def get_loss_scores(fold, grouping, y_actual, y_pred, y_reference, de_features, de_contrast,
                    baseline = 'actual', de_contrasts = None, delta_reference = None):
    """Score one directly pooled profile per held-out group, without later averaging."""
    if not y_actual.index.is_unique or not y_pred.index.is_unique or set(y_pred.index) != set(y_actual.index):
        raise ValueError('Observed and predicted groups must match before scoring.')
    y_pred = y_pred.loc[y_actual.index, y_actual.columns].astype(float)
    y_reference = y_reference.loc[y_actual.index, y_actual.columns].astype(float)
    actual_delta, pred_delta = y_actual - y_reference, y_pred - y_reference
    # Repeated identical means can accumulate floating-point noise.
    same_reference = np.isclose(y_pred, y_reference, rtol = 1e-12, atol = 1e-12).all(axis = 1)
    pred_delta.loc[same_reference, :] = 0.
    weights_by_group, masks_by_group = de_features
    contrast = de_contrast if de_contrasts is None else de_contrasts[grouping]
    scores = pd.DataFrame(index = y_actual.index)
    if grouping == 'perturbation':
        scores['RMSE'], scores['PearsonDelta'] = np.nan, np.nan
        finite = np.isfinite(y_actual).all(axis = 1) & np.isfinite(y_pred).all(axis = 1)
        if finite.any():
            scores.loc[finite, 'RMSE'] = distances.get_rmse(
                y_actual.loc[finite], y_pred.loc[finite], return_mean = False)
        finite &= np.isfinite(y_reference).all(axis = 1)
        if finite.any():
            scores.loc[finite, 'PearsonDelta'] = distances.get_pearson_delta(
                actual_delta.loc[finite], pred_delta.loc[finite], return_mean = False)
    for error_metric, delta_metric, lookup, use_r2 in [
        ('WMSE', 'WR2Delta', weights_by_group, True),
        ('RMSEDE', 'PearsonDeltaDE', masks_by_group, False),
    ]:
        scores[error_metric], scores[delta_metric] = np.nan, np.nan
        found = {g: lookup[(fold, grouping, str(g))] for g in y_actual.index
                 if (fold, grouping, str(g)) in lookup}
        if not found:
            continue
        weights = pd.DataFrame(found).T.loc[:, y_actual.columns].astype(float)
        names = weights.index
        support = weights.to_numpy() > 0
        valid = (np.isfinite(weights).all(axis = 1).to_numpy() & weights.sum(axis = 1).gt(0).to_numpy()
                 & np.all(~support | (np.isfinite(y_actual.loc[names].to_numpy()) &
                                      np.isfinite(y_pred.loc[names].to_numpy())), axis = 1))
        usable = names[valid]
        if len(usable):
            error = distances.get_MSE if use_r2 else distances.get_rmse
            scores.loc[usable, error_metric] = error(y_actual.loc[usable], y_pred.loc[usable],
                feature_weights = weights.loc[usable], return_mean = False)
        valid &= np.all(~support | np.isfinite(y_reference.loc[names].to_numpy()), axis = 1)
        usable = names[valid]
        if len(usable):
            scores.loc[usable, delta_metric] = distances.get_pearson_delta(
                actual_delta.loc[usable], pred_delta.loc[usable], feature_weights = weights.loc[usable],
                return_mean = False, return_r2 = use_r2)
    scores = scores.replace([np.inf, -np.inf], np.nan)
    losses = scores.rename_axis('group').reset_index().melt(id_vars = 'group', var_name = 'metric', value_name = 'loss')
    losses['de_contrast'] = np.where(losses.metric.isin(primary_metrics), contrast, None)
    losses['delta_reference'] = np.where(losses.metric.str.contains('Delta'), delta_reference, 'none')
    losses['loss_type'] = losses.metric + '_' + grouping
    losses = losses.drop(columns = 'metric').assign(fold = fold, groupby = grouping,
        model_type = baseline_model_type(baseline), space = 'feature', remove_type = 'none',
        reference_scope = 'datasetwide', scoring_unit = grouping,
        profile_aggregation = 'pooled_cells_before_metric', reference_schema = REFERENCE_SCHEMA)
    audit = y_actual.attrs.get('group_audit')
    if audit is not None:
        losses = losses.merge(audit, on = 'group', how = 'left', validate = 'many_to_one')
    counts = y_pred.attrs.get('n_cells')
    if counts is not None:
        losses['n_predicted'] = losses['group'].map(counts)
    return losses


def get_fold_means(loss_groups):
    keys = ['loss_type', 'remove_type', 'fold', 'model_type', 'space', 'groupby', 'de_contrast']
    if 'delta_reference' in loss_groups:
        keys.append('delta_reference')
    keys.extend(col for col in ['reference_scope', 'scoring_unit', 'reference_schema',
                                'reference_protocol', 'profile_aggregation', 'drf_run_id'] if col in loss_groups)
    return loss_groups.groupby(keys, sort = False, dropna = False, as_index = False)['loss'].mean()


def load_baseline_profiles(data_path, author, fold, baseline, tf_adata, test, grouping, cat_col, pert_col,
                           condition_first = False):
    """Read saved predictions and pool them directly by the requested label."""
    if condition_first:
        raise ValueError('Condition-first reporting is obsolete; use the requested grouping.')
    path = baseline_prediction_path(data_path, author, fold, baseline)
    prediction = pd.read_csv(path, index_col = 0, float_precision = 'round_trip')
    features = pd.Index(tf_adata.var_names)
    if baseline in ['RF', 'ContextMean', 'NoPerturb', 'MLP', 'PerturbMean', 'ConditionLinear']:
        if not prediction.index.is_unique or not test.obs_names.isin(prediction.index).all():
            raise ValueError('Baseline predictions do not match the held-out barcodes in {}'.format(path))
        cells = prediction.loc[test.obs_names, features].astype(float)
    else:
        if features.isin(prediction.index).all():
            profiles = prediction.loc[features].T.copy()
        elif features.isin(prediction.columns).all():
            profiles = prediction.loc[:, features].copy()
        else:
            raise ValueError('Unrecognized saved prediction layout: {}'.format(path))
        if baseline == 'mean':
            if len(profiles) != 1:
                raise ValueError('Expected one training-mean profile.')
            cells = pd.DataFrame(np.broadcast_to(profiles.iloc[0].to_numpy(dtype = float),
                                 (test.n_obs, len(features))), index = test.obs_names, columns = features)
        else:
            aliases = {'perturbation_control': 'CTRL'}
            if author == 'Kang':
                aliases['IFNB1'] = 'STIM'
            profiles.index = pd.Index([aliases.get(str(x), str(x)) for x in profiles.index])
            labels = test.obs[pert_col].astype(str)
            if not profiles.index.is_unique or not labels.isin(profiles.index).all():
                raise ValueError('Missing or duplicated perturbation predictions in {}'.format(path))
            cells = profiles.loc[labels, features].set_axis(test.obs_names).astype(float)
    labels = test.obs[get_group_col(grouping, cat_col, pert_col)].astype(str).rename('group')
    means = cells.groupby(labels, observed = True, sort = True).mean()
    complete = pd.DataFrame(np.isfinite(cells), index = cells.index,
                            columns = features).groupby(labels, sort = True).all()
    means = means.where(complete)
    means.attrs['n_cells'] = labels.value_counts().to_dict()
    return means


def align_perturbation_profiles(prediction, test, pert_col):
    """Repeat a context-agnostic prediction for every target condition."""
    labels = test.obs[['condition', pert_col]].drop_duplicates().set_index('condition')[pert_col]
    labels = labels.sort_index()
    if not labels.isin(prediction.index).all():
        raise ValueError('Missing perturbation predictions for held-out conditions.')
    return prediction.loc[labels].set_axis(labels.index)


def fit_li_mlp(x_source, perturbation_codes, y_perturbed, targets, seed, progress_desc = 'MLP', return_details = False):
    """Fit a pooled fold MLP and return one pseudobulk per held-out group.

    Each training pair has a row in `perturbation_codes`. The target mapping
    provides training source profiles and a one-hot target state per test group.
    Kang source profiles may be CTRL or STIM according to the prediction direction.
    """
    import torch
    from torch import nn
    from tqdm.auto import tqdm

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    min_epochs = 30
    max_epochs = 600
    plateau_window = 10
    min_recent_relative_improvement = 0.005
    min_reference_relative_improvement = 0.001

    def block(input_dim, output_dim):
        return nn.Sequential(nn.Linear(input_dim, 128, device = 'cpu'), nn.ReLU(),
                             nn.Linear(128, output_dim, device = 'cpu'))

    with torch.random.fork_rng(devices = []):
        # Use the same seeded CPU initialization before moving to the training device.
        torch.default_generator.manual_seed(seed)
        n_features = x_source.shape[1]
        ctrl_net = block(n_features, 128)
        condition_net = block(perturbation_codes.shape[1], 128)
        output_net = block(128, n_features)
        model = nn.ModuleList([ctrl_net, condition_net, output_net]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
        loss_fn = nn.MSELoss()
        x = torch.as_tensor(x_source, dtype = torch.float32, device = device)
        y = torch.as_tensor(y_perturbed, dtype = torch.float32, device = device)
        pert = torch.as_tensor(perturbation_codes, dtype = torch.float32, device = device)

        model.train()
        best_mses = []
        best_mse = np.inf
        with tqdm(total = max_epochs, desc = '{} | {}'.format(progress_desc, device), unit = 'epoch') as progress:
            for completed_epochs in range(max_epochs):
                optimizer.zero_grad()
                pred = output_net(ctrl_net(x) + condition_net(pert))
                loss = loss_fn(pred, y)
                mse = loss.detach().item()
                if not np.isfinite(mse):
                    raise FloatingPointError('{} produced non-finite training MSE at epoch {}'.format(
                        progress_desc, completed_epochs))
                best_mse = min(best_mse, mse)
                best_mses.append(best_mse)

                # Check the current weights before taking another optimizer step.
                if completed_epochs >= min_epochs:
                    previous_best = best_mses[completed_epochs - plateau_window]
                    reference_best = best_mses[min_epochs]
                    required_improvement = max(min_recent_relative_improvement * previous_best,
                                               min_reference_relative_improvement * reference_best)
                    if previous_best == 0 or previous_best - best_mse < required_improvement:
                        progress.total = completed_epochs
                        progress.refresh()
                        break

                loss.backward()
                optimizer.step()
                progress.update(1)

        model.eval()
        predictions = {}
        cell_predictions = {}
        with torch.no_grad():
            for test_group, (target_source, target_code) in targets.items():
                target = torch.as_tensor(target_source, dtype = torch.float32, device = device)
                code = torch.as_tensor(target_code, dtype = torch.float32, device = device).reshape(1, -1)
                cells = output_net(ctrl_net(target) + condition_net(code))
                predictions[test_group] = cells.mean(dim = 0).cpu().numpy()
                if return_details:
                    cell_predictions[test_group] = cells.cpu().numpy()
        if return_details:
            return predictions, dict(cell_predictions=cell_predictions, mean_predictions=predictions,
                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                seed=int(seed), n_codes=perturbation_codes.shape[1], training_mses=best_mses,
                n_parameters=sum(p.numel() for p in model.parameters()))
        return predictions


def fit_li_baseline_predictions(tf_adata, split, author, fold, cat_col, pert_col, ctrl_pert,
                                 baselines, seed = 888, condition_include_control = False, single_cell_output_path = None):
    """Return fold predictions stored in the existing target-barcode row format.

    With CTRL targets enabled for Kang, PerturbMean subtracts the transferred
    STIM-minus-CTRL effect from training STIM profiles. The pooled MLP is trained
    in both directions using a one-hot target-state code. Context-only baselines
    retain the original STIM target set.
    """
    train = tf_adata[split['train_barcodes'], :]
    if condition_include_control and author != 'Kang':
        raise ValueError('Reverse condition predictions are implemented for Kang')
    test = get_test_adata(tf_adata, split, 'condition', pert_col, ctrl_pert, condition_include_control)
    train_obs, test_obs = train.obs, test.obs
    train_values = train.to_df().astype(float)
    ctrl_mask = train_obs[pert_col].eq(ctrl_pert)
    ctrl = train_values.loc[ctrl_mask]
    ctrl_means = ctrl.groupby(train_obs[cat_col], observed = True).mean()

    predictions = {baseline: pd.DataFrame(np.nan, index = test.obs_names, columns = tf_adata.var_names)
                   for baseline in baselines}
    if not len(test_obs):
        return predictions

    if 'ContextMean' in baselines:
        means = train_values.groupby(train_obs[cat_col], observed = True).mean()
        predictions['ContextMean'].loc[:, :] = means.reindex(test_obs[cat_col]).to_numpy()
    if 'NoPerturb' in baselines:
        predictions['NoPerturb'].loc[:, :] = ctrl_means.reindex(test_obs[cat_col]).to_numpy()
    if 'ConditionLinear' in baselines:
        inputs = [cat_col, pert_col]
        X_train = pd.get_dummies(train_obs[inputs].astype(str))
        supported = test_obs[cat_col].isin(train_obs[cat_col]) & test_obs[pert_col].isin(train_obs[pert_col])
        if supported.any():
            X_test = pd.get_dummies(test_obs.loc[supported, inputs].astype(str)).reindex(
                columns = X_train.columns, fill_value = False)
            linear_mod = LinearRegression().fit(X_train, train_values)
            predictions['ConditionLinear'].loc[supported, :] = linear_mod.predict(X_test)

    if 'MLP' in baselines or 'PerturbMean' in baselines:
        bidirectional = author == 'Kang' and condition_include_control
        eligible = train_obs[pert_col].notna() & ~ctrl_mask & train_obs[cat_col].isin(ctrl_means.index)
        training_groups = train_values.loc[eligible].groupby(
            [train_obs[cat_col], train_obs[pert_col]], observed = True, sort = False)
        perturbations = train_obs.loc[eligible, pert_col].unique()
        test_groups = {label: label.split('^', 1) for label in test_obs['condition'].unique()}

        if 'PerturbMean' in baselines:
            condition_means = training_groups.mean()
            contexts = condition_means.index.get_level_values(cat_col)
            effects = condition_means - ctrl_means.reindex(contexts).to_numpy()
            if bidirectional:
                stimulated_means = train_values.loc[train_obs[pert_col].eq('STIM')].groupby(
                    train_obs[cat_col], observed = True).mean()
            for test_group, (context, perturbation) in test_groups.items():
                reverse = bidirectional and perturbation == ctrl_pert
                source_means = stimulated_means if reverse else ctrl_means
                effect_perturbation = 'STIM' if reverse else perturbation
                if context not in source_means.index or effect_perturbation not in perturbations:
                    continue
                other_effects = effects.xs(effect_perturbation, level = pert_col).drop(index = context, errors = 'ignore')
                if len(other_effects):
                    predictions['PerturbMean'].loc[test_obs['condition'].eq(test_group), :] = (
                        source_means.loc[context] + (-1 if reverse else 1) * other_effects.mean(axis = 0)).to_numpy()

        if 'MLP' in baselines:
            controls = {context: values.to_numpy() for context, values in
                        ctrl.groupby(train_obs[cat_col], observed = True, sort = False)}
            codes = dict(zip(perturbations, np.eye(len(perturbations), dtype = np.float32)))
            if bidirectional:
                states = [ctrl_pert, 'STIM']
                codes = dict(zip(states, np.eye(len(states), dtype = np.float32)))
                stimulated = {context: values.to_numpy() for context, values in
                              train_values.loc[train_obs[pert_col].eq('STIM')].groupby(
                                  train_obs[cat_col], observed = True, sort = False)}
                targets = {}
                for label, (context, perturbation) in test_groups.items():
                    sources = stimulated if perturbation == ctrl_pert else controls
                    if context in sources and perturbation in codes:
                        targets[label] = (sources[context], codes[perturbation])
            else:
                targets = {label: (controls[context], codes[perturbation])
                           for label, (context, perturbation) in test_groups.items()
                           if context in controls and perturbation in codes}
            if targets and len(perturbations):
                rng = np.random.default_rng(seed + fold)
                x_batches, y_batches, perturbation_batches = [], [], []
                for (context, perturbation), group in training_groups:
                    source_ctrl = controls[context]
                    source_pert = group.to_numpy()
                    n_samples = min(len(source_ctrl), len(source_pert))
                    sampled_ctrl = source_ctrl[rng.choice(len(source_ctrl), size = n_samples, replace = True)]
                    sampled_pert = source_pert[rng.choice(len(source_pert), size = n_samples, replace = True)]
                    x_batches.append(sampled_ctrl)
                    y_batches.append(sampled_pert)
                    perturbation_batches.append(np.broadcast_to(codes[perturbation], (n_samples, len(codes))))
                    if bidirectional:
                        x_batches.append(sampled_pert)
                        y_batches.append(sampled_ctrl)
                        perturbation_batches.append(np.broadcast_to(codes[ctrl_pert], (n_samples, len(codes))))

                mlp_profiles = fit_li_mlp(
                    np.concatenate(x_batches), np.concatenate(perturbation_batches), np.concatenate(y_batches),
                    targets, int(rng.integers(2**31)), progress_desc = 'Fold {} | MLP | pooled'.format(fold),
                    return_details = single_cell_output_path is not None)
                if single_cell_output_path is not None:
                    mlp_profiles, cell_details = mlp_profiles
                    save_mlp_single_cell_predictions(single_cell_output_path, cell_details,
                                                     tf_adata, split, author, fold)
                for test_group, profile in mlp_profiles.items():
                    predictions['MLP'].loc[test_obs['condition'].eq(test_group), :] = profile

    for baseline, prediction in predictions.items():
        if baseline in ['ContextMean', 'NoPerturb']:
            prediction = prediction.loc[test_obs[pert_col].ne(ctrl_pert)].copy()
            predictions[baseline] = prediction
        missing = test_obs.loc[prediction.index[prediction.isna().all(axis = 1)], 'condition'].unique()
        if len(missing):
            print('Fold {} | {} | no training reference for {}'.format(fold, baseline, ', '.join(missing)))

    return predictions


def build_supplementary_tables(comparisons, authors=('McCauley', 'Kang'),
                               loss_source='pertestgroup', test_type='one-sided',
                               fdr_alpha=.10, selection_path=None, data_path=None):
    """Tabulate the same baseline comparisons under three reference schemes.

    Parameters
    ----------
    comparisons : pandas.DataFrame
        Primary-metric statistics exported by 02 for all requested schemes.
        Cohen's d is paired and unmodified; `d_gain` is positive when scLEMBAS
        is better for either error or correlation/determination metrics.
    authors : sequence of str
        Datasets to include, in display order.
    loss_source, test_type : str
        Existing aggregation and paired-test settings used by 02.
    fdr_alpha : float
        BH-adjusted p-value cutoff used to count significant comparisons.
    selection_path : str or pathlib.Path, optional
        Explicit DRF rankings CSV; otherwise use data_path/processed/.
    data_path : str or pathlib.Path, optional
        Root data directory when selection_path is omitted.

    Returns
    -------
    overview, details : pandas.DataFrame
        Grouping-level win/effect summaries and metric-by-baseline statistics.
        Repeated schemes with identical pairs remain labelled and are flagged
        by `same_pair_as`; they are not independent evaluations.
    """
    if not 0 < fdr_alpha < 1 or test_type not in ['one-sided', 'two-sided']:
        raise ValueError('Invalid FDR threshold or paired-test setting.')
    if loss_source not in ['pertestgroup', 'mean']:
        raise ValueError('Invalid loss aggregation.')
    required = {'dataset', 'grouping', 'reference_protocol', 'metric', 'model_type_2',
                'cohen_d', 'd_gain', 'bh_fdr', 'n_pairs', 'n_test_groups',
                'delta_reference', 'de_contrast', 'test_type', 'loss_source'}
    if not required.issubset(comparisons):
        raise ValueError('Rerun the updated 02 notebooks; missing columns: {}'.format(
            sorted(required - set(comparisons))))
    incoming = comparisons.copy()
    if not set(incoming.dataset).issubset(set(authors)):
        raise ValueError('Unexpected dataset in sensitivity statistics.')
    if not set(incoming.reference_protocol).issubset(set(PROTOCOL_VARIANTS)):
        raise ValueError('Expected main, switched and runner-up statistics from the updated 02.')
    if not incoming.metric.isin(primary_metrics).all() or not incoming.grouping.isin(GROUPINGS).all():
        raise ValueError('The supplementary table uses the four primary metrics and three groupings.')
    if not incoming.test_type.eq(test_type).all() or not incoming.loss_source.eq(loss_source).all():
        raise ValueError('The datasets use different aggregation or test settings.')

    metadata = reference_protocol_metadata(selection_path, data_path=data_path)
    if 'drf_run_id' not in incoming or not incoming.drf_run_id.isin(set(metadata.drf_run_id)).all():
        raise ValueError('Regenerate 02 statistics after the current DRF notebook run.')
    keys = ['dataset', 'grouping', 'reference_protocol', 'metric', 'model_type_2']
    rows = []
    for author in authors:
        for grouping in GROUPINGS:
            for variant in PROTOCOL_VARIANTS:
                for metric in primary_metrics:
                    for baseline in comparison_baselines(author, grouping):
                        rows.append(dict(dataset=author, grouping=grouping, reference_protocol=variant,
                            metric=metric, model_type_2='psuedobulk_{}_baseline'.format(baseline),
                            baseline=baseline_labels[baseline]))
    grid = pd.DataFrame(rows).merge(metadata, on=['grouping','reference_protocol'],
                                    validate='many_to_one', sort=False)
    if incoming.duplicated(keys).any():
        raise ValueError('Duplicate metric/baseline/protocol statistics.')
    known = pd.MultiIndex.from_frame(grid[keys])
    if not pd.MultiIndex.from_frame(incoming[keys]).isin(known).all():
        raise ValueError('Unexpected baselines: bulk LEMBAS/CPA do not belong in this table.')
    reported = incoming[keys + ['delta_reference','de_contrast']].merge(
        grid[keys + ['delta_reference','de_contrast']], on=keys,
        suffixes=('_reported','_expected'), validate='one_to_one')
    for column in ['delta_reference','de_contrast']:
        if not reported[column+'_reported'].eq(reported[column+'_expected']).all():
            raise ValueError('Scores use a different {} than the current DRF rankings CSV.'.format(column))
    numerical = ['cohen_d','d_gain','bh_fdr','n_pairs','n_test_groups']
    details = grid.merge(incoming[keys+numerical], on=keys, how='left', validate='one_to_one', sort=False)
    details[['n_pairs','n_test_groups']] = details[['n_pairs','n_test_groups']].fillna(0).astype(int)
    details['defined'] = np.isfinite(details.bh_fdr) & details.n_pairs.gt(0)
    if not details.loc[details.defined, 'bh_fdr'].between(0,1).all():
        raise ValueError('BH-adjusted p-values must lie between zero and one.')
    details['fdr_win'] = details.defined & details.bh_fdr.le(fdr_alpha) & details.d_gain.gt(0)
    details['fdr_loss'] = details.defined & details.bh_fdr.le(fdr_alpha) & details.d_gain.lt(0)
    details['direction'] = np.select(
        [details.d_gain.gt(0), details.d_gain.lt(0), details.d_gain.eq(0)],
        ['scLEMBAS','baseline','tie'], default='undefined')
    details['comparison_status'] = np.where(details.defined, 'scored', 'undefined_or_unavailable')
    details['test_type'], details['loss_source'], details['fdr_alpha'] = test_type, loss_source, fdr_alpha
    details['fdr_family'] = 'within_metric_grouping_and_protocol'

    # An identical pair under two scheme labels must give identical statistics.
    identity = ['dataset','grouping','pair','metric','model_type_2']
    repeated = details.loc[details.duplicated(identity,keep=False)]
    for _, block in repeated.groupby(identity,sort=False):
        for column in numerical:
            values = block[column].to_numpy(dtype=float)
            if not np.allclose(values,values[0],rtol=1e-10,atol=1e-12,equal_nan=True):
                raise ValueError('Same pair produced different statistics; rerun matching loss/02 notebooks.')

    summary_keys = ['dataset','grouping','reference_protocol','pair','delta_reference','de_contrast',
                    'drf_rank','drf_vote_share','drf_rank_ties','same_pair_as','drf_run_id']
    overview = details.groupby(summary_keys,sort=False,dropna=False).agg(
        n_expected_comparisons=('metric','size'), n_defined_comparisons=('defined','sum'),
        fdr_wins=('fdr_win','sum'), fdr_losses=('fdr_loss','sum'),
        median_d_gain=('d_gain','median'), min_n_pairs=('n_pairs','min'), max_n_pairs=('n_pairs','max')).reset_index()
    pair_counts = metadata.groupby('grouping').pair.nunique()
    overview['n_distinct_pairs'] = overview.grouping.map(pair_counts)
    overview['FDR wins / defined'] = overview.fdr_wins.astype(str) + '/' + overview.n_defined_comparisons.astype(str)
    overview['test_type'], overview['loss_source'], overview['fdr_alpha'] = test_type, loss_source, fdr_alpha
    return overview, details



def pseudobulk_profiles(adata, group_col):
    """Average raw feature values within the requested observation label.

    Parameters
    ----------
    adata : anndata.AnnData
        Cells and aligned feature values to pool. Labels are read from `obs`.
    group_col : str
        Observation column defining the pseudobulk groups.

    Returns
    -------
    profiles : pandas.DataFrame
        One row per group and one column per feature. A nonfinite input keeps
        the corresponding group/feature undefined rather than dropping cells.
    """
    values = adata.to_df().astype(float)
    labels = adata.obs[group_col].astype(str).rename('group')
    profiles = values.groupby(labels, observed = True, sort = True).mean()
    complete = pd.DataFrame(np.isfinite(values), index = values.index,
                            columns = values.columns).groupby(labels, sort = True).all()
    profiles = profiles.where(complete)
    profiles.attrs['n_cells'] = labels.value_counts().to_dict()
    return profiles


def grouped_reference_mask(obs, target_obs, code, author, cat_col, pert_col, ctrl_pert):
    """Identify a dataset-wide comparison for one directly pooled target group.

    All cell types, perturbations and complete conditions represented in the
    target enter the population definition. Every target condition is excluded.
    Kang reverses the source arm for CTRL targets; its across-type remaining-arm
    analogue uses the target arm, since a third perturbation is absent.
    """
    contexts = set(target_obs[cat_col].astype(str))
    targets = set(target_obs[pert_col].astype(str))
    conditions = set(target_obs['condition'].astype(str))
    within = obs[cat_col].astype(str).isin(contexts)
    states = obs[pert_col].astype(str)
    source = 'STIM' if author == 'Kang' and targets == {str(ctrl_pert)} else str(ctrl_pert)
    if author == 'Kang':
        if len(targets) != 1:
            raise ValueError('A Kang evaluation group must have one prediction direction.')
        rest = targets
    else:
        rest = set(states.dropna()) - {source} - targets
    if code in ['delta_A', 'contrast_C']:
        mask = ~within & states.eq(source)
    elif code in ['delta_B', 'contrast_D']:
        mask = ~within & states.isin(rest)
    elif code == 'delta_C':
        mask = ~within & states.isin(rest | {source})
    elif code == 'contrast_A':
        mask = within & states.eq(source)
    elif code == 'contrast_B':
        mask = within & states.isin(rest)
    else:
        raise ValueError('Unknown reference population: {}'.format(code))
    mask &= obs[cat_col].notna() & obs[pert_col].notna()
    mask &= ~obs['condition'].astype(str).isin(conditions)
    return mask


def reference_comparison_fingerprint(data_path, author):
    """Identify the observed data, saved predictions and splits used in the sweep."""
    import hashlib
    from notebook_utils import get_split

    root = Path(data_path)
    observed = 'McCauley_consensus_tf_activity.h5ad' if author == 'McCauley' else 'Kang_tf_activity.h5ad'
    paths = [root / 'processed' / observed,
             root / 'processed' / (author + '_scLEMBAS_model_predictions.pickle')]
    models = ['RF', 'linear', 'mean', 'ContextMean', 'NoPerturb', 'MLP', 'PerturbMean', 'ConditionLinear']
    paths.extend(root / 'interim' / '{}_fold{}_{}baseline_prediction.csv'.format(author, fold, model)
                 for fold in range(5) for model in models)
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError('Saved prediction inputs are missing; the ranked table does not fit models.')
    signature = dict(files=[dict(path = str(path), size = path.stat().st_size,
                                mtime_ns = path.stat().st_mtime_ns) for path in paths],
                     splits = {fold: get_split(fold, author, data_path = str(root)) for fold in range(5)})
    return hashlib.sha256(json.dumps(signature, sort_keys = True, default = str).encode()).hexdigest()


def load_reference_pair_statistics(data_path, authors = ('McCauley', 'Kang'),
                                   loss_source = 'pertestgroup', test_type = 'one-sided', fdr_alpha = .10):
    """Read the current clean-run comparisons for the pairs ranked 1–4.

    The final DRF notebook computes these records directly from saved predictions
    after selection. Read them only when selection identifiers, input fingerprints, settings
    and every rank-one comparison agree with the current 02 exports. No metric
    or test is recomputed here. A compact copy is retained under data_path.
    """
    root = Path(data_path) / 'processed'
    rankings = read_reference_rankings(data_path = data_path)
    cache = root / 'pseudobulk_reference_pair_statistics.csv'
    sources = [cache]
    columns = ['author', 'grouping', 'reference', 'contrast', 'pair', 'metric', 'baseline',
        'source_id', 'n_pairs', 'mean_gain', 'd_gain', 'bh_fdr', 'test_type', 'loss_source',
        'fdr_alpha', 'direct_grouping_check', 'profile_aggregation', 'de_alpha', 'de_effect_size',
        'de_effect_direction', 'de_rank_by', 'de_frac', 'de_min_features', 'run_complete',
        'selection_run_id', 'generation_mode']
    expected = dict(test_type = test_type, loss_source = loss_source, fdr_alpha = fdr_alpha,
        profile_aggregation = 'pooled_cells_before_metric', de_alpha = .05, de_effect_size = .15,
        de_effect_direction = 'both', de_rank_by = 'effect_size', de_frac = .20, de_min_features = 10)
    fingerprints = {author: reference_comparison_fingerprint(data_path, author) for author in authors}
    errors = []
    for path in sources:
        if not path.is_file():
            continue
        try:
            header = pd.read_csv(path, nrows = 0).columns
            if not set(columns).issubset(header):
                raise ValueError('Missing saved model-comparison columns.')
            wanted = columns + (['record_type'] if 'record_type' in header else [])
            parts = []
            for part in pd.read_csv(path, usecols = wanted, chunksize = 50000, float_precision = 'round_trip'):
                if 'record_type' in part:
                    part = part.loc[part.record_type.eq('model_comparison')]
                part = part.loc[part.author.isin(authors) & part.metric.isin(primary_metrics)]
                if len(part):
                    parts.append(part[columns])
            if not parts:
                raise ValueError('No model-comparison records are available.')
            table = pd.concat(parts, ignore_index = True)
            if (not table.selection_run_id.eq(rankings.selection_run_id.iloc[0]).all()
                or not table.generation_mode.eq('clean_final_six').all()):
                raise ValueError('Run the final DRF notebook through its fresh comparison cell.')
            if set(table.author) != set(authors):
                raise ValueError('The model-comparison records do not cover all requested datasets.')
            for column in ['run_complete', 'direct_grouping_check']:
                if not table[column].astype(str).str.lower().eq('true').all():
                    raise ValueError('Incomplete or incorrectly grouped saved comparisons.')
            for column, value in expected.items():
                if not table[column].eq(value).all():
                    raise ValueError('Saved comparisons use different {} settings.'.format(column))
            if not table.source_id.eq(table.author.map(fingerprints)).all():
                raise ValueError('Observed data, prediction files or CV splits changed since the comparison sweep.')
            labels = {label: baseline_model_type(key) for key, label in baseline_labels.items()}
            table['model_type_2'] = table.baseline.map(labels)
            keys = ['author', 'grouping', 'reference', 'contrast', 'metric', 'model_type_2']
            if table.duplicated(keys).any() or table.model_type_2.isna().any():
                raise ValueError('Duplicate or unknown baseline comparisons.')
            main_pairs = rankings.loc[rankings.is_main].set_index('grouping').pair
            main = table.loc[table.pair.eq(table.grouping.map(main_pairs))]
            for author in authors:
                current_path = root / '{}_psuedobulk_comparison_stats_primary_{}_{}.csv'.format(
                    author, loss_source, test_type)
                if not current_path.is_file():
                    raise FileNotFoundError('Run both datasets\' 02 notebooks first: {}'.format(current_path))
                current = pd.read_csv(current_path)
                if ('drf_run_id' not in current or not current.drf_run_id.isin(set(rankings.run_id)).all()
                    or 'reference_schema' not in current or not current.reference_schema.eq(REFERENCE_SCHEMA).all()
                    or 'profile_aggregation' not in current
                    or not current.profile_aggregation.eq('pooled_cells_before_metric').all()):
                    raise ValueError('The {} primary 02 export is stale.'.format(author))
                for column, value in [('test_type', test_type), ('loss_source', loss_source), ('fdr_alpha', fdr_alpha)]:
                    if column not in current or not current[column].eq(value).all():
                        raise ValueError('The {} primary 02 export uses different {} settings.'.format(author, column))
                current = current.loc[current.metric.isin(primary_metrics)].copy()
                chosen = main.loc[main.author.eq(author)]
                join = ['grouping', 'metric', 'model_type_2']
                matched = chosen.merge(current, on = join, how = 'outer', indicator = True,
                                       suffixes = ('_sweep', '_current'), validate = 'one_to_one')
                if not matched['_merge'].eq('both').all():
                    raise ValueError('Rank-one comparison grids differ for {}.'.format(author))
                for column in ['n_pairs', 'd_gain', 'bh_fdr']:
                    if not np.allclose(matched[column + '_sweep'], matched[column + '_current'],
                                       rtol = 1e-8, atol = 1e-10, equal_nan = True):
                        raise ValueError('Rank-one {} differs from the current {} 02 export.'.format(column, author))
            if path != cache:
                temporary = cache.with_suffix('.tmp.csv')
                table.to_csv(temporary, index = False)
                temporary.replace(cache)
            return table
        except ValueError as error:
            errors.append('{}: {}'.format(path.name, error))
    raise ValueError('No matching complete reference-pair comparisons were found. ' + ' | '.join(errors)
                     + ' Run the final cells of pseudobulk_DRF_reference_selection.ipynb to regenerate ranked comparisons from predictions.')


def write_ranked_reference_sensitivity(data_path, authors = ('McCauley', 'Kang'),
                                      loss_source = 'pertestgroup', test_type = 'one-sided', fdr_alpha = .10):
    """Export wins for DRF ranks 1–4, retaining ties, and totals across ranks 2–4.

    Possible comparisons include all four primary metrics and the baselines
    belonging to the grouping. Undefined comparisons stay in the denominator.
    A significant win requires BH FDR at the cutoff and positive gain; a
    direction win requires positive gain regardless of FDR. Bulk LEMBAS and
    CPA are excluded. Totals add descriptive counts, not independent tests.
    """
    rankings = read_reference_rankings(data_path = data_path)
    selected = rankings.loc[rankings.rank_eligible & rankings['rank'].between(1, 4)].copy()
    for grouping in GROUPINGS:
        block = selected.loc[selected.grouping.eq(grouping)]
        if len(block) < 4 or len(block.loc[block['rank'].eq(1)]) != 1:
            raise ValueError('Expected a unique main pair and ranks through 4 for {}'.format(grouping))
    selected['rank'] = selected['rank'].astype(int)
    scores = load_reference_pair_statistics(data_path, authors, loss_source, test_type, fdr_alpha)
    expected = []
    for row in selected.itertuples():
        for author in authors:
            for metric in primary_metrics:
                for model in comparison_baselines(author, row.grouping):
                    expected.append(dict(dataset = author, grouping = row.grouping, rank = row.rank,
                        pair = row.pair, delta_reference = row.delta_reference, de_contrast = row.de_contrast,
                        drf_vote_share = row.vote_share, drf_run_id = row.run_id, metric = metric,
                        model_type_2 = baseline_model_type(model), baseline = baseline_labels[model]))
    grid = pd.DataFrame(expected)
    scores = scores.rename(columns = {'author': 'dataset'}).drop(columns = 'baseline')
    keys = ['dataset', 'grouping', 'pair', 'metric', 'model_type_2']
    details = grid.merge(scores[keys + ['n_pairs', 'mean_gain', 'd_gain', 'bh_fdr', 'source_id']],
                         on = keys, how = 'left', validate = 'one_to_one')
    # A missing comparison row is different from a recorded undefined metric.
    if details.source_id.isna().any():
        raise ValueError('The completed sweep is missing one or more selected rank/metric/baseline rows.')
    details['direction_win'] = details.n_pairs.gt(0) & details.mean_gain.gt(0)
    details['fdr_win'] = details.direction_win & details.bh_fdr.le(fdr_alpha)
    details['defined'] = details.n_pairs.gt(0) & np.isfinite(details.bh_fdr)
    details['test_type'], details['loss_source'], details['fdr_alpha'] = test_type, loss_source, fdr_alpha
    keys = ['dataset', 'grouping', 'rank', 'pair']
    summary = details.groupby(keys, sort = False, as_index = False).agg(
        significant_wins = ('fdr_win', 'sum'), direction_wins = ('direction_win', 'sum'),
        possible_wins = ('metric', 'size'), n_defined = ('defined', 'sum'))
    if len(authors) > 1:
        combined = summary.groupby(['grouping', 'rank', 'pair'], sort = False, as_index = False)[
            ['significant_wins', 'direction_wins', 'possible_wins', 'n_defined']].sum().assign(dataset = 'Combined')
        summary = pd.concat([summary, combined], ignore_index = True)
    totals = summary.loc[summary['rank'].between(2, 4)].groupby(
        ['dataset', 'grouping'], sort = False, as_index = False)[
        ['significant_wins', 'direction_wins', 'possible_wins', 'n_defined']].sum()
    totals['rank'], totals['pair'] = '2–4 total', 'Ranks 2–4 combined'
    summary['rank'] = summary['rank'].astype(str)
    summary = pd.concat([summary, totals], ignore_index = True)
    for count, label in [('significant_wins', 'Significant wins / possible'),
                          ('direction_wins', 'Direction wins / possible'), ('n_defined', 'Scored / possible')]:
        summary[label] = summary[count].astype(int).astype(str) + '/' + summary.possible_wins.astype(int).astype(str)
    summary['_group'] = summary.grouping.map({name: i for i, name in enumerate(GROUPINGS)})
    summary['_dataset'] = summary.dataset.map({name: i for i, name in enumerate(list(authors) + ['Combined'])})
    summary['_rank'] = summary['rank'].map({'1': 1, '2': 2, '3': 3, '4': 4, '2–4 total': 5})
    summary = summary.sort_values(['_group', '_rank', '_dataset']).drop(columns = ['_group', '_dataset', '_rank'])
    summary['test_type'], summary['loss_source'], summary['fdr_alpha'] = test_type, loss_source, fdr_alpha
    for table in [summary, details]:
        table['selection_run_id'] = rankings.selection_run_id.iloc[0]
        table['drf_run_id'] = rankings.run_id.iloc[0]
    output = Path(data_path) / 'processed'
    for table, suffix in [(summary, ''), (details, '_details')]:
        path = output / ('pseudobulk_reference_sensitivity_supplementary_table' + suffix + '.csv')
        temporary = path.with_suffix('.tmp.csv')
        table.to_csv(temporary, index = False)
        temporary.replace(path)
        print('Wrote {}'.format(path))
    return summary, details


def write_combined_reference_sensitivity(data_path, loss_source = 'pertestgroup',
                                          test_type = 'one-sided', fdr_alpha = .10):
    """Export ranks 1–4 after both primary 02 exports are available."""
    for author in ['McCauley', 'Kang']:
        path = Path(data_path) / 'processed' / '{}_psuedobulk_comparison_stats_primary_{}_{}.csv'.format(
            author, loss_source, test_type)
        if not path.is_file():
            print('Run both 02 notebooks, then the summary notebook, to export DRF ranks 1–4.')
            return
    return write_ranked_reference_sensitivity(data_path, loss_source = loss_source,
        test_type = test_type, fdr_alpha = fdr_alpha)

MLP_CELL_SCHEMA = 'li_mlp_single_cell_v1'


def mlp_single_cell_prediction_path(data_path, author, fold):
    return str(Path(data_path)/'interim'/f'{author}_fold{fold}_MLPbaseline_single_cell.npz')


def _mlp_training_signature(data, split, features):
    import hashlib
    values = data[split['train_barcodes'],features].to_df().to_numpy(dtype=np.float64)
    labels = data.obs.loc[split['train_barcodes'],'condition'].astype(str).tolist()
    digest = hashlib.sha256(np.ascontiguousarray(values).tobytes())
    digest.update(json.dumps(dict(train=split['train_barcodes'],test=split['test_barcodes'],
                                  features=list(features),labels=labels),sort_keys=True).encode())
    return digest.hexdigest()


def save_mlp_single_cell_predictions(path, details, data, split, author, fold):
    import hashlib
    import torch
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    conditions = sorted(details['cell_predictions'])
    if set(conditions) != set(split['test_conds']):
        raise ValueError('Single-cell MLP artifacts must cover all held-out conditions; enable both Kang arms.')
    arrays = dict(feature_names=np.asarray(data.var_names,dtype=str),conditions=np.asarray(conditions,dtype=str))
    for i,condition in enumerate(conditions):
        values = details['cell_predictions'][condition]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite single-cell MLP predictions.')
        context,state = condition.split('^',1)
        source = ('STIM' if state=='CTRL' else 'CTRL') if author=='Kang' else 'CTRL'
        train_obs = data.obs.loc[split['train_barcodes']]
        barcodes = train_obs.index[train_obs.condition.astype(str).eq(context+'^'+source)]
        if len(barcodes) != len(values):
            raise ValueError('MLP source barcodes do not match cell-level output rows.')
        arrays[f'prediction_{i}'] = values
        arrays[f'source_barcodes_{i}'] = np.asarray(barcodes,dtype=str)
        arrays[f'mean_prediction_{i}'] = details['mean_predictions'][condition]
    temporary = path.with_suffix('.tmp.npz')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle,**arrays)
    temporary.replace(path)
    weights_path = path.with_suffix('.pt')
    temporary_weights = weights_path.with_suffix('.tmp.pt')
    torch.save(dict(state_dict=details['state_dict'],seed=details['seed'],
                    n_features=data.n_vars,n_codes=details['n_codes']),temporary_weights)
    temporary_weights.replace(weights_path)
    meta = dict(schema=MLP_CELL_SCHEMA,completed=True,author=author,fold=fold,seed=details['seed'],
                n_parameters=details['n_parameters'],training_mses=details['training_mses'],
                training_signature=_mlp_training_signature(data,split,list(data.var_names)),
                feature_names=list(data.var_names),train_barcodes=list(split['train_barcodes']),
                test_barcodes=list(split['test_barcodes']),conditions=conditions,
                prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                weights_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest())
    tmp = path.with_suffix('.tmp.json');tmp.write_text(json.dumps(meta,indent=2));tmp.replace(path.with_suffix('.json'))


def mlp_single_cell_prediction_matches(path, data, split):
    import hashlib
    path = Path(path)
    try:
        meta = json.loads(path.with_suffix('.json').read_text())
        features = meta['feature_names']
        return (meta.get('schema')==MLP_CELL_SCHEMA and meta.get('completed') is True and
                meta['train_barcodes']==list(split['train_barcodes']) and
                meta['test_barcodes']==list(split['test_barcodes']) and
                set(features)==set(data.var_names) and len(features)==data.n_vars and
                meta['training_signature']==_mlp_training_signature(data,split,features) and
                meta['prediction_sha256']==hashlib.sha256(path.read_bytes()).hexdigest() and
                meta['weights_sha256']==hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest())
    except (OSError,ValueError,KeyError):
        return False


def load_mlp_single_cell_predictions(path, data, split):
    if not mlp_single_cell_prediction_matches(path,data,split):
        raise ValueError('Missing/stale canonical MLP cell outputs: rerun 04/05Biv baseline training.')
    result = {}
    with np.load(path,allow_pickle=False) as archive:
        order = pd.Index(archive['feature_names'].astype(str)).get_indexer(data.var_names)
        if (order<0).any():
            raise ValueError('MLP feature mismatch.')
        for i,condition in enumerate(archive['conditions'].astype(str)):
            cells = archive[f'prediction_{i}'][:,order]
            mean = archive[f'mean_prediction_{i}'][order]
            np.testing.assert_allclose(cells.mean(axis=0),mean,rtol=1e-4,atol=1e-5)
            result[condition] = dict(prediction=cells,source_barcodes=archive[f'source_barcodes_{i}'].astype(str))
    if set(result)!=set(split['test_conds']):
        raise ValueError('MLP outputs do not cover this fold.')
    return result
