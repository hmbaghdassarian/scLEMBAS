"""Shared preparation for the pseudobulk baseline comparisons."""

import os
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.linear_model import LinearRegression

from notebook_utils import pb_y_pred
from scLEMBAS.metrics import distances
from scLEMBAS.metrics.differential_expression import get_de, get_weighting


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
                        pert_control_grouping = 'all train', condition_delta_reference = 'matched_control',
                        condition_include_control = False):
    """Pseudobulk the held-out targets and the aligned observed delta references."""
    group_col = get_group_col(grouping, cat_col, pert_col)
    test = get_test_adata(tf_adata, split, grouping, pert_col, ctrl_pert, condition_include_control)
    y_actual = distances.psuedobulk_adata(test, group_col).astype(float)
    train = tf_adata[split['train_barcodes'], :]

    if grouping == 'perturbation':
        pool = perturbation_reference_pool(train, split['test_conds'], cat_col, pert_control_grouping)
        if author == 'Kang':
            source_groups = [ctrl_pert if group != ctrl_pert else 'STIM' for group in y_actual.index]
        else:
            source_groups = [ctrl_pert] * len(y_actual)
        source = distances.psuedobulk_adata(pool[pool.obs[pert_col].isin(source_groups), :],
                                          pert_col).astype(float)
    else:
        pool = train[train.obs[pert_col].eq(ctrl_pert), :]
        if grouping == 'cell_type':
            source_groups = y_actual.index
            source = pool.to_df().astype(float).groupby(pool.obs[cat_col], observed = True).mean()
        elif condition_delta_reference == 'pooled_control':
            source_groups = [ctrl_pert] * len(y_actual)
            source = pool.to_df().astype(float).mean().to_frame().T
            source.index = [ctrl_pert]
        elif condition_delta_reference == 'pooled_source':
            # Kang CTRL targets are referenced to training STIM; STIM targets to CTRL.
            source_groups = ['STIM' if author == 'Kang' and group.split('^', 1)[1] == ctrl_pert
                             else ctrl_pert for group in y_actual.index]
            source_pool = train[train.obs[pert_col].isin(source_groups), :]
            source = source_pool.to_df().astype(float).groupby(source_pool.obs[pert_col], observed = True).mean()
        elif condition_delta_reference == 'matched_control':
            source_groups = ['{}^{}'.format(group.split('^', 1)[0], ctrl_pert)
                             for group in y_actual.index]
            source = pool.to_df().astype(float).groupby(pool.obs['condition'], observed = True).mean()
        elif condition_delta_reference == 'matched_source':
            source_groups = ['{}^{}'.format(group.split('^', 1)[0],
                             'STIM' if author == 'Kang' and group.split('^', 1)[1] == ctrl_pert else ctrl_pert)
                             for group in y_actual.index]
            source = train.to_df().astype(float).groupby(train.obs['condition'], observed = True).mean()
        else:
            raise ValueError('Incorrect condition delta reference specified')

    missing = set(source_groups) - set(source.index)
    if missing:
        print('Missing delta references for {}: {}'.format(grouping, sorted(missing)))
    return y_actual, source.reindex(source_groups).set_axis(y_actual.index)


def get_de_path(data_path, author, contrast, pert_control_grouping = 'all train'):
    if contrast in ['cell_type_vs_rest', 'within_cell_type_vs_rest_all', 'cell_type_within_perturbation']:
        filename = '{}_actual_de_test_groups_{}.csv'.format(author, contrast)
    else:
        if contrast not in ['vs_control', 'vs_rest']:
            raise ValueError('Incorrect DE contrast specified')
        suffix = '' if pert_control_grouping == 'all train' else '_test_contexts'
        contrast_suffix = '' if contrast == 'vs_control' else '_vs_rest'
        filename = '{}_actual_de_test_groups{}{}.csv'.format(author, suffix, contrast_suffix)
    return os.path.join(data_path, 'processed', filename)


def get_fold_de(tf_adata, split, fold, author, cat_col, pert_col, ctrl_pert, alpha, rank_by,
                pert_control_grouping = 'all train', de_contrasts = None, condition_include_control = False):
    """Quantify DE for the three comparisons using observed TF activity."""
    obs = tf_adata.obs
    train = tf_adata[split['train_barcodes'], :]
    pooled_source = perturbation_reference_pool(train, split['test_conds'], cat_col,
                                                pert_control_grouping)
    treated = obs[pert_col].notna() & obs[pert_col].ne(ctrl_pert)
    train_treated = train.obs[pert_col].notna() & train.obs[pert_col].ne(ctrl_pert)
    rows = []

    for grouping in groupings:
        group_col = get_group_col(grouping, cat_col, pert_col)
        test = get_test_adata(tf_adata, split, grouping, pert_col, ctrl_pert, condition_include_control)
        for group in test.obs[group_col].unique():
            observed = test[test.obs[group_col].eq(group), :].X
            if issparse(observed):
                observed = observed.toarray()

            if grouping == 'cell_type':
                contrast = 'cell_type_vs_rest' if de_contrasts is None else de_contrasts[grouping]
                if contrast == 'within_cell_type_vs_rest_all':
                    target_perts = test.obs.loc[test.obs[cat_col].eq(group), pert_col].unique()
                    reference_mask = obs[cat_col].eq(group) & ~obs[pert_col].isin(target_perts)
                    references = [(contrast, '{}^remaining conditions including {}'.format(group, ctrl_pert),
                                   tf_adata, reference_mask)]
                elif contrast == 'cell_type_vs_rest':
                    reference_mask = train_treated & train.obs[cat_col].ne(group)
                    references = [(contrast, 'other treated cell types', train, reference_mask)]
                else:
                    raise ValueError('Incorrect cell-type DE contrast specified')
            elif grouping == 'perturbation':
                source_arm = 'STIM' if author == 'Kang' and group == ctrl_pert else ctrl_pert
                references = [('vs_control', source_arm, pooled_source,
                               pooled_source.obs[pert_col].eq(source_arm))]
                if author == 'McCauley':
                    references.append(('vs_rest', 'other perturbations', tf_adata,
                                       treated & obs[pert_col].ne(group)))
            else:
                context, perturbation = group.split('^', 1)
                source_arm = 'STIM' if author == 'Kang' and perturbation == ctrl_pert else ctrl_pert
                source_group = '{}^{}'.format(context, source_arm)
                references = [('vs_control', source_group, train, train.obs['condition'].eq(source_group))]
                if author == 'McCauley':
                    references.append(('vs_rest', '{}^other perturbations'.format(context), tf_adata,
                                       treated & obs[cat_col].eq(context) & obs[pert_col].ne(perturbation)))
                if de_contrasts is not None:
                    contrast = de_contrasts[grouping]
                    if contrast == 'cell_type_within_perturbation':
                        reference_mask = (train.obs[pert_col].notna() & train.obs[pert_col].eq(perturbation) &
                                          train.obs[cat_col].ne(context))
                        references = [(contrast, 'other cell types^{}'.format(perturbation), train, reference_mask)]
                    elif contrast in ['vs_control', 'vs_rest']:
                        references = [reference for reference in references if reference[0] == contrast]
                    else:
                        raise ValueError('Incorrect condition DE contrast specified')

            for contrast, reference_group, pool, reference_mask in references:
                if not reference_mask.any():
                    print('Fold {} | {} | {} | {} unavailable (no reference cells)'.format(
                        fold, grouping, group, contrast))
                    continue
                reference = pool[reference_mask, :].X
                if issparse(reference):
                    reference = reference.toarray()
                de = get_de(observed, reference, tf_adata.var_names, alpha, rank_by)
                assert len(de) == tf_adata.n_vars and de.features.is_unique
                rows.append(de.assign(
                    fold = fold, groupby = grouping, group = group, de_contrast = contrast,
                    comparison = '{} vs {}'.format(group, reference_group),
                    rank = np.arange(1, len(de) + 1),
                    n_test = observed.shape[0], n_reference = reference.shape[0],
                    weight = get_weighting(de.cliffs_delta),
                ))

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
    """Score aligned pseudobulks and retain undefined metrics as NaN."""
    y_pred = y_pred.loc[:, y_actual.columns].reindex(y_actual.index)
    if y_actual.empty:
        return pd.DataFrame(columns = ['fold', 'groupby', 'group', 'loss_type', 'loss',
                                       'de_contrast', 'delta_reference', 'model_type', 'space', 'remove_type'])
    y_reference = y_reference.loc[y_actual.index, y_actual.columns]
    if delta_reference is None:
        delta_reference = 'perturbation_control' if grouping == 'perturbation' else 'matched_control'
    if baseline == 'NoPerturb' and delta_reference == 'matched_control':
        available = y_pred.notna().all(axis = 1) & y_reference.notna().all(axis = 1)
        np.testing.assert_allclose(y_pred.loc[available], y_reference.loc[available],
                                   rtol = 1e-12, atol = 1e-12)
        y_pred.loc[available, :] = y_reference.loc[available, :]
    elif baseline == 'ContextMean':
        # For example, a held-out Kang STIM cell type has only CTRL training
        # cells. Repeating and averaging the same control may introduce rounding.
        same_reference = np.isclose(y_pred, y_reference, rtol = 1e-12, atol = 1e-12).all(axis = 1)
        y_pred.loc[same_reference, :] = y_reference.loc[same_reference, :]

    actual_delta = y_actual - y_reference
    pred_delta = y_pred - y_reference
    weights_by_group, masks_by_group = de_features
    if de_contrasts is None:
        contrast = 'cell_type_vs_rest' if grouping == 'cell_type' else de_contrast
    else:
        contrast = de_contrasts[grouping]
    scores = pd.DataFrame(index = y_actual.index)
    contrasts = {}
    if grouping == 'perturbation':
        scores['RMSE'] = distances.get_rmse(y_actual, y_pred, return_mean = False)
        scores['PearsonDelta'] = np.nan
        finite = np.isfinite(actual_delta).all(axis = 1) & np.isfinite(pred_delta).all(axis = 1)
        if finite.any():
            scores.loc[finite, 'PearsonDelta'] = distances.get_pearson_delta(
                actual_delta.loc[finite], pred_delta.loc[finite], return_mean = False)

    for error_metric, delta_metric, lookup, use_r2 in [
        ('WMSE', 'WR2Delta', weights_by_group, True),
        ('RMSEDE', 'PearsonDeltaDE', masks_by_group, False),
    ]:
        feature_weights = {
            group: lookup[(fold, grouping, str(group))] for group in y_actual.index
            if (fold, grouping, str(group)) in lookup
        }
        scores[error_metric] = np.nan
        scores[delta_metric] = np.nan
        contrasts[error_metric] = contrast
        contrasts[delta_metric] = contrast
        if not feature_weights:
            continue

        weights = pd.DataFrame(feature_weights).T.loc[:, y_actual.columns]
        groups = weights.index
        error = distances.get_MSE if use_r2 else distances.get_rmse
        scores.loc[groups, error_metric] = error(
            y_actual.loc[groups], y_pred.loc[groups], feature_weights = weights, return_mean = False)
        scores.loc[groups, delta_metric] = distances.get_pearson_delta(
            actual_delta.loc[groups], pred_delta.loc[groups], feature_weights = weights,
            return_mean = False, return_r2 = use_r2)

    scores = scores.replace([np.inf, -np.inf], np.nan)
    losses = scores.rename_axis('group').reset_index().melt(id_vars = 'group', var_name = 'metric',
                                                           value_name = 'loss')
    losses['de_contrast'] = losses.metric.map(contrasts)
    losses['delta_reference'] = np.where(losses.metric.str.contains('Delta'), delta_reference, 'none')
    losses['loss_type'] = losses.metric + '_' + grouping
    return losses.drop(columns = 'metric').assign(
        fold = fold, groupby = grouping, model_type = baseline_model_type(baseline),
        space = 'feature', remove_type = 'none')


def get_fold_means(loss_groups):
    keys = ['loss_type', 'remove_type', 'fold', 'model_type', 'space', 'groupby', 'de_contrast']
    if 'delta_reference' in loss_groups:
        keys.append('delta_reference')
    return loss_groups.groupby(keys, sort = False, dropna = False, as_index = False)['loss'].mean()


def load_baseline_profiles(data_path, author, fold, baseline, tf_adata, test, grouping, cat_col, pert_col):
    group_col = get_group_col(grouping, cat_col, pert_col)
    if baseline in comparison_baselines(author, 'perturbation'):
        y_pert, _ = pb_y_pred(fold, author, baseline, tf_adata, pert_col, data_path = data_path)
        return y_pert

    path = baseline_prediction_path(data_path, author, fold, baseline)
    prediction = pd.read_csv(path, index_col = 0, float_precision = 'round_trip')
    if baseline == 'LEMBASbulk':
        return prediction.loc[:, tf_adata.var_names]

    expected = test.obs_names
    if not prediction.index.is_unique or not expected.isin(prediction.index).all():
        raise ValueError('Baseline predictions do not match the held-out barcodes in {}'.format(path))
    return prediction.loc[expected, tf_adata.var_names].groupby(test.obs[group_col], observed = True).mean()


def fit_li_mlp(x_source, perturbation_codes, y_perturbed, targets, seed, progress_desc = 'MLP'):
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
        with torch.no_grad():
            for test_group, (target_source, target_code) in targets.items():
                target = torch.as_tensor(target_source, dtype = torch.float32, device = device)
                code = torch.as_tensor(target_code, dtype = torch.float32, device = device).reshape(1, -1)
                predictions[test_group] = output_net(
                    ctrl_net(target) + condition_net(code)).mean(dim = 0).cpu().numpy()
        return predictions


def fit_li_baseline_predictions(tf_adata, split, author, fold, cat_col, pert_col, ctrl_pert,
                                 baselines, seed = 888, condition_include_control = False):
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
                    targets, int(rng.integers(2**31)), progress_desc = 'Fold {} | MLP | pooled'.format(fold))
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
