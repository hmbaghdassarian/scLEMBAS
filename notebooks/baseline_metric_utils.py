"""Canonical prediction metric exports; comparison statistics belong in the summary notebook."""
from pathlib import Path
import gc
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine as cosine_distance

LOSS_SCHEMA = 'cpa_sclembas_losses_v3_original_perturbation_rank'
DEFINITION = 'original_perturbation_cosine_matching_controls;condition_emd;original_perturbation_rank_fold_mean'

# Read-only copies of the reference rules; avoid importing the plotting/training modules.
REFERENCE_SCHEMA = 'datasetwide_direct_group_v2'

SELECTION_PANEL = 'exploratory_six_controls_three_drf'

GROUPINGS = ['perturbation', 'cell_type', 'condition']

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


def get_weighting(test_statistic):
    """Compute normalized feature weights for one comparison.

    Implements steps (ii)–(v) in Section 3.3.3 of Mejia et al.
    (https://arxiv.org/abs/2506.22641).

    Parameters
    ----------
    test_statistic : array_like, shape (n_features,)
        Signed statistics, such as t-statistics or Cliff's delta values,
        for all features in one comparison. 

    Returns
    -------
    weights : numpy.ndarray, shape (n_features,)
        Nonnegative weights in the same order as `test_statistic`.
        The weights sum to 1.

    Notes
    -----
    Absolute values are min–max scaled, squared, and normalized.
    Equal absolute values produce uniform weights.
    """
    test_statistics = np.asarray(test_statistic, dtype=float)
    if (
        test_statistics.ndim != 1
        or test_statistics.size == 0
        or not np.isfinite(test_statistics).all()
    ):
        raise ValueError("test_statistic must be a nonempty, finite 1D array.")

    magnitudes = np.abs(test_statistics)
    span = magnitudes.max() - magnitudes.min()
    if span == 0:
        return np.full(test_statistics.size, 1.0 / test_statistics.size)

    scaled = (magnitudes - magnitudes.min()) / span
    weights = scaled**2
    return weights / weights.sum()


def check_loss_dependencies(include_plots=True):
    """Check the complete metric-export runtime before reading biological data."""
    from importlib import import_module
    modules = ['numpy', 'pandas', 'scipy', 'anndata', 'h5py', 'torch', 'geomloss',
               'statsmodels.stats.multitest', 'sklearn.metrics']
    if include_plots:
        modules += ['matplotlib.pyplot', 'seaborn']
    loaded, failures = {}, []
    for name in modules:
        try:
            loaded[name] = import_module(name)
        except Exception as exc:
            failures.append('{}: {}: {}'.format(name, type(exc).__name__, exc))
    if 'scipy' in loaded and not hasattr(loaded['scipy'].stats, 'false_discovery_control'):
        failures.append('scipy: the summary requires scipy.stats.false_discovery_control (SciPy >= 1.11)')
    try:
        registry = import_module('anndata._io.specs.registry') if 'anndata' in loaded else None
        if registry is not None:
            for attribute in ['IOSpec', '_REGISTRY']:
                if not hasattr(registry, attribute):
                    failures.append('anndata: missing reader API {}'.format(attribute))
    except Exception as exc:
        failures.append('anndata reader API: {}: {}'.format(type(exc).__name__, exc))
    if failures:
        raise ImportError('Metric runtime check found all of the following problems:\n' + '\n'.join(failures))
    torch = loaded['torch']
    samples_loss = loaded['geomloss'].SamplesLoss('sinkhorn', p=2, blur=.05, backend='tensorized')
    with torch.no_grad():
        points = torch.tensor([[0., 0.], [.2, .3]])
        identical = samples_loss(points, points)
        shifted = samples_loss(points, points+1.)
    if not (torch.isfinite(identical).item() and torch.isfinite(shifted).item() and shifted.item() > identical.item()):
        raise RuntimeError('GeomLoss/Torch CPU smoke check failed.')
    report = {}
    for name, module in loaded.items():
        root = name.split('.')[0]
        report[root] = getattr(import_module(root), '__version__', 'available')
    return report


def _metric_backend(requested):
    """Use the supplied CPA runtime without requiring optional PyKeOps."""
    if requested == 'auto':
        try:
            import pykeops
        except ImportError:
            return 'tensorized'
    elif requested in ['online', 'multiscale']:
        try:
            import pykeops
        except ImportError as exc:
            raise ImportError("Backend {!r} needs optional PyKeOps; use 'auto' or 'tensorized' in the supplied CPA environment.".format(requested)) from exc
    return requested


def get_de(array_comp, array_ctrl, feature_names, alpha, rank_by):
    """Original MWU/BH/Cliff calculation using dependencies already in CPA.

    U counts each tie as one half, so 2*U - n_comp*n_ctrl is exactly the
    number of greater pairs minus the number of lesser pairs. Dividing that
    integer by n_comp*n_ctrl gives the same Cliff statistic as cliffs_delta.
    """
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    result = stats.mannwhitneyu(array_comp, array_ctrl, alternative='two-sided', axis=0)
    fdr = multipletests(result.pvalue, method='fdr_bh')[1]
    n_pairs = array_comp.shape[0]*array_ctrl.shape[0]
    cd_vals = (2*result.statistic-n_pairs)/n_pairs
    de_df = pd.DataFrame({'cliffs_delta': cd_vals, 'MWU_fdr': fdr, 'features': feature_names})
    de_df['significant'] = False
    de_df.loc[de_df.MWU_fdr <= alpha, 'significant'] = True
    if rank_by in ['significance', 'fdr']:
        de_df = de_df.sort_values(by='MWU_fdr', ascending=True).reset_index(drop=True)
    elif rank_by == 'effect_size':
        de_df = de_df.sort_values(by='cliffs_delta', key=lambda x: x.abs(), ascending=False).reset_index(drop=True)
    else:
        raise ValueError('Incorrect rank_by specified')
    return de_df



def pert_centroids(adata, pert_col):
    # Same pooling as get_cos_dist in the random-baseline notebook.
    X = adata.to_df()
    X[pert_col] = adata.obs[pert_col].astype(str).tolist()
    return X.groupby(pert_col).mean()


def original_cosine_residual(actual_pert_centroid, pred_pert_centroid,
                             ctrl_centroid, all_pert_centroid, mask, weights=None):
    """Original cosine distances and absolute identity-line residual."""
    v_actual_pert = actual_pert_centroid[mask] - ctrl_centroid[mask]
    v_ctrl = all_pert_centroid[mask] - ctrl_centroid[mask]
    v_pred_pert = pred_pert_centroid[mask] - ctrl_centroid[mask]
    if weights is None:
        cos_dist_actual = cosine_distance(v_actual_pert, v_ctrl)
        cos_dist_pred = cosine_distance(v_pred_pert, v_ctrl)
    else:
        # Feature weighting is the only extension; the original origin/axis stay fixed.
        cos_dist_actual = cosine_distance(v_actual_pert, v_ctrl, w=weights)
        cos_dist_pred = cosine_distance(v_pred_pert, v_ctrl, w=weights)
    return abs(cos_dist_pred-cos_dist_actual), cos_dist_actual, cos_dist_pred


def rank_perturbation_centroids(adata, pert_col):
    """Match the single-column sc.get.aggregate(..., func='mean') calculation."""
    from scipy import sparse
    categorical = pd.Categorical(adata.obs[pert_col]).remove_unused_categories()
    if (categorical.codes < 0).any():
        raise ValueError('Missing perturbation labels before rank pooling.')
    indicator = sparse.coo_matrix(
        (np.broadcast_to(1.0, len(categorical)), (categorical.codes, np.arange(len(categorical)))),
        shape=(len(categorical.categories), len(categorical)),
    )
    totals = indicator @ adata.X
    if sparse.issparse(totals):
        totals = totals.toarray()
    means = np.asarray(totals) / np.bincount(categorical.codes)[:, None]
    return pd.DataFrame(means, index=pd.Index(categorical.categories).astype(str), columns=adata.var_names)


def original_perturbation_rank(actual, predicted, pert_col, mode='Global', selectors=None):
    """Original Manhattan/<= rank rule, followed by its unweighted fold mean.

    Global reproduces distances.rank_score in full TF space. Weighted and
    DE-filtered modes change only the query's features; every candidate uses
    that same query-specific transformation. An undefined query makes the fold
    unavailable instead of silently averaging over fewer perturbations.
    """
    from sklearn.metrics import pairwise_distances
    mask = actual.obs[pert_col].isin(predicted.obs[pert_col])
    observed = rank_perturbation_centroids(actual[mask, :].copy(), pert_col)
    predictions = rank_perturbation_centroids(predicted, pert_col)
    if set(observed.index) != set(predictions.index):
        raise ValueError('Not all perturbations present in actual data')
    n_perturbations = len(predictions)
    ranks, feature_counts, reasons = {}, {}, {}
    if n_perturbations < 2:
        return np.nan, ranks, feature_counts, {'fold': 'Original rank needs at least two predicted perturbations'}
    if mode == 'Global':
        matrix = pd.DataFrame(pairwise_distances(observed.values, predictions.values, metric='manhattan'),
                              index=observed.index, columns=predictions.index)
    for pert in predictions.index:
        if mode == 'Global':
            distances = matrix.loc[pert, :]
            feature_counts[pert] = observed.shape[1]
        else:
            selector = selectors[pert]
            if mode == 'Weighted':
                weights = selector['weights']
                chosen = None if weights is None else weights > 0
            elif mode == 'DE-filtered':
                chosen = selector['mask']
                weights = None
            else:
                raise ValueError(mode)
            if chosen is None:
                ranks[pert] = np.nan
                feature_counts[pert] = 0
                reasons[pert] = selector.get('reason') or 'Fewer than the minimum eligible DE features'
                continue
            query = observed.loc[[pert]].values[:, chosen]
            candidates = predictions.values[:, chosen]
            if mode == 'Weighted':
                scale = observed.shape[1] * weights[chosen]
                query, candidates = query*scale, candidates*scale
            distances = pd.Series(pairwise_distances(query, candidates, metric='manhattan')[0], index=predictions.index)
            feature_counts[pert] = int(np.count_nonzero(chosen))
        corresponding_distance = distances.loc[pert]
        other = distances.index != pert
        rank = (distances.loc[other] <= corresponding_distance).sum()
        rank /= n_perturbations-1
        ranks[pert] = 1-rank
    values = list(ranks.values())
    fold_mean = sum(values)/len(values) if values and np.isfinite(values).all() else np.nan
    return fold_mean, ranks, feature_counts, reasons


def export_comparison_losses(data_path, author, model, device='auto', sinkhorn_backend='auto',
                                 de_alpha=.05, de_effect_size=.15, de_fraction=.20, de_min_features=10):
    """Recompute one model's losses from its current saved predictions.

    Writes no comparison p-values, effect sizes or comparison FDR. Global
    McCauley cosine reproduces get_cos_dist in 01Aii, including perturbation
    pooling, the matching controls and the fold-wide observed test centroid.
    Rank pools by perturbation and averages within folds exactly as the original.
    The weighted/DE versions change only features; Kang rank and cosine stay undefined.
    """
    from cpa_comparison_utils import (
        DATASETS, Settings, dense, read_dataset, read_splits, read_adata,
        load_sclembas_fold, align_prediction, make_sinkhorn, feature_transform,
    )
    runtime = check_loss_dependencies()
    sinkhorn_backend = _metric_backend(sinkhorn_backend)

    if author not in DATASETS:
        raise ValueError('Expected McCauley or Kang.')
    if model not in ['scLEMBAS', 'CPA']:
        raise ValueError('Expected scLEMBAS or CPA.')
    if not (0 < de_alpha < 1 and 0 < de_fraction <= 1 and de_min_features >= 1 and de_effect_size >= 0):
        raise ValueError('Invalid DE settings.')
    data_path = Path(data_path)
    table_path = data_path / 'processed'
    authors = [author]
    feature_modes = ['Global', 'Weighted', 'DE-filtered']
    metric_device = device
    rankings = read_reference_rankings(data_path=data_path)
    choices = rankings.loc[rankings.is_main].set_index('grouping')
    delta_references = choices.delta_reference.to_dict()
    de_contrasts = choices.de_contrast.to_dict()
    reference_run_id = str(rankings.run_id.iloc[0])
    output_path = table_path / '{}_{}_comparison_losses.csv'.format(author, model)
    manifest_path = output_path.with_suffix('.json')
    summary_path = table_path / 'CPA_comparison_loss_details' / author
    summary_path.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def record_input(path):
        path = Path(path).resolve()
        stat = path.stat()
        item = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if str(path) in inputs and inputs[str(path)] != item:
            raise ValueError('Input changed during loss calculation: {}'.format(path))
        inputs[str(path)] = item
        return path

    record_input(table_path / 'pseudobulk_DRF_rankings.csv')
    record_input(__file__)
    import cpa_comparison_utils
    record_input(cpa_comparison_utils.__file__)
    manifest = dict(schema=LOSS_SCHEMA, definition=DEFINITION, completed=False, author=author, model=model,
                    runtime=runtime, sinkhorn_backend=sinkhorn_backend,
                    drf_run_id=reference_run_id, reference_grouping='condition',
                    delta_reference=delta_references['condition'], de_contrast=de_contrasts['condition'],
                    de_settings=dict(alpha=de_alpha, effect_size=de_effect_size, fraction=de_fraction,
                                     min_features=de_min_features, effect_direction='both', rank_by='effect_size'))
    manifest_path.write_text(json.dumps(manifest, indent=2))

    def fresh_feature_selector(data, target_obs, author, fold, groupby, group, contrast, audit):
        """Recompute observed DE for this exact scoring target, not an old DE export."""
        cfg = DATASETS[author]
        reference = grouped_reference_mask(data.obs, target_obs, contrast, author,
                                           cfg['cat_col'], cfg['pert_col'], 'CTRL')
        if not reference.any():
            return dict(weights=None, mask=None, reason='Selected DE contrast has no reference cells')
        de = get_de(dense(data[target_obs.index].X).astype(float), dense(data[reference].X).astype(float),
                    data.var_names, de_alpha, 'effect_size')
        de['rank'] = np.arange(1, len(de)+1)
        de['weight'] = get_weighting(de.cliffs_delta)
        weights = de.set_index('features').loc[data.var_names, 'weight'].to_numpy(dtype=float)
        ordered = de.assign(abs_effect=de.cliffs_delta.abs()).sort_values(['abs_effect', 'rank'], ascending=[False, True])
        eligible = ordered.MWU_fdr.le(de_alpha) & ordered.abs_effect.ge(de_effect_size)
        chosen = ordered.loc[eligible, 'features'].iloc[:int(np.floor(de_fraction*data.n_vars))]
        mask = data.var_names.isin(chosen) if len(chosen) >= de_min_features else None
        de['selected_for_DE_scoring'] = de.features.isin(chosen) if mask is not None else False
        audit.append(de.assign(author=author, fold=fold, groupby=groupby, group=str(group),
                               de_contrast=contrast, n_target=len(target_obs), n_reference=int(reference.sum())))
        return dict(weights=weights, mask=mask, reason='')

    def query_transform(mode, selector, n_features):
        if mode == 'Weighted' and selector['weights'] is None:
            return None
        return feature_transform(mode, selector, n_features)

    def score_rank_fold(data, actual, predictions, split, fold, author, audit, rank_audit):
        contrast = de_contrasts['condition']
        cfg = DATASETS[author]
        rows = []
        if author == 'Kang':
            for mode in feature_modes:
                for name in predictions:
                    rows.append(dict(author=author, fold=fold, group='fold_mean', scoring_unit='fold',
                        metric='Rank', feature_mode=mode, model_type=name, loss=np.nan,
                        reason='Original Kang random-baseline notebook omits perturbation rank', n_features=0,
                        selected_delta_reference='not_used', de_contrast=contrast, cosine_origin='not_applicable',
                        reference_grouping='condition', rank_grouping='perturbation', rank_n_queries=0,
                        rank_aggregation='arithmetic_mean_per_fold'))
            return rows
        perts = pd.Categorical(actual.obs[cfg['pert_col']]).remove_unused_categories().categories.astype(str)
        selectors = {}
        for pert in perts:
            target = actual.obs.loc[actual.obs[cfg['pert_col']].astype(str).eq(pert)]
            selectors[pert] = fresh_feature_selector(data, target, author, fold, 'perturbation', pert, contrast, audit)
        for mode in feature_modes:
            for name, prediction in predictions.items():
                value, query_ranks, counts, reasons = original_perturbation_rank(
                    actual, prediction, cfg['pert_col'], mode=mode, selectors=selectors)
                reason = '; '.join(sorted(set(reasons.values())))
                feature_counts = list(counts.values())
                same_count = len(set(feature_counts)) == 1
                rows.append(dict(author=author, fold=fold, group='fold_mean', scoring_unit='fold',
                    metric='Rank', feature_mode=mode, model_type=name, loss=value, reason=reason,
                    n_features=feature_counts[0] if feature_counts and same_count else np.nan,
                    selected_delta_reference='not_used', de_contrast=contrast, cosine_origin='not_applicable',
                    reference_grouping='condition', rank_grouping='perturbation', rank_n_queries=len(query_ranks),
                    rank_aggregation='arithmetic_mean_per_fold'))
                for pert, score in query_ranks.items():
                    rank_audit.append(dict(author=author, fold=fold, perturbation=pert, feature_mode=mode,
                        model_type=name, rank_score=score, n_features=counts.get(pert, 0), reason=reasons.get(pert, '')))
        return rows


    def score_cpa_fold(data, actual, predictions, split, fold, author, emd, audit, rank_audit):
        cfg = DATASETS[author]
        contrast = de_contrasts['condition']
        conditions = sorted(split['test_conds'])
        rows = score_rank_fold(data, actual, predictions, split, fold, author, audit, rank_audit)
        A = {c: dense(actual[actual.obs.condition.astype(str).eq(c)].X) for c in conditions}
        P = {name: {c: dense(pred[pred.obs.condition.astype(str).eq(c)].X) for c in conditions}
             for name, pred in predictions.items()}
        if any(not len(x) or not np.isfinite(x).all() for entries in [A]+list(P.values()) for x in entries.values()):
            raise ValueError('Empty or nonfinite condition arrays.')
        for condition in conditions:
            target = data.obs.loc[data.obs.condition.astype(str).eq(condition)]
            selector = fresh_feature_selector(data, target, author, fold, 'condition', condition, contrast, audit)
            for mode in feature_modes:
                transform = query_transform(mode, selector, data.n_vars)
                for name in predictions:
                    value, reason = np.nan, ''
                    if transform is None:
                        reason = selector['reason'] or 'Fewer than the minimum eligible DE features'
                    else:
                        mask, scale = transform
                        a, p = A[condition][:, mask], P[name][condition][:, mask]
                        if mode == 'Weighted':
                            a, p = a*scale.astype(a.dtype), p*scale.astype(p.dtype)
                        value = emd(a, p)
                        if not np.isfinite(value):
                            reason = 'Undefined EMD'
                    rows.append(dict(author=author, fold=fold, group=condition, scoring_unit='condition',
                        metric='EMD', feature_mode=mode, model_type=name, loss=value, reason=reason,
                        n_features=0 if transform is None else int(transform[0].sum()),
                        selected_delta_reference=delta_references['condition'], de_contrast=contrast,
                        cosine_origin='not_applicable', reference_grouping='condition'))

        # Exactly the original McCauley random-baseline geometry, including perturbation pooling.
        # Kang's original notebook omits this cosine comparison; keep it unavailable.
        if author == 'Kang':
            for mode in feature_modes:
                for name in predictions:
                    rows.append(dict(author=author, fold=fold, group='not_defined', scoring_unit='perturbation',
                                     metric='Cosine residual', feature_mode=mode, model_type=name, loss=np.nan,
                                     reason='Original Kang notebook omits cosine for mixed CTRL/STIM targets',
                                     n_features=0, selected_delta_reference='not_used', de_contrast=contrast,
                                     cosine_origin='matching_controls', reference_grouping='condition'))
            return pd.DataFrame(rows)

        test_conds = split['test_conds']
        ctrl_conds = list({'^'.join([tc.split('^')[0], 'CTRL']) for tc in test_conds})
        actual_pert = data[data.obs.condition.isin(test_conds), :]
        actual_ctrl = data[data.obs.condition.isin(ctrl_conds), :]
        if actual_ctrl.n_obs == 0:
            raise ValueError('Missing the matching controls required by the original cosine calculation.')
        X_actual_pert = pert_centroids(actual_pert, cfg['pert_col'])
        all_pert_centroid = actual_pert.to_df().mean(axis=0).values
        ctrl_centroid = pert_centroids(actual_ctrl, cfg['pert_col']).values[0]
        X_pred = {name: pert_centroids(pred, cfg['pert_col']) for name, pred in predictions.items()}
        if any(set(x.index) != set(X_actual_pert.index) for x in X_pred.values()):
            raise ValueError('Cosine perturbation labels differ between observations and predictions.')
        for pert in X_actual_pert.index:
            target = actual_pert.obs.loc[actual_pert.obs[cfg['pert_col']].astype(str).eq(str(pert))]
            selector = fresh_feature_selector(data, target, author, fold, 'perturbation', pert, contrast, audit)
            for mode in feature_modes:
                transform = query_transform(mode, selector, data.n_vars)
                for name in predictions:
                    value, observed_cosine, predicted_cosine, reason = np.nan, np.nan, np.nan, ''
                    if transform is None:
                        reason = selector['reason'] or 'Fewer than the minimum eligible DE features'
                    else:
                        mask, _ = transform
                        weights = selector['weights'][mask] if mode == 'Weighted' else None
                        value, observed_cosine, predicted_cosine = original_cosine_residual(
                            X_actual_pert.loc[pert].values, X_pred[name].loc[pert].values,
                            ctrl_centroid, all_pert_centroid, mask, weights)
                        if not np.isfinite(value):
                            reason = 'Zero vector in the original cosine geometry'
                    rows.append(dict(author=author, fold=fold, group=str(pert), scoring_unit='perturbation',
                                     metric='Cosine residual', feature_mode=mode, model_type=name, loss=value, reason=reason,
                                     observed_cosine=observed_cosine, predicted_cosine=predicted_cosine,
                                     n_features=0 if transform is None else int(transform[0].sum()),
                                     selected_delta_reference='not_used', de_contrast=contrast,
                                     cosine_origin='matching_controls', reference_grouping='condition'))
        return pd.DataFrame(rows)

    def calculate_cpa_scores():
        records = []
        settings = Settings(include_reduced=False, device=metric_device, sinkhorn_backend=sinkhorn_backend)
        emd = make_sinkhorn(settings)
        for author in authors:
            print('{} / {}: recomputing metrics from current saved predictions'.format(author, model))
            cfg = DATASETS[author]
            record_input(table_path / cfg['tf_file'])
            record_input(table_path / '{}_5foldCV_splits.json'.format(author))
            source = record_input(table_path / '{}_scLEMBAS_model_predictions.pickle'.format(author))
            data = read_dataset(data_path, author)
            splits = read_splits(data_path, data, author)
            with source.open('rb') as handle:
                merged = pickle.load(handle)
            audit = []
            rank_audit = []
            for fold in range(5):
                split = splits[str(fold)]
                actual, sclembas_prediction = load_sclembas_fold(merged, data, split, fold, author)
                cpa_prediction = None
                if model == 'CPA':
                    path = record_input(table_path / '{}_CPA_fold{}_prediction.h5ad'.format(author, fold))
                    cpa_prediction = align_prediction(read_adata(path), sclembas_prediction, data, split, author)
                    predictions = {'CPA': cpa_prediction}
                else:
                    predictions = {'actual': sclembas_prediction}
                scores = score_cpa_fold(data, actual, predictions, split, fold, author, emd, audit, rank_audit)
                scores['drf_run_id'] = reference_run_id
                scores.to_csv(summary_path / '{}_{}_fold{}_scores.csv'.format(author, model, fold), index=False)
                records.append(scores)
                print('  Fold {} finished'.format(fold))
                del actual, sclembas_prediction, cpa_prediction
            if audit:
                pd.concat(audit, ignore_index=True).drop_duplicates(['fold', 'groupby', 'group', 'features']).to_csv(summary_path / '{}_{}_fresh_DE.csv'.format(author, model), index=False)
            if rank_audit:
                pd.DataFrame(rank_audit).to_csv(summary_path / '{}_{}_rank_per_perturbation.csv'.format(author, model), index=False)
            del data, merged
            gc.collect()
        return pd.concat(records, ignore_index=True)

    scores = calculate_cpa_scores()
    scores['space'] = 'Full TF space'
    scores['loss_schema'] = LOSS_SCHEMA
    scores['metric_definition'] = DEFINITION
    if scores.duplicated(['author', 'fold', 'group', 'metric', 'feature_mode', 'model_type']).any():
        raise ValueError('Duplicate metric export rows.')
    for item in list(inputs.values()):
        record_input(item['path'])
    temporary = output_path.with_suffix('.tmp.csv')
    scores.to_csv(temporary, index=False)
    temporary.replace(output_path)
    manifest.update(completed=True, inputs=list(inputs.values()), output_rows=len(scores),
                    score_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest())
    temporary_manifest = manifest_path.with_suffix('.tmp.json')
    temporary_manifest.write_text(json.dumps(manifest, indent=2))
    temporary_manifest.replace(manifest_path)
    print('Saved individual losses:', output_path)
    return scores


def load_comparison_losses(data_path, author, model, expected_de_settings=None):
    """Read verified individual scores; never return cached comparison statistics."""
    data_path = Path(data_path)
    table_path = data_path / 'processed'
    rankings = read_reference_rankings(data_path=data_path)
    choices = rankings.loc[rankings.is_main].set_index('grouping')
    delta_references = choices.delta_reference.to_dict()
    de_contrasts = choices.de_contrast.to_dict()
    reference_run_id = str(rankings.run_id.iloc[0])
    if expected_de_settings is None:
        expected_de_settings = dict(alpha=.05, effect_size=.15, fraction=.20, min_features=10,
                                    effect_direction='both', rank_by='effect_size')
    cpa_metrics = ['EMD', 'Rank', 'Cosine residual']
    feature_modes = ['Global', 'Weighted', 'DE-filtered']
    def record_input(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError('Run the new {} / {} loss-export section first: {}'.format(author, model, path))
        return path

    def read_prediction_scores(author, model):
        path = record_input(table_path / '{}_{}_comparison_losses.csv'.format(author, model))
        metadata_path = record_input(path.with_suffix('.json'))
        metadata = json.loads(metadata_path.read_text())
        if metadata.get('schema') != LOSS_SCHEMA:
            raise ValueError('Rank definition changed: rerun the extended-loss sections in scLEMBAS 05C/06C and CPA 01C for this dataset.')
        if (metadata.get('schema') != LOSS_SCHEMA or metadata.get('definition') != DEFINITION
            or metadata.get('completed') is not True or metadata.get('author') != author or metadata.get('model') != model):
            raise ValueError('Rerun the new loss-export section for {} / {}.'.format(author, model))
        if (metadata.get('drf_run_id') != reference_run_id or metadata.get('reference_grouping') != 'condition'
            or metadata.get('delta_reference') != delta_references['condition']
            or metadata.get('de_contrast') != de_contrasts['condition']):
            raise ValueError('Prediction losses use an old reference selection: {}'.format(path))
        if metadata.get('de_settings') != expected_de_settings:
            raise ValueError('Prediction-loss DE settings differ from this summary: {}'.format(path))
        if metadata.get('score_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Prediction-loss CSV and manifest do not match: {}'.format(path))
        if not metadata.get('inputs'):
            raise ValueError('Missing prediction-loss provenance: {}'.format(path))
        for saved in metadata['inputs']:
            current = record_input(saved['path'])
            stat = current.stat()
            if stat.st_size != saved['size'] or stat.st_mtime_ns != saved['mtime_ns']:
                raise ValueError('A source changed; rerun this loss export: {}'.format(path))
        table = pd.read_csv(path, dtype={'group': str})
        required = {'author', 'fold', 'group', 'model_type', 'metric', 'feature_mode', 'loss',
                    'scoring_unit', 'space', 'loss_schema', 'metric_definition', 'drf_run_id',
                    'n_features', 'de_contrast', 'cosine_origin', 'reason'}
        if not required.issubset(table) or len(table) != metadata.get('output_rows'):
            raise ValueError('Missing or incomplete prediction-loss rows in {}'.format(path))
        expected_model = 'actual' if model == 'scLEMBAS' else 'CPA'
        for column, expected in [('author', author), ('model_type', expected_model), ('space', 'Full TF space'),
                                 ('loss_schema', LOSS_SCHEMA), ('metric_definition', DEFINITION),
                                 ('drf_run_id', reference_run_id), ('de_contrast', de_contrasts['condition'])]:
            if not table[column].eq(expected).all():
                raise ValueError('Incompatible prediction-loss {} in {}'.format(column, path))
        expected_grid = {(metric, mode) for metric in cpa_metrics for mode in feature_modes}
        if set(zip(table.metric, table.feature_mode)) != expected_grid or not table.fold.isin(range(5)).all():
            raise ValueError('Missing metric/feature modes or invalid folds in {}'.format(path))
        if set(table.fold) != set(range(5)):
            raise ValueError('Expected all five folds in {}'.format(path))
        if table.duplicated(['fold', 'group', 'metric', 'feature_mode']).any():
            raise ValueError('Duplicate prediction-loss rows in {}'.format(path))
        rank_rows = table.loc[table.metric.eq('Rank')]
        if (len(rank_rows) != 15 or not rank_rows.scoring_unit.eq('fold').all()
            or not rank_rows['group'].eq('fold_mean').all()
            or 'rank_grouping' not in table or not rank_rows.rank_grouping.eq('perturbation').all()
            or 'rank_aggregation' not in table or not rank_rows.rank_aggregation.eq('arithmetic_mean_per_fold').all()):
            raise ValueError('Expected original perturbation rank averaged within each of the five folds.')
        table['loss'] = pd.to_numeric(table.loss, errors='raise')
        table['reason'] = table.reason.fillna('')
        table['source_file'] = str(path)
        return table
    return read_prediction_scores(author, model)
