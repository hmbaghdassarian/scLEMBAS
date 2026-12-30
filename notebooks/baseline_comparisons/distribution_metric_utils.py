"""Shared condition-distribution scores, selectors and canonical prediction readers.

No comparisons or exploratory-cache reads occur in the loss-export functions.
"""
from pathlib import Path
import gc
import hashlib
import json
import pickle

import numpy as np
import pandas as pd

DISTRIBUTION_METRICS = ('EMD', 'EnergyMMD')
FEATURE_MODES = ('Global', 'Weighted', 'DE-filtered')
CONDITION_BASELINES = ('MLP', 'PerturbMean', 'ConditionLinear')
DISTRIBUTION_SCHEMA = 'condition_distribution_losses_v1'
DEFAULT_DE = dict(alpha=.05, effect_size=.15, fraction=.20, min_features=10,
                  effect_direction='both', rank_by='effect_size')


def make_distribution_loss(metric, device='auto', backend='auto'):
    import torch
    from geomloss import SamplesLoss
    from baseline_metric_utils import _metric_backend
    if metric not in DISTRIBUTION_METRICS:
        raise ValueError(metric)
    backend = _metric_backend(backend)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    loss = (SamplesLoss('sinkhorn', p=2, blur=.05, backend=backend) if metric == 'EMD'
            else SamplesLoss('energy', backend=backend)).to(device)

    def evaluate(actual, predicted):
        a, p = np.asarray(actual), np.asarray(predicted)
        if a.ndim != 2 or p.ndim != 2 or a.shape[1] != p.shape[1] or not len(a) or not len(p):
            raise ValueError('Expected nonempty cell-by-feature arrays with matching features.')
        if not np.isfinite(a).all() or not np.isfinite(p).all():
            raise ValueError('Nonfinite distribution input.')
        # Exact compression of a repeated unit-mass point measure, including
        # for the biased energy V-statistic; nominal counts remain in audits.
        if np.all(p == p[:1]):
            p = p[:1]
        if np.all(a == a[:1]):
            a = a[:1]
        dtype = np.result_type(a.dtype, p.dtype, np.float32)
        with torch.no_grad():
            at = torch.as_tensor(np.ascontiguousarray(a, dtype=dtype), device=device)
            pt = torch.as_tensor(np.ascontiguousarray(p, dtype=dtype), device=device)
            value = float(loss(pt, at).detach().cpu())
        if not np.isfinite(value):
            raise ValueError('Nonfinite distribution score.')
        return value
    return evaluate


def feature_selector(data, target_obs, author, fold, groupby, group, contrast,
                     audit=None, de_settings=None):
    """Exactly the canonical observed DE weighting/filtering, never model DE."""
    from baseline_metric_utils import grouped_reference_mask, get_de, get_weighting
    from cpa_comparison_utils import DATASETS, dense
    cfg = DATASETS[author]
    settings = dict(DEFAULT_DE if de_settings is None else de_settings)
    if settings['effect_direction'] != 'both' or settings['rank_by'] != 'effect_size':
        raise ValueError('The canonical distribution protocol uses both effect directions and effect-size ranking.')
    reference = grouped_reference_mask(data.obs, target_obs, contrast, author,
                                      cfg['cat_col'], cfg['pert_col'], 'CTRL')
    if not reference.any():
        return dict(weights=None, mask=None, reason='Selected DE contrast has no reference cells')
    de = get_de(dense(data[target_obs.index].X).astype(float), dense(data[reference].X).astype(float),
                data.var_names, settings['alpha'], 'effect_size')
    de['rank'] = np.arange(1, len(de)+1)
    de['weight'] = get_weighting(de.cliffs_delta)
    weights = de.set_index('features').loc[data.var_names, 'weight'].to_numpy(dtype=float)
    ordered = de.assign(abs_effect=de.cliffs_delta.abs()).sort_values(['abs_effect','rank'], ascending=[False,True])
    eligible = ordered.MWU_fdr.le(settings['alpha']) & ordered.abs_effect.ge(settings['effect_size'])
    chosen = ordered.loc[eligible, 'features'].iloc[:int(np.floor(settings['fraction']*data.n_vars))]
    mask = data.var_names.isin(chosen) if len(chosen) >= settings['min_features'] else None
    de['selected_for_DE_scoring'] = de.features.isin(chosen) if mask is not None else False
    if audit is not None:
        audit.append(de.assign(author=author, fold=fold, groupby=groupby, group=str(group),
                               de_contrast=contrast, n_target=len(target_obs), n_reference=int(reference.sum())))
    return dict(weights=weights, mask=mask, reason='')


def transform_arrays(actual, predicted, mode, selector):
    from cpa_comparison_utils import feature_transform
    if mode == 'Weighted' and selector['weights'] is None:
        return None
    transform = feature_transform(mode, selector, actual.shape[1])
    if transform is None:
        return None
    mask, scale = transform
    a, p = actual[:,mask], predicted[:,mask]
    if mode == 'Weighted':
        a, p = a*scale.astype(a.dtype), p*scale.astype(p.dtype)
    return a, p, int(mask.sum())


def condition_protocol(data_path):
    from baseline_metric_utils import read_reference_rankings
    rankings = read_reference_rankings(data_path=data_path)
    row = rankings.loc[rankings.is_main & rankings.grouping.eq('condition')].iloc[0]
    return dict(drf_run_id=str(row.run_id), delta_reference=row.delta_reference,
                de_contrast=row.de_contrast, reference_grouping='condition')


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def export_paths(data_path, author):
    return Path(data_path)/'processed'/f'{author}_condition_baseline_distribution_losses.csv'


def iter_condition_populations(data_path, author, models=('scLEMBAS',)+CONDITION_BASELINES):
    """Canonical artifacts only; source-barcode and feature alignment are mandatory."""
    from cpa_comparison_utils import (DATASETS, read_dataset, read_splits, load_sclembas_fold,
                                      align_prediction, read_adata, dense)
    from pseudobulk_utils import baseline_prediction_path, mlp_single_cell_prediction_path, load_mlp_single_cell_predictions
    root = Path(data_path)
    data = read_dataset(root, author)
    splits = read_splits(root, data, author)
    paths = [root/'processed'/DATASETS[author]['tf_file'], root/'processed'/f'{author}_5foldCV_splits.json',
             root/'processed'/f'{author}_scLEMBAS_model_predictions.pickle']
    with paths[-1].open('rb') as f:
        merged = pickle.load(f)
    for fold in range(5):
        split = splits[str(fold)]
        actual, sc = load_sclembas_fold(merged, data, split, fold, author)
        sources = list(paths)
        cpa = None
        if 'CPA' in models:
            path = root/'processed'/f'{author}_CPA_fold{fold}_prediction.h5ad'
            cpa = align_prediction(read_adata(path), sc, data, split, author)
            sources.append(path)
        profiles = {}
        for model in CONDITION_BASELINES:
            if model in models:
                path = Path(baseline_prediction_path(root,author,fold,model))
                frame = pd.read_csv(path,index_col=0)
                if not frame.index.is_unique or set(frame.columns) != set(data.var_names):
                    raise ValueError(f'Invalid {model} prediction CSV: {path}')
                if not set(split['test_barcodes']).issubset(frame.index):
                    raise ValueError(f'{model} lacks held-out rows; rerun baseline training including both Kang arms.')
                profiles[model] = frame.loc[split['test_barcodes'],data.var_names]
                sources.append(path)
        mlp = None
        if 'MLP' in models:
            path = Path(mlp_single_cell_prediction_path(root,author,fold))
            mlp = load_mlp_single_cell_predictions(path,data,split)
            sources += [path,path.with_suffix('.json'),path.with_suffix('.pt')]
        for condition in sorted(split['test_conds']):
            target = actual[actual.obs.condition.astype(str).eq(condition)]
            reference = sc[sc.obs.condition.astype(str).eq(condition)]
            n = len(reference)
            predictions = {}
            if 'scLEMBAS' in models:
                predictions['scLEMBAS'] = dense(reference.X)
            if 'CPA' in models:
                predictions['CPA'] = dense(cpa[cpa.obs.condition.astype(str).eq(condition)].X)
            for model, frame in profiles.items():
                labels = data.obs.loc[frame.index,'condition'].astype(str)
                point_rows = frame.loc[labels.eq(condition)].to_numpy()
                if not len(point_rows) or not np.isfinite(point_rows).all():
                    raise ValueError(f'Invalid {model}/{condition} point prediction.')
                if not np.allclose(point_rows,point_rows[:1],rtol=1e-6,atol=1e-7):
                    raise ValueError(f'{model} canonical CSV is not condition-constant.')
                if model == 'MLP':
                    entry = mlp[condition]
                    barcodes = reference.obs.vae_input_barcodes.astype(str).tolist()
                    lookup = pd.Index(entry['source_barcodes'])
                    if not lookup.is_unique or set(barcodes) != set(lookup):
                        raise ValueError('MLP/scLEMBAS source cells differ.')
                    cells = entry['prediction'][lookup.get_indexer(barcodes)]
                    np.testing.assert_allclose(cells.mean(axis=0), point_rows[0], rtol=1e-4, atol=1e-5,
                                               err_msg='MLP cell mean differs from canonical pseudobulk CSV; rerun training.')
                    predictions[model] = cells
                else:
                    predictions[model] = np.broadcast_to(point_rows[:1],(n,data.n_vars))
            if any(len(p)!=n for p in predictions.values()):
                raise ValueError('All model prediction sizes must match scLEMBAS.')
            yield dict(author=author, fold=fold, condition=condition, data=data, split=split,
                       observed=dense(target.X), observed_obs=target.obs.copy(), predictions=predictions,
                       inputs=[fingerprint(p) for p in sources], features=list(data.var_names))
        del actual,sc,cpa,mlp
    del merged,data
    gc.collect()


def export_condition_baseline_distributions(data_path, author, device='auto', backend='auto', de_settings=None):
    """Called by 00A; save individual losses only, with complete provenance."""
    settings = dict(DEFAULT_DE if de_settings is None else de_settings)
    protocol = condition_protocol(data_path)
    evaluators = {m:make_distribution_loss(m,device,backend) for m in DISTRIBUTION_METRICS}
    rows,audit,inputs = [],[],{}
    path = export_paths(data_path,author)
    path.parent.mkdir(parents=True,exist_ok=True)
    meta = dict(schema=DISTRIBUTION_SCHEMA,completed=False,author=author,de_settings=settings,**protocol)
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    for population in iter_condition_populations(data_path,author,models=CONDITION_BASELINES):
        fold,condition,data = population['fold'],population['condition'],population['data']
        print(f'{author} fold {fold} | distributions | {condition}',flush=True)
        for item in population['inputs']:
            inputs[item['path']] = item
        selector = feature_selector(data,population['observed_obs'],author,fold,'condition',condition,
                                    protocol['de_contrast'],audit,settings)
        for mode in FEATURE_MODES:
            for model,prediction in population['predictions'].items():
                arrays = transform_arrays(population['observed'],prediction,mode,selector)
                for metric,evaluate in evaluators.items():
                    value = evaluate(*arrays[:2]) if arrays is not None else np.nan
                    rows.append(dict(author=author,fold=fold,group=condition,scoring_unit='condition',
                        grouping='condition',metric=metric,feature_mode=mode,model_type=model,loss=value,
                        n_observed=len(population['observed']),n_predicted=len(prediction),
                        n_features=arrays[2] if arrays is not None else 0,
                        reason='' if arrays is not None else selector['reason'] or 'Insufficient DE features',
                        space='Full TF space',**protocol))
    scores = pd.DataFrame(rows)
    if scores.duplicated(['fold','group','model_type','metric','feature_mode']).any():
        raise ValueError('Duplicate distribution loss rows.')
    inputs.update({str(Path(p).resolve()):fingerprint(p) for p in [__file__,
                  Path(__file__).with_name('baseline_metric_utils.py'),Path(__file__).with_name('pseudobulk_utils.py'),
                  Path(__file__).with_name('cpa_comparison_utils.py'),
                  Path(data_path)/'processed/pseudobulk_DRF_rankings.csv']})
    for item in inputs.values():
        if fingerprint(item['path']) != item:
            raise ValueError('A distribution-loss input changed during calculation.')
    temporary = path.with_suffix('.tmp.csv');scores.to_csv(temporary,index=False);temporary.replace(path)
    if audit:
        pd.concat(audit,ignore_index=True).to_csv(path.with_name(path.stem+'_DE_audit.csv'),index=False)
    meta.update(completed=True,inputs=list(inputs.values()),output_rows=len(scores),
                metrics=list(DISTRIBUTION_METRICS),feature_modes=list(FEATURE_MODES),
                emd=dict(p=2,blur=.05,debias=True),energy_mmd='GeomLoss energy; half conventional energy distance',
                score_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    return scores


def load_condition_baseline_distributions(data_path, author, de_settings=None):
    path = export_paths(data_path,author)
    metadata = json.loads(path.with_suffix('.json').read_text())
    expected = condition_protocol(data_path)
    if (metadata.get('schema') != DISTRIBUTION_SCHEMA or metadata.get('completed') is not True or
        metadata.get('author') != author or metadata.get('de_settings') != dict(DEFAULT_DE if de_settings is None else de_settings) or
        any(metadata.get(k)!=v for k,v in expected.items()) or
        metadata.get('score_sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f'Stale/incomplete distribution export; rerun {author} 00A.')
    for item in metadata['inputs']:
        if fingerprint(item['path']) != item:
            raise ValueError(f'A source changed; rerun {author} 00A: '+item['path'])
    scores = pd.read_csv(path)
    if not scores.author.eq(author).all() or set(scores.fold)!=set(range(5)):
        raise ValueError('Expected this dataset and all five folds in the distribution export.')
    if len(scores)!=metadata['output_rows'] or scores.duplicated(['fold','group','model_type','metric','feature_mode']).any():
        raise ValueError('Incomplete/duplicate condition distribution scores.')
    grid = {(m,f,b) for m in DISTRIBUTION_METRICS for f in FEATURE_MODES for b in CONDITION_BASELINES}
    for _,g in scores.groupby(['fold','group']):
        if set(zip(g.metric,g.feature_mode,g.model_type)) != grid:
            raise ValueError('Missing model/metric/feature-mode distribution scores.')
    return scores
