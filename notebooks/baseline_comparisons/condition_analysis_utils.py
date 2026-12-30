"""Fresh condition-level statistics and positive-control analysis.

Ordinary model losses are read from canonical exports. Only the independent
real-cell calibration computes distribution losses in the downstream notebook.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

from baseline_summary_utils import paired_statistics, correct_statistics
from distribution_metric_utils import (DISTRIBUTION_METRICS, FEATURE_MODES, CONDITION_BASELINES,
    DEFAULT_DE, condition_protocol, feature_selector, transform_arrays, make_distribution_loss,
    iter_condition_populations, load_condition_baseline_distributions, fingerprint)


def _correct_per_feature(table, correction, fdr_alpha=.10, test_type='two-sided', loss_source='pertestgroup'):
    # The existing across-model correction uses metric as a key. Run each
    # feature mode separately, preserving the native metric-specific families.
    return pd.concat([correct_statistics(g,correction,fdr_alpha,.05,loss_source,test_type)
                      for _,g in table.groupby('feature_mode',sort=False)],ignore_index=True)


def load_condition_distribution_scores(data_path, authors, de_settings=None):
    from baseline_metric_utils import load_comparison_losses
    rows = []
    for author in authors:
        sc = load_comparison_losses(data_path,author,'scLEMBAS',de_settings)
        rows.append(sc[sc.metric.isin(DISTRIBUTION_METRICS)].copy())
        rows.append(load_condition_baseline_distributions(data_path,author,de_settings))
    scores = pd.concat(rows,ignore_index=True)
    if scores.duplicated(['author','fold','group','model_type','metric','feature_mode']).any():
        raise ValueError('Duplicate condition distribution scores.')
    return scores


def summarize_condition_distributions(scores, fdr_alpha=.10, test_type='two-sided', loss_source='pertestgroup'):
    rows=[]
    selected=scores[scores.feature_mode.isin(['Weighted','DE-filtered'])]
    for (author,metric,mode),g in selected.groupby(['author','metric','feature_mode'],sort=False):
        for model in CONDITION_BASELINES:
            result=paired_statistics(g[g.model_type.isin(['actual',model])],model,False,loss_source,test_type)
            result.update(author=author,comparison='Condition distributions',baseline=model,grouping='condition',
                          scoring_unit='condition',metric=metric,metric_family=metric,feature_mode=mode)
            rows.append(result)
    return _correct_per_feature(pd.DataFrame(rows),'across_models',fdr_alpha,test_type,loss_source)


def positive_control_analysis(data_path, authors, output_dir, repeats=20, seed=888,
                              de_settings=None, device='auto', backend='auto'):
    """Matched-count disjoint A/B splits, with the fixed canonical DE selector."""
    from baseline_metric_utils import load_comparison_losses
    settings=dict(DEFAULT_DE if de_settings is None else de_settings)
    if repeats<1:raise ValueError('At least one positive-control repetition is required.')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    models=('scLEMBAS','MLP','PerturbMean','ConditionLinear','CPA')
    evaluators={m:make_distribution_loss(m,device,backend) for m in DISTRIBUTION_METRICS}
    raw,audit,inventory=[],[],{}
    meta=dict(completed=False,repeats=repeats,seed=seed,de_settings=settings,models=models,
              technical_cell_splits=True,independent_biological_replicates=False)
    (out/'positive_control_manifest.json').write_text(json.dumps(meta,indent=2))
    for author in authors:
        # Validate canonical model-score exports before computing a new control.
        load_comparison_losses(data_path,author,'scLEMBAS',settings)
        load_comparison_losses(data_path,author,'CPA',settings)
        load_condition_baseline_distributions(data_path,author,settings)
        protocol=condition_protocol(data_path)
        for pop in iter_condition_populations(data_path,author,models=models):
            condition,fold=pop['condition'],pop['fold']
            for item in pop['inputs']:inventory[item['path']]=item
            a=pop['observed'];n=min(len(a)//2,min(map(len,pop['predictions'].values())))
            if n<2:raise ValueError('Too few cells for disjoint positive-control samples: '+condition)
            selector=feature_selector(pop['data'],pop['observed_obs'],author,fold,'condition',condition,
                                      protocol['de_contrast'],audit,settings)
            print(f'{author} fold {fold} | positive control | {condition} | {n} cells per population',flush=True)
            for repeat in range(repeats):
                key=hashlib.sha256(json.dumps((author,condition,'calibration',repeat)).encode()).hexdigest()
                rng=np.random.default_rng(seed+int(key[:8],16))
                ids=rng.permutation(len(a))[:2*n]
                reference,evaluation=a[ids[:n]],a[ids[n:]]
                selected={count:rng.choice(count,n,replace=False) for count in sorted({len(p) for p in pop['predictions'].values()})}
                predictions={'ObservedSplit':reference}
                predictions.update({name:p[selected[len(p)]] for name,p in pop['predictions'].items()})
                for mode in FEATURE_MODES:
                    for model,prediction in predictions.items():
                        arrays=transform_arrays(evaluation,prediction,mode,selector)
                        for metric,evaluate in evaluators.items():
                            raw.append(dict(author=author,fold=fold,group=condition,repeat=repeat,
                                model_type=model,metric=metric,feature_mode=mode,
                                loss=evaluate(*arrays[:2]) if arrays is not None else np.nan,
                                reason='' if arrays is not None else selector['reason'] or 'Insufficient DE features',
                                n_per_population=n,n_observed_total=len(a),
                                n_predicted_total=len(pop['predictions'][model]) if model!='ObservedSplit' else n,
                                samples_disjoint=True,**protocol))
                if (repeat+1)%max(1,repeats//4)==0:
                    print(f'  split {repeat+1}/{repeats}',flush=True)
            pd.DataFrame(raw).to_csv(out/'positive_control_split_losses.csv',index=False)
    raw=pd.DataFrame(raw)
    means=raw.groupby(['author','fold','group','model_type','metric','feature_mode'],sort=False,dropna=False).loss.mean().reset_index()
    means.to_csv(out/'positive_control_condition_losses.csv',index=False)
    if audit:pd.concat(audit,ignore_index=True).to_csv(out/'positive_control_feature_audit.csv',index=False)
    for author in authors:
        item=fingerprint(Path(data_path)/'processed/pseudobulk_DRF_rankings.csv');inventory[item['path']]=item
    for file in [__file__,Path(__file__).with_name('distribution_metric_utils.py'),
                 Path(__file__).with_name('baseline_metric_utils.py'),
                 Path(__file__).with_name('cpa_comparison_utils.py'),
                 Path(__file__).with_name('pseudobulk_utils.py')]:
        item=fingerprint(file);inventory[item['path']]=item
    for item in inventory.values():
        if fingerprint(item['path'])!=item:raise ValueError('A calibration input changed during calculation.')
    meta.update(completed=True,inputs=list(inventory.values()),conditions=means[['author','fold','group']].drop_duplicates().to_dict('records'),
                real_samples='disjoint within-condition technical splits; fixed full-condition observed selector',
                fdr_family='five evaluated models within dataset/metric/feature_mode')
    (out/'positive_control_manifest.json').write_text(json.dumps(meta,indent=2))
    return raw,means


def summarize_positive_control(scores,fdr_alpha=.10,test_type='two-sided',loss_source='pertestgroup'):
    rows=[]
    models=['scLEMBAS','MLP','PerturbMean','ConditionLinear','CPA']
    for (author,metric,mode),g in scores.groupby(['author','metric','feature_mode'],sort=False):
        for model in models:
            frame=g[g.model_type.isin(['ObservedSplit',model])].copy()
            frame['model_type']=frame.model_type.replace({'ObservedSplit':'actual'})
            result=paired_statistics(frame,model,False,loss_source,test_type)
            result.update(author=author,comparison='Independent real cells',baseline=model,grouping='condition',
                          scoring_unit='condition',metric=metric,metric_family=metric,feature_mode=mode,
                          positive_effect_favors='Independent real cells')
            rows.append(result)
    return _correct_per_feature(pd.DataFrame(rows),'across_models',fdr_alpha,test_type,loss_source)


def training_count_associations(data_path,authors,de_settings=None,fdr_alpha=.10):
    """Observed TRAINING barcodes: same perturbation and same cell type separately."""
    from cpa_comparison_utils import read_dataset,read_splits,DATASETS
    from pseudobulk_utils import reference_loss_path,validate_reference_losses,baseline_model_type
    points=[]
    for author in authors:
        data=read_dataset(data_path,author);splits=read_splits(data_path,data,author);cfg=DATASETS[author]
        protocol=condition_protocol(data_path)
        frames=[]
        for owner,model,suffix in [('scLEMBAS_model','actual','per_testgroup'),
             ('psuedobulk_baseline',baseline_model_type('MLP'),'per_testgroup' if author=='Kang' else 'per_group')]:
            path=reference_loss_path(data_path,author,owner,suffix,variant='primary')
            frame=pd.read_csv(path,dtype={'group':str});validate_reference_losses(frame,data_path=data_path)
            frame=frame[frame['groupby'].eq('condition') & frame.model_type.eq(model)].copy()
            frame['metric']=frame.loss_type.str.replace(r'_condition$','',regex=True)
            frame=frame[frame.metric.isin(['WMSE','RMSEDE'])]
            if not frame.de_contrast.eq(protocol['de_contrast']).all():
                raise ValueError('NN errors use an incompatible condition DE contrast.')
            frame['model']='scLEMBAS' if model=='actual' else 'MLP'
            frames.append(frame)
        errors=pd.concat(frames,ignore_index=True)
        if errors.duplicated(['fold','group','model','metric']).any():raise ValueError('Duplicate NN errors.')
        for fold in range(5):
            split=splits[str(fold)];train=data.obs.loc[split['train_barcodes']]
            for condition in split['test_conds']:
                context,state=condition.split('^',1)
                if train.condition.astype(str).eq(condition).any():raise ValueError('A held-out condition leaked into training.')
                counts={'same_perturbation':int(train[cfg['pert_col']].astype(str).eq(state).sum()),
                        'same_cell_type':int(train[cfg['cat_col']].astype(str).eq(context).sum())}
                g=errors[errors.fold.eq(fold) & errors['group'].eq(condition)]
                if set(zip(g.model,g.metric))!={(m,e) for m in ['scLEMBAS','MLP'] for e in ['WMSE','RMSEDE']}:
                    raise ValueError('Missing held-out NN profile errors.')
                for _,row in g.iterrows():
                    for support,count in counts.items():
                        points.append(dict(author=author,fold=fold,condition=condition,model=row.model,metric=row.metric,
                                           support=support,n_training_cells=count,loss=row.loss,
                                           n_training_total=len(train),**protocol))
    points=pd.DataFrame(points);rows=[]
    for key,g in points.groupby(['author','model','metric','support'],sort=False):
        usable=g[np.isfinite(g.loss) & np.isfinite(g.n_training_cells)]
        rho,p=np.nan,np.nan
        if len(usable)>=3 and usable.n_training_cells.nunique()>1 and usable.loss.nunique()>1:
            rho,p=stats.spearmanr(usable.n_training_cells,usable.loss)
        rows.append(dict(zip(['author','model','metric','support'],key),n_conditions=len(usable),rho=rho,pval=p))
    results=pd.DataFrame(rows);results['bh_fdr']=np.nan
    for _,ix in results.groupby(['author','metric']).groups.items():
        valid=results.loc[ix,'pval'].dropna()
        if len(valid):results.loc[valid.index,'bh_fdr']=stats.false_discovery_control(valid.to_numpy(),method='bh')
    sentences=[]
    for _,row in results.iterrows():
        label='weighted MSE' if row.metric=='WMSE' else 'DE-filtered RMSE'
        support='the same perturbation/state' if row.support=='same_perturbation' else 'the same cell type'
        direction='negative' if row.rho<0 else 'positive' if row.rho>0 else 'zero'
        sentence=(f'Across {row.n_conditions} held-out {row.author} conditions, {row.model} {label} showed an estimated '
                  f'{direction} association with the number of training cells sharing {support} '
                  f'(Spearman rho={row.rho:.3f}, two-sided p={row.pval:.3g}, BH q={row.bh_fdr:.3g}).')
        if not np.isfinite(row.rho):sentence=f'{row.author} / {row.model} / {label} / {support}: correlation unavailable.'
        elif row.bh_fdr>fdr_alpha:sentence+=f' This association did not meet the prespecified q <= {fdr_alpha:g} threshold.'
        sentences.append(sentence)
    return points,results,sentences


def plot_lollipops(comparisons,models,panels,title,positive_label):
    """The main summary's colors, offsets, paired effects and significance fill."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors={'McCauley':'#0072B2','Kang':'#D55E00'}
    markers={'McCauley':'o','Kang':'D'};offsets={'McCauley':-.14,'Kang':.14}
    labels={'ConditionLinear':'Condition Linear','EnergyMMD':'Energy-MMD'}
    ncols=3 if len(panels)==6 else 2
    nrows=int(np.ceil(len(panels)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(4.5*ncols,2.2+1.05*len(models)*nrows),squeeze=False,constrained_layout=True)
    for ax,(metric,mode) in zip(axes.flat,panels):
        subset=comparisons[comparisons.metric.eq(metric)&comparisons.feature_mode.eq(mode)]
        finite=subset.d_gain.to_numpy(dtype=float);finite=finite[np.isfinite(finite)]
        limit=max(.5,np.max(np.abs(finite))*1.15) if len(finite) else 1.
        for i,model in enumerate(models):
            for author in ['McCauley','Kang']:
                g=subset[subset.author.eq(author)&subset.baseline.eq(model)]
                if len(g)!=1:raise ValueError('Missing/duplicate lollipop comparison.')
                row=g.iloc[0];x=row.d_gain;y=i+offsets[author]
                if np.isnan(x):ax.scatter(0,y,marker='x',color='#999999');continue
                plotted=np.sign(x)*min(abs(x),limit*.96)
                ax.hlines(y,0,plotted,color=colors[author],alpha=.55,lw=1.8)
                ax.scatter(plotted,y,s=66,marker=markers[author] if np.isfinite(x) else ('>' if x>0 else '<'),
                           facecolor=colors[author] if row.is_significant else 'white',edgecolor=colors[author],lw=1.5,zorder=3)
        ax.axvline(0,color='#777777',lw=.9);ax.set_xlim(-limit,limit)
        ax.set_yticks(range(len(models)),[labels.get(m,m) for m in models]);ax.invert_yaxis()
        ax.set_title(f'{labels.get(metric,metric)} | {mode}');ax.grid(axis='x',alpha=.15)
        ax.set_xlabel('Paired standardized gain\nPositive favors '+positive_label)
        ax.spines[['top','right']].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:ax.set_visible(False)
    handles=[Line2D([],[],color=colors[a],marker=markers[a],lw=0,label=a) for a in colors]
    handles += [Line2D([],[],color='#555555',marker='o',lw=0,label='Filled: significant',markerfacecolor='#555555'),
                Line2D([],[],color='#555555',marker='o',lw=0,label='Open: nonsignificant',markerfacecolor='white')]
    fig.suptitle(title);fig.legend(handles=handles,loc='outside lower center',ncol=4,frameon=False)
    return fig
