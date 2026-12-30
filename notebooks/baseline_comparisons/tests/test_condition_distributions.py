"""CPU synthetic integration tests. Never read or write the user's analysis data.

Run: python notebooks/baseline_comparisons/tests/test_condition_distributions.py
"""
from pathlib import Path
import ast
import contextlib
import io
import json
import os
import pickle
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[1]
sys.path[:0]=[str(BASE),str(REPO/'notebooks'),str(REPO)]
os.environ.setdefault('MPLBACKEND','Agg')
import anndata as ad
import torch
from geomloss import SamplesLoss
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pseudobulk_utils as pb
import baseline_metric_utils as bm
import baseline_summary_utils as bs
import distribution_metric_utils as dm
import condition_analysis_utils as ca
from cpa_comparison_utils import DATASETS,dense,feature_transform,Settings,make_sinkhorn
torch.set_num_threads(1)


def make_fixture(root,author):
    rng=np.random.default_rng(42 if author=='Kang' else 43)
    cat,pert=DATASETS[author]['cat_col'],DATASETS[author]['pert_col']
    states=['CTRL','STIM'] if author=='Kang' else ['CTRL','P','Q','R']
    contexts=[f'C{i}' for i in range(10 if author=='Kang' else 4)]
    rows,values=[],[];features=[f'TF{i:02}' for i in range(60)][::-1]
    for i,ct in enumerate(contexts):
        mu=rng.normal(0,.4,60)+i*.06
        for j,state in enumerate(states):
            n=12+(3*i+2*j)%13
            shift=np.zeros(60)
            if state!='CTRL':shift[:30]=(1.1 if j%2 else -.9);shift[30:]=.7*j
            values.append(rng.normal(0,.3,(n,60))+mu+shift)
            rows += [{cat:ct,pert:state,'condition':ct+'^'+state} for _ in range(n)]
    obs=pd.DataFrame(rows,index=[f'{author}_{i}' for i in range(len(rows))])
    data=ad.AnnData(X=np.vstack(values).astype(np.float32),obs=obs,var=pd.DataFrame(index=features))
    data.write_h5ad(root/'processed'/DATASETS[author]['tf_file'])
    targets=sorted(set(data.obs.condition))
    if author=='McCauley':targets=[x for x in targets if not x.endswith('^CTRL')]
    splits={};merged={};native_sc=[];native_pb=[]
    for fold in range(5):
        test_conds=[c for i,c in enumerate(targets) if i%5==fold]
        mask=data.obs.condition.isin(test_conds)
        split=dict(train_barcodes=data.obs_names[~mask].tolist(),test_barcodes=data.obs_names[mask].tolist(),
                   train_conds=sorted(set(data.obs.loc[~mask,'condition'])),test_conds=test_conds)
        splits[str(fold)]=split
        sc_values=[];sc_rows=[]
        for condition in test_conds:
            ct,state=condition.split('^')
            source=ct+'^'+(('STIM' if state=='CTRL' else 'CTRL') if author=='Kang' else 'CTRL')
            sources=data[split['train_barcodes']][data[split['train_barcodes']].obs.condition.eq(source)]
            target_mean=data[data.obs.condition.eq(condition)].X.mean(axis=0)
            sc_values.append(sources.X-sources.X.mean(axis=0)+target_mean+.04)
            sc_rows.extend({cat:ct,pert:state,'condition':condition,'counterfactual_condition':source,
                            'vae_input_barcodes':b,'batch':'predicted'} for b in sources.obs_names)
        pred=ad.AnnData(X=np.vstack(sc_values),obs=pd.DataFrame(sc_rows,index=[f'{i}_predicted' for i in range(len(sc_rows))]),var=data.var.copy())
        actual=data[split['test_barcodes']].copy();actual.obs['batch']='actual'
        merged[f'none_{fold}']=ad.concat([actual,pred],join='outer')
        cpa=pred.copy();cpa.X=cpa.X+.06
        cpa.write_h5ad(root/'processed'/f'{author}_CPA_fold{fold}_prediction.h5ad')
        artifact=pb.mlp_single_cell_prediction_path(root,author,fold)
        frames=pb.fit_li_baseline_predictions(data,split,author,fold,cat,pert,'CTRL',
            ['MLP','PerturbMean','ConditionLinear'],seed=888,condition_include_control=(author=='Kang'),
            single_cell_output_path=artifact)
        for model,frame in frames.items():pb.save_baseline_prediction(frame,pb.baseline_prediction_path(root,author,fold,model))
        # Original fit parity on the first fold, using the source snapshot when supplied.
        if fold==0 and os.environ.get('SCLEMBAS_ORIGINAL_REPO'):
            source=Path(os.environ['SCLEMBAS_ORIGINAL_REPO'])/'notebooks/pseudobulk_utils.py'
            tree=ast.parse(source.read_text())
            defs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['fit_li_mlp','fit_li_baseline_predictions']]
            ns=dict(np=np,pd=pd,LinearRegression=LinearRegression,get_test_adata=pb.get_test_adata)
            exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),ns)
            old=ns['fit_li_baseline_predictions'](data,split,author,fold,cat,pert,'CTRL',
                  ['MLP','PerturbMean','ConditionLinear'],seed=888,condition_include_control=(author=='Kang'))
            for model in old:np.testing.assert_array_equal(old[model].to_numpy(),frames[model].to_numpy())
    (root/'processed'/f'{author}_5foldCV_splits.json').write_text(json.dumps(splits))
    with (root/'processed'/f'{author}_scLEMBAS_model_predictions.pickle').open('wb') as f:pickle.dump(merged,f)
    return data,splits


def native_condition_losses(root,author):
    cfg=DATASETS[author];sc_rows=[];pb_rows=[]
    populations=list(dm.iter_condition_populations(root,author))
    for fold in range(5):
        entries=[x for x in populations if x['fold']==fold]
        data=entries[0]['data'];features=data.var_names
        conditions=[x['condition'] for x in entries]
        actual=pd.DataFrame([x['observed'].mean(axis=0) for x in entries],index=conditions,columns=features)
        references=[];weights={};masks={}
        for pop in entries:
            condition=pop['condition']
            mask=bm.grouped_reference_mask(data.obs,pop['observed_obs'],'delta_A',author,cfg['cat_col'],cfg['pert_col'],'CTRL')
            references.append(dense(data[mask].X).mean(axis=0))
            selector=dm.feature_selector(data,pop['observed_obs'],author,fold,'condition',condition,'contrast_D')
            key=(fold,'condition',condition)
            weights[key]=pd.Series(selector['weights'],index=features)
            if selector['mask'] is not None:masks[key]=pd.Series(selector['mask'],index=features)
        reference=pd.DataFrame(references,index=conditions,columns=features)
        for model in ['scLEMBAS','MLP','PerturbMean','ConditionLinear']:
            prediction=pd.DataFrame([x['predictions'][model].mean(axis=0) for x in entries],index=conditions,columns=features)
            frame=pb.get_loss_scores(fold,'condition',actual,prediction,reference,(weights,masks),'contrast_D',
                 baseline='actual' if model=='scLEMBAS' else model,delta_reference='delta_A')
            frame=frame.assign(reference_protocol='primary',drf_run_id='synthetic')
            (sc_rows if model=='scLEMBAS' else pb_rows).append(frame)
    pd.concat(sc_rows).to_csv(pb.reference_loss_path(root,author,'scLEMBAS_model'),index=False)
    pd.concat(pb_rows).to_csv(pb.reference_loss_path(root,author,'psuedobulk_baseline',
                   'per_testgroup' if author=='Kang' else 'per_group'),index=False)


class ConditionDistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='condition_baseline_test_')
        cls.root=Path(cls.tmp.name);(cls.root/'processed').mkdir();(cls.root/'interim').mkdir()
        cls.fixtures={}
        ranks=[]
        for grouping in ['condition','perturbation','cell_type']:
            ranks.append(dict(grouping=grouping,pair='A/D',delta_reference='delta_A',de_contrast='contrast_D',
                rank=1,vote_share=1.,rank_eligible=True,is_main=True,run_complete=True,run_id='synthetic',
                reference_schema='datasetwide_direct_group_v2',profile_aggregation='pooled_cells_before_metric',
                selection_panel='exploratory_six_controls_three_drf',selection_run_id='synthetic',scoring_signature='synthetic',
                criteria='maximin_drf;median_drf;mean_drf',tie_rule='split_primary_ties',generation_mode='clean_final_six'))
        pd.DataFrame(ranks).to_csv(cls.root/'processed/pseudobulk_DRF_rankings.csv',index=False)
        for author in ['McCauley','Kang']:
            print('SYNTHETIC FIXTURE',author,flush=True)
            with contextlib.redirect_stderr(io.StringIO()):cls.fixtures[author]=make_fixture(cls.root,author)
            bm.export_comparison_losses(cls.root,author,'scLEMBAS',device='cpu',sinkhorn_backend='tensorized')
            bm.export_comparison_losses(cls.root,author,'CPA',device='cpu',sinkhorn_backend='tensorized')
            dm.export_condition_baseline_distributions(cls.root,author,device='cpu',backend='tensorized')
            native_condition_losses(cls.root,author)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_energy_definition_and_repeated_point(self):
        a=np.array([[0.,1.],[1.,0.],[2.,2.]])
        p=np.array([[.3,.5],[1.2,.4]])
        # GeomLoss stabilizes Euclidean distance at sqrt(1e-8), including
        # self-distances. Match that documented implementation numerically.
        distance=lambda x,y:np.maximum(cdist(x,y),1e-4)
        expected=distance(a,p).mean()-.5*distance(a,a).mean()-.5*distance(p,p).mean()
        self.assertAlmostEqual(dm.make_distribution_loss('EnergyMMD','cpu','tensorized')(a,p),expected,places=10)
        for metric in ['EMD','EnergyMMD']:
            loss=dm.make_distribution_loss(metric,'cpu','tensorized')
            point=p[:1];repeated=np.repeat(point,17,axis=0)
            raw=SamplesLoss('sinkhorn',p=2,blur=.05,backend='tensorized') if metric=='EMD' else SamplesLoss('energy',backend='tensorized')
            self.assertAlmostEqual(loss(a,repeated),float(raw(torch.tensor(repeated),torch.tensor(a))),places=9)
            self.assertAlmostEqual(loss(a,point),loss(a,repeated),places=9)
        old=make_sinkhorn(Settings(device='cpu',sinkhorn_backend='tensorized'))
        self.assertAlmostEqual(old(a,p),dm.make_distribution_loss('EMD','cpu','tensorized')(a,p),places=10)

    def test_artifact_alignment_and_original_selector_parity(self):
        for author in self.fixtures:
            for pop in dm.iter_condition_populations(self.root,author):
                for values in pop['predictions'].values():self.assertEqual(len(values),len(pop['predictions']['scLEMBAS']))
                self.assertGreater(np.unique(pop['predictions']['MLP'],axis=0).shape[0],1)
                for model in ['PerturbMean','ConditionLinear']:
                    self.assertEqual(np.unique(pop['predictions'][model],axis=0).shape[0],1)
                selector=dm.feature_selector(pop['data'],pop['observed_obs'],author,pop['fold'],'condition',pop['condition'],'contrast_D')
                if os.environ.get('SCLEMBAS_ORIGINAL_REPO'):
                    original=Path(os.environ['SCLEMBAS_ORIGINAL_REPO'])/'notebooks/baseline_metric_utils.py'
                    tree=ast.parse(original.read_text())
                    outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='export_comparison_losses')
                    fn=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='fresh_feature_selector')
                    ns=dict(DATASETS=DATASETS,dense=dense,grouped_reference_mask=bm.grouped_reference_mask,
                        get_de=bm.get_de,get_weighting=bm.get_weighting,np=np,de_alpha=.05,de_effect_size=.15,
                        de_fraction=.2,de_min_features=10)
                    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(original),'exec'),ns)
                    old=ns['fresh_feature_selector'](pop['data'],pop['observed_obs'],author,pop['fold'],'condition',pop['condition'],'contrast_D',[])
                    np.testing.assert_array_equal(old['weights'],selector['weights'])
                    np.testing.assert_array_equal(old['mask'],selector['mask'])

    def test_exports_statistics_and_counts(self):
        scores=ca.load_condition_distribution_scores(self.root,['McCauley','Kang'])
        results=ca.summarize_condition_distributions(scores)
        self.assertEqual(len(results),24)
        self.assertTrue(results.family_n_p.eq(3).all())
        self.assertNotIn('Global',set(results.feature_mode))
        for author in self.fixtures:
            sc=bm.load_comparison_losses(self.root,author,'scLEMBAS')
            cpa=bm.load_comparison_losses(self.root,author,'CPA')
            combined=bs.combine_prediction_scores(sc,cpa)
            summary=bs.summarize_prediction_scores(combined,test_type='two-sided')
            self.assertEqual(len(summary),12)
            self.assertEqual(set(summary.metric),{'EMD','EnergyMMD','Rank','Cosine residual'})
            self.assertTrue(summary[summary.metric.eq('EnergyMMD')].family_n_p.eq(3).all())
        points,correlations,sentences=ca.training_count_associations(self.root,['McCauley','Kang'])
        self.assertEqual(set(points.support),{'same_perturbation','same_cell_type'})
        self.assertEqual(len(correlations),16)
        self.assertEqual(len(sentences),16)
        for _,row in points.iterrows():
            data,splits=self.fixtures[row.author];split=splits[str(row.fold)]
            train=data.obs.loc[split['train_barcodes']];ct,state=row.condition.split('^');cfg=DATASETS[row.author]
            expected=int(train[cfg['pert_col']].eq(state).sum()) if row.support=='same_perturbation' else int(train[cfg['cat_col']].eq(ct).sum())
            self.assertEqual(row.n_training_cells,expected)

    def test_main_summary_configuration_and_cpa_mmd(self):
        previous={name:os.environ.get(name) for name in ['SCLEMBAS_DATA_PATH','SCLEMBAS_REPO']}
        os.environ.update(SCLEMBAS_DATA_PATH=str(self.root),SCLEMBAS_REPO=str(REPO))
        try:
            notebook=json.loads((BASE/'01_baseline_lollipop_summary.ipynb').read_text())
            namespace={'__name__':'__main__','display':lambda *args,**kwargs:None}
            # Exercise the relocated setup from an empty kernel, the unchanged
            # plotting helpers, and the updated CPA calculation/plot sections.
            for i in [1,2,4,7,14,15]:
                source=''.join(notebook['cells'][i]['source']).replace("image_formats = ['png', 'pdf', 'svg']","image_formats = ['png']")
                exec(compile(source,f'main_summary:cell{i}','exec'),namespace)
            result=namespace['cpa_comparisons']
            self.assertEqual(len(result),24)
            self.assertEqual(len(result[result.metric.eq('EnergyMMD')]),6)
            self.assertTrue(result.test_type.eq('two-sided').all())
        finally:
            plt.close('all')
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value

    def test_legacy_cpa_mmd_full_and_pls_export(self):
        from sklearn.cross_decomposition import PLSRegression
        from cpa_comparison_utils import read_dataset,read_splits,load_sclembas_fold,read_adata
        for author in self.fixtures:
            prefix=('Kang_2017/05_assess_predictions' if author=='Kang' else 'McCauley_2024/06_assess_predictions')
            notebook=json.loads((REPO/'notebooks'/prefix/'01_test_accuracy/01C_cpa_comparison.ipynb').read_text())
            cell=next(c for c in notebook['cells'] if 'legacy_energy_mmd_export' in c.get('metadata',{}).get('tags',[]))
            data=read_dataset(self.root,author);splits=read_splits(self.root,data,author)
            with (self.root/'processed'/f'{author}_scLEMBAS_model_predictions.pickle').open('rb') as f:merged=pickle.load(f)
            cpa={fold:read_adata(self.root/'processed'/f'{author}_CPA_fold{fold}_prediction.h5ad') for fold in range(5)}
            latent={}
            for fold in range(5):
                actual=data[splits[str(fold)]['test_barcodes']]
                latent[fold]=PLSRegression(n_components=2).fit(actual.X,np.arange(actual.n_obs)[:,None]%3)
            ns=dict(data_path=self.root,author=author,np=np,pd=pd,Path=Path,n_folds=5,merged_adatas=merged,
                predictions_cpa=cpa,cspm_=latent,spaces=['Full Feature Space','Test Condition Specific PLS Space'],
                load_test_tfadata=lambda fold,merged:load_sclembas_fold(merged,data,splits[str(fold)],fold,author),
                get_split=lambda fold,author:splits[str(fold)])
            previous=os.environ.get('SCLEMBAS_REPO');os.environ['SCLEMBAS_REPO']=str(REPO)
            try:exec(compile(''.join(cell['source']),'legacy_cpa_energy_export','exec'),ns)
            finally:
                if previous is None:os.environ.pop('SCLEMBAS_REPO',None)
                else:os.environ['SCLEMBAS_REPO']=previous
            exported=pd.read_csv(self.root/'processed'/f'{author}_CPA_scLEMBAS_MMD_losses.csv')
            self.assertEqual(len(exported),20)
            self.assertTrue(np.isfinite(exported['Mean EnergyMMD Loss']).all())

    def test_new_notebook_restart_run_all(self):
        previous={name:os.environ.get(name) for name in ['SCLEMBAS_DATA_PATH','SCLEMBAS_REPO']}
        os.environ.update(SCLEMBAS_DATA_PATH=str(self.root),SCLEMBAS_REPO=str(REPO))
        try:
            notebook=json.loads((BASE/'02_condition_deeper_exploration.ipynb').read_text())
            namespace={'__name__':'__main__','display':lambda *args,**kwargs:None}
            for i,cell in enumerate(notebook['cells']):
                if cell['cell_type']!='code':continue
                source=''.join(cell['source']).replace('positive_control_repeats = 20','positive_control_repeats = 2').replace("image_formats = ['png', 'pdf', 'svg']","image_formats = ['png']")
                print('EXECUTE CLEAN NOTEBOOK CELL',i,flush=True)
                exec(compile(source,f'condition_deeper_exploration:cell{i}','exec'),namespace)
            output=self.root/'processed/condition_deeper_exploration'
            self.assertTrue(json.loads((output/'manifest.json').read_text())['completed'])
            calibration=namespace['positive_control_splits']
            self.assertTrue(calibration.samples_disjoint.all())
            self.assertTrue(namespace['positive_control_statistics'].family_n_p.eq(5).all())
            self.assertEqual(set(calibration.model_type),{'ObservedSplit','scLEMBAS','MLP','PerturbMean','ConditionLinear','CPA'})
            self.assertTrue((self.root/'figures/condition_deeper_exploration/positive_control_lollipop.png').is_file())
            self.assertTrue((self.root/'figures/condition_deeper_exploration/condition_distribution_lollipop.png').is_file())
            if os.environ.get('SCLEMBAS_TEST_FIGURE_DIR'):
                import shutil
                destination=Path(os.environ['SCLEMBAS_TEST_FIGURE_DIR']);destination.mkdir(parents=True,exist_ok=True)
                for image in (self.root/'figures/condition_deeper_exploration').glob('*.png'):
                    shutil.copyfile(image,destination/image.name)
        finally:
            plt.close('all')
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value

    def test_stale_model_artifact_is_rejected(self):
        data,split=self.fixtures['Kang'];split=split['0']
        path=Path(pb.mlp_single_cell_prediction_path(self.root,'Kang',0))
        self.assertTrue(pb.mlp_single_cell_prediction_matches(path,data,split))
        changed=data.copy();changed.X[0,0]+=1
        # Choose a guaranteed training cell rather than a potentially held-out one.
        changed.X[data.obs_names.get_loc(split['train_barcodes'][0]),0]+=1
        self.assertFalse(pb.mlp_single_cell_prediction_matches(path,changed,split))


if __name__=='__main__':unittest.main(verbosity=2)
