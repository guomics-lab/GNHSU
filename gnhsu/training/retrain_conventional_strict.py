"""Regenerate the Conventional strict component from the delivered candidate recipe.

Two independent fits are compared. The historical stack is not overwritten.
Validation Pearson, followed by MAE, selects candidates exactly as in the source.
Test predictions are reporting outputs only; they do not select a candidate.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path

from gnhsu.common.integrity import sha256 as sha
import importlib.metadata,json
import joblib,numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error,r2_score
from threadpoolctl import threadpool_limits
from gnhsu.training.delivered_strict_candidates import model_candidates

from gnhsu.common.paths import ROOT
from gnhsu.datasets.model_inputs import replay_split_paths
OUT=ROOT/'retraining_20261126'

def metrics(y,p):
    return {'Pearson':float(np.corrcoef(y,p)[0,1]),'MAE':float(mean_absolute_error(y,p)),'R2':float(r2_score(y,p))}

def main():
    OUT.mkdir(exist_ok=True)
    registry=json.loads((ROOT/'models/MODEL_REGISTRY.json').read_text())['models']
    entry=next(x for x in registry if x['organ']=='conventional')
    features=list(entry['legacy_features'])
    if len(features)!=2391 or features[-1]!='Gender':raise RuntimeError('Unexpected full panel input order')
    files = replay_split_paths()
    data={s:pd.read_csv(p) for s,p in files.items()}
    source_meta=json.loads((ROOT/'audit/STRICT_TRAINING_SOURCE.json').read_text())
    models=model_candidates(len(features))
    plan={'scope':'Conventional/protein_gender strict component only','status':'new regenerated branch, not the missing historical XGBoost artifact','source_recipe':source_meta,'features':features,'candidate_names':list(models),'candidate_parameters':{n:repr(m) for n,m in models.items()},'train_rows':len(data['train']),'selection':'validation Pearson descending, MAE ascending','test_used_for_selection':False,'replicate_fits':2,'data_sha256':{s:sha(p) for s,p in files.items()},'code_sha256':sha(Path(__file__)),'candidate_code_sha256':sha(ROOT/'gnhsu/training/delivered_strict_candidates.py'),'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','scipy','joblib']}}
    path=OUT/'TRAIN_PLAN.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise RuntimeError('Existing training plan differs; refusing to overwrite')
    path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    imputer=SimpleImputer(strategy='median');X={'train':imputer.fit_transform(data['train'][features])}
    for s in ['val','test']:X[s]=imputer.transform(data[s][features])
    y={s:frame.Age.to_numpy(float) for s,frame in data.items()}
    candidates=[];trained={};allpred={}
    with threadpool_limits(limits=1):
        for name,base in models.items():
            model=clone(base).fit(X['train'],y['train']);pred={s:np.asarray(model.predict(X[s]),float).ravel() for s in X}
            if not all(np.isfinite(p).all() for p in pred.values()):raise RuntimeError('Non-finite prediction')
            row={'model':name}
            for s in X:row.update({s+'_'+k:v for k,v in metrics(y[s],pred[s]).items()})
            candidates.append(row);trained[name]=model;allpred[name]=pred
            print(f'Trained {name}: validation r={row["val_Pearson"]:.10f}, MAE={row["val_MAE"]:.10f}',flush=True)
    table=pd.DataFrame(candidates).sort_values(['val_Pearson','val_MAE'],ascending=[False,True]);table.to_csv(OUT/'candidate_metrics.csv',index=False)
    selected=str(table.iloc[0].model);pred=allpred[selected]
    bundle={'imputer':imputer,'features':features,'model':trained[selected],'selected_model':selected}
    model_path=OUT/'selected_model.joblib';joblib.dump(bundle,model_path)
    restored=joblib.load(model_path)
    with threadpool_limits(limits=1):replica=clone(models[selected]).fit(X['train'],y['train'])
    historical=ROOT/'models/three_source_stack/conventional/protein_gender/sources/source_predictions/current_strict_predictions.csv'
    old=pd.read_csv(historical,dtype={'sid1':str});rows=[];outputs=[]
    for s,frame in data.items():
        z=restored['imputer'].transform(frame[features]);loaded=np.asarray(restored['model'].predict(z),float).ravel();repeat=np.asarray(replica.predict(X[s]),float).ravel()
        expected=frame.sid1.astype(str).map(old[old.split.eq(s)].set_index('sid1').y_pred).to_numpy(float)
        if not np.isfinite(expected).all():raise RuntimeError('Historical comparison is not fully aligned')
        rows.append({'split':s,'n':len(frame),'selected_model':selected,'serialization_max_abs_error':float(np.max(np.abs(loaded-pred[s]))),'independent_refit_max_abs_error':float(np.max(np.abs(repeat-pred[s]))),'historical_strict_max_abs_difference':float(np.max(np.abs(pred[s]-expected))),**metrics(y[s],pred[s])})
        outputs.append(pd.DataFrame({'sid1':frame.sid1,'y_true':y[s],'y_pred':pred[s],'Gender':frame.Gender,'Organ':'conventional','group':'protein_gender','selected_model':selected,'split':s}))
    result=pd.DataFrame(rows);result.to_csv(OUT/'RETRAINING_COMPARISON.csv',index=False);pd.concat(outputs,ignore_index=True).to_csv(OUT/'regenerated_strict_predictions.csv',index=False)
    final=[]
    stack=ROOT/'models/three_source_stack/conventional/protein_gender';weights=json.loads((stack/'weights.json').read_text())
    for s,frame in data.items():
        values={}
        for component in ['plot260506','stats260629_optimized']:
            src=pd.read_csv(stack/'sources/source_predictions'/f'{component}_predictions.csv',dtype={'sid1':str});values[component]=frame.sid1.astype(str).map(src.drop_duplicates('sid1').set_index('sid1').y_pred).to_numpy(float)
        new=weights['w_plot260506']*values['plot260506']+weights['w_stats260629_optimized']*values['stats260629_optimized']+weights['w_current_strict']*pred[s]
        final.append(pd.DataFrame({'sid1':frame.sid1,'y_true':y[s],'y_pred':new,'Gender':frame.Gender,'Organ':'conventional','group':'protein_gender','split':s}))
    previous=pd.read_csv(ROOT/'results/frozen/reproduced_predictions.csv');combined=pd.concat([previous[previous.Organ.ne('conventional')],*final],ignore_index=True);combined.to_csv(OUT/'regenerated_final15_predictions.csv',index=False)
    audit={'selected_model':selected,'model_path':model_path.relative_to(ROOT).as_posix(),'model_sha256':sha(model_path),'candidate_count':len(models),'training_plan_sha256':sha(path),'same_model_after_reload':bool((result.serialization_max_abs_error==0).all()),'same_model_after_independent_refit':bool((result.independent_refit_max_abs_error==0).all()),'historical_strict_predictions_reproduced_within_1e_5':bool((result.historical_strict_max_abs_difference<=1e-5).all()),'historical_artifacts_overwritten':False,'test_used_for_selection':False,'comparison':rows,'status':'regenerated_reproducible_but_historical_equivalence_requires_comparison'}
    (OUT/'RETRAINING_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':main()
