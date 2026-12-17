"""Separate early sales-tier classification using measured AccTEMPO ingredients.

Uses Appendix A/B equations, adapted to 13-week retail histories and three
masked recurrent probes. This is not an AccTEMPO score of sales regression.
"""
from __future__ import annotations
import copy
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,confusion_matrix,matthews_corrcoef,cohen_kappa_score,roc_auc_score
from src.workflow.features import KEYS,TARGET
from src.workflow.io import csv_write,json_write
from src.workflow.quality import acc_tempo
from src.workflow.tabm_adapter import torch_runtime


def phase_prefix(values,fraction):
    if not 0<fraction<=1:raise ValueError('Invalid phase fraction')
    length=max(1,int(np.floor(values.shape[1]*fraction)))
    return np.asarray(values)[:,:length].copy()


def fit_tier_edges(target,train_mask):
    y=np.asarray(target,dtype=float);known=np.asarray(train_mask,dtype=bool)&np.isfinite(y)
    if not known.any():raise ValueError('No known Train labels for auxiliary tiers')
    cuts=np.quantile(y[known],[1/3,2/3])
    if cuts[0]>=cuts[1]:raise ValueError('Training target cannot support three distinct tiers')
    return cuts


def tier_labels(target,edges):
    y=np.asarray(target,dtype=float);labels=np.full(len(y),-1,dtype=int)
    valid=np.isfinite(y);labels[valid]=np.searchsorted(edges,y[valid],side='right')
    return labels


def numerical_sanity(probabilities):
    p=np.asarray(probabilities,dtype=float)
    return int(p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all()
               and (p>=0).all() and (p<=1).all() and np.max(abs(p.sum(axis=1)-1))<=1e-6)


def sanity_scores(probabilities,reference_prior,effective_mask,probe_auc):
    p=np.asarray(probabilities,dtype=float)
    if not numerical_sanity(p):raise ValueError('Invalid probabilities: measured s_nan=0; aggregation aborted')
    prior=np.asarray(reference_prior,dtype=float)
    if len(prior)!=3 or not np.isfinite(prior).all() or (prior<0).any() or not np.isclose(prior.sum(),1):
        raise ValueError('Invalid frozen class prior')
    if not 0<=probe_auc<=1:raise ValueError('Missingness-only macro-AUC must be measured')
    mean=p.mean(axis=0);mid=(mean+prior)/2
    def kl(a,b):
        mask=a>0
        return float(np.sum(a[mask]*np.log(a[mask]/b[mask])))
    jsd=.5*(kl(mean,mid)+kl(prior,mid))
    jsd_score=float(np.clip(1-jsd/np.log(2),0,1))
    entropy=-np.sum(p*np.log(np.clip(p,1e-30,1)),axis=1)/np.log(3)
    s_ent=1-min(abs(float(np.median(entropy))-.5)/.5,1)
    mask=np.asarray(effective_mask,dtype=bool)
    if mask.size==0:raise ValueError('Effective-step mask is required')
    return {'s_nan':1.,'s_maj_jsd':jsd_score,'s_jsd':jsd_score,'s_ent':s_ent,'s_drift':jsd_score,
        's_eff':float(mask.mean()),'s_leak':1-float(probe_auc),'probe_macro_auc':float(probe_auc),
        'median_normalized_entropy':float(np.median(entropy)),'JSD':jsd}


def classification_metrics(actual,probability):
    if not numerical_sanity(probability):raise ValueError('Invalid auxiliary probability matrix')
    predicted=probability.argmax(axis=1)
    cm=confusion_matrix(actual,predicted,labels=[0,1,2])
    recall=np.divide(cm.diagonal(),cm.sum(axis=1),out=np.zeros(3,dtype=float),where=cm.sum(axis=1)>0)
    kappa=float(cohen_kappa_score(actual,predicted,labels=[0,1,2]))
    if not np.isfinite(kappa):raise ValueError('Undefined classifier kappa; do not fabricate an AccTEMPO factor')
    return {'macro_f1':float(f1_score(actual,predicted,labels=[0,1,2],average='macro',zero_division=0)),
        'balanced_accuracy':float(recall.mean()),'mcc':float(matthews_corrcoef(actual,predicted)),
        'kappa':kappa,'n':len(actual),'confusion_matrix':cm.tolist()}


class RecurrentProbe:
    def __init__(self,family,variant,params):
        self.family,self.variant,self.params=family,variant,dict(params)

    def effective_mask(self,x):
        return np.isfinite(x) if self.variant in ('RAW','BRONZE','SILVER') else np.ones(np.asarray(x).shape,dtype=bool)

    def _prepare(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.width_:raise ValueError('Auxiliary phase input schema mismatch')
        if (x[np.isfinite(x)]<0).any():raise ValueError('Negative history quantity')
        effective=self.effective_mask(x)
        filled=np.where(np.isfinite(x),x,self.impute_)
        values=((np.log1p(filled)-self.mean_)/self.std_).astype(np.float32)
        values=np.clip(values,-8,8)
        packed=np.zeros((len(x),self.width_,2),dtype=np.float32)
        lengths=effective.sum(axis=1).astype(np.int64)
        offsets=np.arange(self.width_,dtype=np.float32)/13
        for i in range(len(x)):
            selected=effective[i]
            count=int(lengths[i])
            if count:
                packed[i,:count,0]=values[i,selected]
                packed[i,:count,1]=offsets[selected]
        return packed,np.maximum(lengths,1),lengths>0

    def _make_network(self):
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence
        family,hidden=self.family,int(self.params['hidden_size'])
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.recurrent=getattr(nn,family)(2,hidden,batch_first=True)
                self.head=nn.Linear(hidden,3)
            def forward(self,x,lengths,nonempty):
                packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
                _,state=self.recurrent(packed)
                h=state[0] if family=='LSTM' else state
                return self.head(h[-1]*nonempty[:,None])
        return Network()

    def _probability(self,network,prepared):
        import torch
        values,lengths,nonempty=prepared;results=[]
        network.eval()
        with torch.inference_mode():
            for start in range(0,len(values),int(self.params['batch_size'])):
                sl=slice(start,start+int(self.params['batch_size']))
                logits=network(torch.as_tensor(values[sl]),torch.as_tensor(lengths[sl]),torch.as_tensor(nonempty[sl],dtype=torch.float32))
                results.append(logits.softmax(dim=1).numpy())
        return np.concatenate(results).astype(float) if results else np.empty((0,3))

    def fit(self,x,y,validation_x,validation_y):
        import torch
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=int)
        if len(x)!=len(y) or set(np.unique(y))!={0,1,2}:raise ValueError('Auxiliary fit needs all three known Train classes')
        self.width_=x.shape[1]
        observed=x[np.isfinite(x)]
        if (observed<0).any():raise ValueError('Negative auxiliary input')
        fallback=float(np.mean(observed)) if len(observed) else 0.
        reducer=np.mean if self.variant=='MEAN' else np.median
        self.impute_=np.array([reducer(col[np.isfinite(col)]) if np.isfinite(col).any() else fallback for col in x.T])
        if self.variant in ('RAW','BRONZE','SILVER'):self.impute_=np.zeros(self.width_)
        elif self.variant not in ('MEAN','MEDIAN','GOLD'):raise ValueError('Unknown auxiliary variant')
        logs=np.log1p(observed)
        self.mean_=float(logs.mean()) if len(logs) else 0.
        self.std_=max(float(logs.std()),1e-6) if len(logs) else 1.
        train=self._prepare(x);validation=self._prepare(validation_x)
        self.history_=[];self.best_epoch_=0;start_time=time.perf_counter()
        with torch_runtime(self.params['threads']):
            torch.manual_seed(self.params['seed'])
            network=self._make_network()
            optimizer=torch.optim.AdamW(network.parameters(),lr=self.params['learning_rate'],weight_decay=self.params['weight_decay'])
            inputs=torch.as_tensor(train[0]);lengths=torch.as_tensor(train[1]);valid=torch.as_tensor(train[2],dtype=torch.float32)
            labels=torch.as_tensor(y,dtype=torch.long)
            generator=torch.Generator().manual_seed(self.params['seed'])
            best,stale,state=-1.,0,None
            for epoch in range(1,int(self.params['max_epochs'])+1):
                network.train();total=0.
                for indices in torch.randperm(len(y),generator=generator).split(int(self.params['batch_size'])):
                    optimizer.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.cross_entropy(network(inputs[indices],lengths[indices],valid[indices]),labels[indices])
                    if not torch.isfinite(loss):raise ValueError('Auxiliary recurrent training breakdown')
                    loss.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),2.);optimizer.step()
                    total+=float(loss.detach())*len(indices)
                probability=self._probability(network,validation)
                score=classification_metrics(validation_y,probability)['macro_f1']
                self.history_.append({'epoch':epoch,'training_loss':total/len(y),'validation_macro_f1':score})
                if score>best+1e-5:
                    best,stale,self.best_epoch_=score,0,epoch;state=copy.deepcopy(network.state_dict())
                else:stale+=1
                if stale>=int(self.params['patience']):break
            if state is None:raise ValueError('No valid auxiliary model selected')
            network.load_state_dict(state)
            self.state_={k:v.detach().numpy().copy() for k,v in state.items()}
        self._network_=None;self.fit_seconds_=time.perf_counter()-start_time
        return self

    def predict_proba(self,x):
        import torch
        with torch_runtime(self.params['threads']):
            if getattr(self,'_network_',None) is None:
                network=self._make_network();network.load_state_dict({k:torch.as_tensor(v) for k,v in self.state_.items()})
                self._network_=network.eval()
            return self._probability(self._network_,self._prepare(x))

    def __getstate__(self):
        state=self.__dict__.copy();state.pop('_network_',None);return state


def run_auxiliary(panel,config,policy,output):
    from pathlib import Path
    from src.workflow.contracts import fingerprint
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'models').mkdir()
    options=policy['auxiliary'];data=panel.sort_values(KEYS).reset_index(drop=True).copy()
    if options['class_quantiles']!=[1/3,2/3]:raise ValueError('Auxiliary task requires fixed Train terciles')
    group=data.groupby('SKU_ID')[TARGET]
    columns=[]
    for lag in range(options['history_weeks'],0,-1):
        name=f'history_lag_{lag}';data[name]=group.shift(lag);columns.append(name)
    data['calendar_index']=data.groupby('SKU_ID').cumcount()
    data['split']=np.select([data.WeekStart.le(pd.Timestamp(config['train_end'])),data.WeekStart.le(pd.Timestamp(config['validation_end']))],['train','validation'],default='test')
    cohort=data[TARGET].notna() & data.calendar_index.ge(options['history_weeks'])
    data=data.loc[cohort].reset_index(drop=True)
    train=data.split.eq('train');validation=data.split.eq('validation');test=data.split.eq('test')
    edges=fit_tier_edges(data[TARGET],train);labels=tier_labels(data[TARGET],edges)
    data['auxiliary_tier']=labels
    data[KEYS+[TARGET,'split','auxiliary_tier']+columns].to_parquet(output/'auxiliary_inputs.parquet',index=False)
    csv_write(data[KEYS+[TARGET,'split','auxiliary_tier']],output/'auxiliary_cohort.csv')
    prior=np.bincount(labels[train],minlength=3)/train.sum()
    contract={'task':'EARLY_THREE_TIER_OBSERVED_SALES_CLASSIFICATION_NOT_MAIN_H1_REGRESSION',
        'edges_train_only':edges.tolist(),'classes':['LOW','MID','HIGH'],'phases':{},
        'source':'TEMPO-DQ Appendix A/B equations; retail task and three recurrent probes adapted',
        'target_imputed':False,'original_missingness_retained':True,
        'phase_weights':options['phase_weights'],'class_prior_train':prior.tolist(),
        'cohorts':{s:{'n':int(data.split.eq(s).sum()),'keys_sha256':fingerprint(data.loc[data.split.eq(s)],KEYS)} for s in ('train','validation','test')}}
    evidence=[];prediction_rows=[];search=[]
    for phase,fraction in options['phases'].items():
        x=phase_prefix(data[columns].to_numpy(dtype=float),fraction)
        mask=np.isfinite(x)
        contract['phases'][phase]={'fraction':fraction,'history_steps':x.shape[1],
            'columns':columns[:x.shape[1]],'latest_evidence_lag_weeks':options['history_weeks']-x.shape[1]+1}
        probe=LogisticRegression(max_iter=500,random_state=options['seed']).fit(mask[train].astype(float),labels[train])
        joblib.dump(probe,output/'models'/f'{phase}_missingness_probe.joblib')
        probe_auc={split:float(roc_auc_score(labels[scope],probe.predict_proba(mask[scope].astype(float)),multi_class='ovr',average='macro',labels=[0,1,2]))
                   for split,scope in [('validation',validation),('test',test)]}
        for variant in options['variants']:
            for family in options['models']:
                print(f'  auxiliary {phase}/{variant}/{family}',flush=True)
                model=RecurrentProbe(family,variant,options).fit(x[train],labels[train],x[validation],labels[validation])
                path=output/'models'/f'{phase}_{variant}_{family}.joblib';joblib.dump(model,path)
                json_write(output/f'{phase}_{variant}_{family}_curve.json',model.history_)
                search.append({'phase':phase,'variant':variant,'model':family,'best_epoch':model.best_epoch_,
                    'fit_seconds':model.fit_seconds_,'selection':'Validation macro-F1; no Test selection'})
                for split,scope in [('validation',validation),('test',test)]:
                    probability=model.predict_proba(x[scope])
                    score=classification_metrics(labels[scope],probability)
                    factors=sanity_scores(probability,prior,model.effective_mask(x[scope]),probe_auc[split])
                    evidence.append({'phase':phase,'variant':variant,'model':family,'split':split,**score,**factors})
                    row=data.loc[scope,KEYS+['auxiliary_tier']].copy()
                    row['phase'],row['variant'],row['model'],row['split']=phase,variant,family,split
                    for k in range(3):row[f'p{k}']=probability[:,k]
                    prediction_rows.append(row)
                reloaded=joblib.load(path)
                np.testing.assert_allclose(model.predict_proba(x[test][:64]),reloaded.predict_proba(x[test][:64]),atol=1e-10)
                json_write(output/'validation_search.json',search)
    result=pd.DataFrame(evidence)
    csv_write(result,output/'measured_evidence.csv')
    combined=[]
    for split in ('validation','test'):
        m3,m2,m1=acc_tempo(result.loc[result.split.eq(split)],phase_weights=options['phase_weights'])
        for level,table in [('M3',m3),('M2',m2),('M1',m1)]:csv_write(table,output/f'{split}_AccTEMPO_{level}.csv')
        combined.append(m1.assign(split=split))
    pd.concat(prediction_rows,ignore_index=True).to_parquet(output/'class_predictions.parquet',index=False)
    json_write(output/'auxiliary_contract.json',contract)
    json_write(output/'selection.json',{'selection_metric':'Validation AccTEMPO_M1','selected_variant':
        pd.concat(combined).query("split=='validation'").sort_values('AccTEMPO_M1',ascending=False).iloc[0].variant,
        'test_used_for_selection':False,'main_regression_models_unchanged':True})
    return result,pd.concat(combined,ignore_index=True)
