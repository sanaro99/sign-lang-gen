"""Complete-run metrics and recording-collection paired bootstrap."""
from collections import Counter,defaultdict
import statistics
import numpy as np
from sacrebleu.metrics import BLEU
from .data import bundle
from .metrics import score,sentence_f1
from .legacy.sign_selection import sentence_sign_prf
from .preparation import load_index
from .storage import read_json,read_jsonl,write_json,write_csv,file_hash,digest


def bleu_stats(hyp,ref):
    h,r=hyp.split(),ref.split();correct=[];totals=[]
    for n in range(1,5):
        hc=Counter(tuple(h[i:i+n]) for i in range(len(h)-n+1));rc=Counter(tuple(r[i:i+n]) for i in range(len(r)-n+1))
        correct.append(sum((hc&rc).values()));totals.append(sum(hc.values()))
    return [len(h),len(r),*correct,*totals]


def from_stats(stats):
    values=[int(v) for v in stats]
    return BLEU.compute_bleu(correct=values[2:6],total=values[6:10],sys_len=values[0],ref_len=values[1],smooth_method='exp').score/100


def paired_comparison(a,b,refs,docs,resamples,seed):
    if resamples<20:raise ValueError('Use at least 20 bootstrap resamples')
    unique=sorted(set(docs));groups=[np.array([i for i,d in enumerate(docs) if d==g]) for g in unique]
    if len(groups)<2:raise ValueError('Paired inference requires at least two held-out collections')
    def features(runs,metric):
        if metric=='bleu4':return np.array([[bleu_stats(h,r) for h,r in zip(run,refs)] for run in runs])
        f=sentence_f1 if metric=='sign_f1_fs_v2' else lambda h,r:sentence_sign_prf(h,r)[2]
        return np.mean([[f(h,r) for h,r in zip(run,refs)] for run in runs],axis=0)
    result={}
    for metric in ['bleu4','sign_f1','sign_f1_fs_v2']:
        fa,fb=features(a,metric),features(b,metric)
        if metric=='bleu4':
            ga=np.array([[v[ids].sum(axis=0) for ids in groups] for v in fa]);gb=np.array([[v[ids].sum(axis=0) for ids in groups] for v in fb])
            def delta(weights):
                return statistics.fmean(from_stats(v) for v in np.einsum('g,rgk->rk',weights,gb))-statistics.fmean(from_stats(v) for v in np.einsum('g,rgk->rk',weights,ga))
        else:
            sums=np.array([(fb-fa)[ids].sum() for ids in groups]);counts=np.array([len(ids) for ids in groups])
            def delta(weights):return float(weights@sums/(weights@counts))
        observed=delta(np.ones(len(groups),dtype=int));rng=np.random.default_rng(seed)
        boot=np.array([delta(rng.multinomial(len(groups),np.ones(len(groups))/len(groups))) for _ in range(resamples)])
        lo,hi=np.quantile(boot,[.025,.975]);p=min(1.,2*(min(np.count_nonzero(boot<=0),np.count_nonzero(boot>=0))+1)/(resamples+1))
        result[metric]={'delta_b_minus_a':observed,'ci95_low':float(lo),'ci95_high':float(hi),'p_bootstrap':p}
    return {'paired_n':len(refs),'collections':len(groups),'runs_a':len(a),'runs_b':len(b),
            'resamples':resamples,'interpretation':'exploratory paired collection bootstrap',**result}


def evaluate(cfg):
    b=bundle(cfg);idx=load_index(cfg,b);expected=b['test'];runs=[];by=defaultdict(list);excluded=[]
    plan=read_json(cfg['workspace']/'plan.json')
    for job in plan['jobs']:
        directory=cfg['workspace']/'runs'/job['run_id'];mp=directory/'manifest.json'
        if not mp.exists():excluded.append({'run_id':job['run_id'],'reason':'not started'});continue
        m=read_json(mp)
        if m['status']!='complete':excluded.append({'run_id':job['run_id'],'reason':m['status']});continue
        if m['experiment']!=plan['experiment']:raise ValueError('Mixed experiment provenance')
        if digest(m['model_identity'])!=plan.get('model_identity_hash'):raise ValueError('Mixed model identity in completed runs')
        path=directory/'predictions.jsonl'
        if file_hash(path)!=m['predictions_sha256']:raise ValueError('Prediction hash mismatch')
        rows=read_jsonl(path)
        if len(rows)!=len(expected) or any((r['item_id'],r['reference'])!=(e['id'],e['gloss']) for r,e in zip(rows,expected)):
            raise ValueError('Completed run is not the exact full test set')
        h=[r['hypothesis'] for r in rows];refs=[r['gloss'] for r in expected]
        values=score(h,refs);runs.append({'run_id':job['run_id'],'condition':job['condition'],'rep':job['rep'],**values})
        by[job['condition']].append(h)
    refs=[r['gloss'] for r in expected]
    copied=[b['pool'][ids[0]]['gloss'] for ids in idx['choices']]
    floor=score(copied,refs);summary=[]
    for condition in sorted(by):
        rows=[r for r in runs if r['condition']==condition];row={'condition':condition,'runs':len(rows)}
        for key in ['bleu4','chrf','sign_f1','sign_f1_fs_v2']:
            vals=[r[key] for r in rows];row[key+'_mean']=statistics.fmean(vals);row[key+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
        summary.append(row)
    comparisons=[]
    declared=cfg.get('comparisons',[['A','B'],['A','C'],['C','D'],['B','D']])
    for a,c in declared:
        if a in by and c in by:
            comparisons.append({'a':a,'b':c,**paired_comparison(by[a],by[c],refs,[e['doc_id'] for e in expected],cfg['bootstrap_resamples'],cfg['seed'])})
    # Holm correction within the declared family, separately for each metric.
    for metric in ['bleu4','sign_f1','sign_f1_fs_v2']:
        ordered=sorted(comparisons,key=lambda c:c[metric]['p_bootstrap']);previous=0
        for i,c in enumerate(ordered):
            previous=max(previous,min(1.,(len(declared)-i)*c[metric]['p_bootstrap']));c[metric]['p_holm']=previous
    result={'runs':runs,'summary':summary,'copy_floor':floor,'comparisons':comparisons,'excluded':excluded,
            'preliminary':bool(excluded),'holm_family_size':len(declared),
            'metric_note':'sign_f1 is historical; sign_f1_fs_v2 preserves fingerspelled words and remains a heuristic'}
    dest=cfg['workspace']/'evaluation';dest.mkdir(exist_ok=True)
    write_json(dest/'report.json',result);write_csv(dest/'runs.csv',runs);write_csv(dest/'summary.csv',summary);write_csv(dest/'excluded.csv',excluded)
    return result
