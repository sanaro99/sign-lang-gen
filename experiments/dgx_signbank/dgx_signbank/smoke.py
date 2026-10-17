"""Real Ollama plumbing check using a complete tiny synthetic corpus/dictionary."""
from datetime import datetime, timezone
from pathlib import Path
import yaml
from .config import load_config
from .data import prepare, bundle
from .preparation import build_index, load_index, messages_for, preflight
from .runner import make_plan, run_next
from .evaluation import evaluate
from .storage import write_json, write_jsonl


def run_smoke(destination,base_url='http://127.0.0.1:11434',model='qwen3:0.6b',
              embedding='all-minilm:latest',allow_cpu=False,num_ctx=8192):
    dest=Path(destination).resolve();dest.mkdir(parents=True,exist_ok=False)
    fixtures=dest/'fixtures';fixtures.mkdir()
    pool=[
        ('I have a book.','IX-1 HAVE BOOK','synthetic-pool-a'),
        ('The cat is sleeping.','CAT SLEEP','synthetic-pool-a'),
        ('The dog is running.','DOG RUN','synthetic-pool-a'),
        ('I like apples.','IX-1 LIKE APPLE','synthetic-pool-b'),
        ('The teacher is reading.','TEACHER READ','synthetic-pool-b'),
        ('I drink water.','IX-1 DRINK WATER','synthetic-pool-b'),
    ]
    test=[('The cat sleeps.','CAT SLEEP','synthetic-test-a'),
          ('I like books.','IX-1 LIKE BOOK','synthetic-test-b')]
    def records(rows):return [{'text':t,'gloss':g,'doc_id':d,'sent_idx':i} for i,(t,g,d) in enumerate(rows)]
    write_jsonl(fixtures/'pool.jsonl',records(pool));write_jsonl(fixtures/'test.jsonl',records(test))
    words=['book','cat','sleep','dog','run','like','apple','teacher','read','drink','water','have','unused']
    write_json(fixtures/'translations.json',{w:[w.upper()] for w in words})
    paths={'pool':'fixtures/pool.jsonl','test':'fixtures/test.jsonl','translations':'fixtures/translations.json',
           'signbank_csvs':[],'workspace':'work'}
    config={'paths':paths,'model':{'backend':'ollama','base_url':base_url,'name':model,
            'gpu_policy':'allow_cpu' if allow_cpu else 'full','num_ctx':num_ctx,'max_tokens':256,
            'temperature':0.0,'think':False,'timeout':900},
            'embedding':{'backend':'ollama','base_url':base_url,'model':embedding,'batch_size':8},
            'conditions':['A','B','C','D'],'comparisons':[['A','B'],['A','C'],['C','D'],['B','D']],
            'repeats':1,'seed':7,'bootstrap_resamples':20,'retrieval':{'k':2,'anonymize':True},
            'smoke_only':True}
    if allow_cpu: config['model']['use_mmap']=True
    (dest/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    cfg=load_config(dest/'config.yaml')
    note={'research_result':False,'scope':'Synthetic software smoke only; no research corpus or full Sign Bank used.',
          'model':model,'embedding':embedding,'gpu_policy':cfg['model']['gpu_policy'],
          'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(dest/'smoke-report.json',{**note,'status':'running'})
    try:
        prepare(cfg);build_index(cfg)
        b=bundle(cfg);index=load_index(cfg,b)
        messages,selected=messages_for(cfg,b,index,'B',0)
        write_json(cfg['workspace']/'rendered-B.json',{'messages':messages,'selected_pool_indices':selected})
        receipt=preflight(cfg);make_plan(cfg);completed=[]
        while (run:=run_next(cfg)) is not None:completed.append(run)
        report=evaluate(cfg)
        if len(completed)!=4 or report['excluded']:raise ValueError('Smoke matrix did not complete all four arms')
        result={**note,'status':'passed','completed_runs':len(completed),'predictions':sum(m['n'] for m in completed),
                'model_identity':receipt['model_identity'],'runtime':completed[-1]['runtime'],
                'validated':['prepare','embedding/index','full synthetic dictionary render','context/overflow preflight',
                             'round plan','four actual generation runs','source snapshots/backups','BLEU/sign-F1 evaluation'],
                'not_validated':['ASL quality','full research dictionary/context capacity','DGX/ARM64/CUDA execution']}
        write_json(dest/'smoke-report.json',result)
        return result
    except BaseException as exc:
        write_json(dest/'smoke-report.json',{**note,'status':'failed','error':f'{type(exc).__name__}: {exc}'})
        raise
