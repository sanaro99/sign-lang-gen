"""Run with python -m dgx_signbank; see README.md for DGX Spark commands."""
import argparse
import json
import sys
from pathlib import Path
from .config import load_config
from .data import prepare,bundle
from .preparation import build_index,load_index,messages_for,preflight
from .runner import make_plan,run_next,ledger
from .evaluation import evaluate
from .storage import write_json,read_json


def main(argv=None):
    p=argparse.ArgumentParser(description='DGX Spark global Sign Bank experiment pipeline')
    p.add_argument('--config',default='configs/ollama.yaml',help='YAML config; relative data paths resolve from its directory')
    sub=p.add_subparsers(dest='command',required=True)
    for command in ['prepare','index','preflight','plan','status','evaluate','doctor']:sub.add_parser(command)
    from .presets import PRESETS
    r=sub.add_parser('make-model-config');r.add_argument('--preset',required=True,choices=sorted(PRESETS));r.add_argument('--output',required=True)
    r=sub.add_parser('render');r.add_argument('--condition',default='B');r.add_argument('--item',type=int,default=0);r.add_argument('--output',required=True)
    for command in ['run-next','run-all']:
        r=sub.add_parser(command);r.add_argument('--resume',action='store_true',help='Explicitly resume the first failed/interrupted job with unchanged settings')
    r=sub.add_parser('make-dev');r.add_argument('--fraction',type=float,default=.2)
    r=sub.add_parser('smoke',help='Run a real Ollama check on synthetic data; never a research result')
    r.add_argument('--output',required=True,help='New directory for synthetic inputs and isolated outputs')
    r.add_argument('--base-url',default='http://127.0.0.1:11434')
    r.add_argument('--model',default='qwen3:0.6b');r.add_argument('--embedding-model',default='all-minilm:latest')
    r.add_argument('--num-ctx',type=int,default=8192,help='Synthetic smoke context budget; keep enough for all requests')
    r.add_argument('--allow-cpu',action='store_true',help='Explicitly allow CPU for this synthetic smoke only')
    args=p.parse_args(argv);cfg=load_config(args.config)
    if args.command=='prepare':result=prepare(cfg)
    elif args.command=='smoke':
        from .smoke import run_smoke
        result=run_smoke(args.output,args.base_url,args.model,args.embedding_model,args.allow_cpu,args.num_ctx)
    elif args.command=='doctor':
        from .hardware import doctor
        result=doctor(cfg)
    elif args.command=='make-model-config':
        from .presets import make_config
        result={'config':str(make_config(args.preset,args.config,args.output))}
    elif args.command=='index':result=build_index(cfg)
    elif args.command=='preflight':result=preflight(cfg)
    elif args.command=='plan':result=make_plan(cfg)
    elif args.command=='render':
        b=bundle(cfg);idx=load_index(cfg,b)
        if args.condition not in cfg['conditions']:raise ValueError('Condition absent from config')
        if not 0<=args.item<len(b['test']):raise ValueError('Item index outside test set')
        messages,selected=messages_for(cfg,b,idx,args.condition,args.item)
        write_json(args.output,{'model':cfg['model']['name'],'messages':messages,'selected_pool_indices':selected})
        result={'saved':str(Path(args.output).resolve()),'messages':len(messages),'dictionary_entry_count':len(b['dictionary']['entries'])}
    elif args.command=='run-next':result=run_next(cfg,resume=args.resume)
    elif args.command=='run-all':
        completed=0;resume=args.resume
        while (result:=run_next(cfg,resume=resume)) is not None:
            completed+=1;resume=False
        result={'completed_this_invocation':completed}
    elif args.command=='evaluate':
        report=evaluate(cfg);result={'summary':report['summary'],'copy_floor':report['copy_floor'],'excluded_runs':len(report['excluded'])}
    elif args.command=='status':
        ledger(cfg);plan=read_json(cfg['workspace']/'plan.json');result=[]
        for job in plan['jobs']:
            path=cfg['workspace']/'runs'/job['run_id']/'manifest.json'
            m=read_json(path) if path.exists() else {'status':'pending','n':0}
            result.append({**job,'status':m['status'],'n':m['n']})
    elif args.command=='make-dev':
        from .development import make_dev
        result=make_dev(cfg,args.fraction)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(2)
