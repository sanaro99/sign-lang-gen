"""Explicit rounds, immutable provenance, one-run execution, and safe resume."""
from datetime import datetime, timezone
import importlib.metadata
import platform
import sys
import zipfile
from .config import ROOT, settings
from .data import bundle
from .inference import ModelClient, parse_gloss
from .preparation import experiment_identity, load_index, messages_for
from .prompts import CONDITIONS
from .storage import read_json, write_json, read_jsonl, append_jsonl, write_csv, digest, locked, file_hash


def now(): return datetime.now(timezone.utc).isoformat()


def environment():
    return {'python':sys.version,'platform':platform.platform(),
            'packages':{p:importlib.metadata.version(p) for p in ['numpy','PyYAML','sacrebleu']}}


def validate_preflight(cfg,b,idx):
    receipt = read_json(cfg['workspace']/'preflight.json')
    if receipt['experiment'] != experiment_identity(cfg,b,idx): raise ValueError('Preflight is stale; run preflight again')
    return receipt


def make_plan(cfg):
    b = bundle(cfg); idx = load_index(cfg,b); receipt = validate_preflight(cfg,b,idx)
    with locked(cfg['workspace']/'.workspace.lock'):
        path = cfg['workspace']/'plan.json'
        if path.exists():
            plan = read_json(path)
            if plan['experiment'] != receipt['experiment']: raise ValueError('Plan provenance changed; use a new workspace')
            if plan.get('model_identity_hash') != receipt['model_identity_hash']: raise ValueError('Plan model identity changed; use a new workspace')
            return plan
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        jobs = [{'condition':condition,'rep':rep,'seed':cfg['seed']+rep-1,
                 'run_id':f'{condition}_r{rep:02d}_{timestamp}'}
                for rep in range(1,cfg['repeats']+1) for condition in cfg['conditions']]
        plan = {'experiment':receipt['experiment'],'model_identity':receipt['model_identity'],
                'model_identity_hash':receipt['model_identity_hash'],'jobs':jobs,'created_utc':now(),'settings':settings(cfg)}
        snapshot = cfg['workspace']/'source_snapshot.zip'
        with zipfile.ZipFile(snapshot,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for parent in [ROOT/'dgx_signbank',ROOT/'prompts']:
                for f in sorted(parent.rglob('*')):
                    if f.is_file() and f.suffix in ('.py','.md','.json'):
                        z.write(f,arcname=str(f.relative_to(ROOT)))
        plan['source_snapshot_sha256'] = file_hash(snapshot)
        write_json(path,plan)
        return plan


def ledger(cfg):
    rows=[]
    for path in sorted((cfg['workspace']/'runs').glob('*/manifest.json')):
        m=read_json(path)
        rows.append({k:m.get(k) for k in ['run_id','condition','rep','status','n','expected_n','seed','started_utc','finished_utc','total_prompt_tokens','total_completion_tokens','error']})
    write_csv(cfg['workspace']/'ledger.csv',rows)


def archive_run(cfg,path):
    target=cfg['workspace']/'backups';target.mkdir(exist_ok=True)
    temporary=target/(path.name+'.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(path.iterdir()):
            if f.is_file():z.write(f,arcname=f'{path.name}/{f.name}')
    temporary.replace(target/(path.name+'.zip'))


def run_next(cfg,resume=False):
    work=cfg['workspace']
    with locked(work/'.workspace.lock'):
        b=bundle(cfg);idx=load_index(cfg,b);receipt=validate_preflight(cfg,b,idx)
        plan=read_json(work/'plan.json')
        if plan['experiment']!=receipt['experiment']:raise ValueError('Plan and preflight differ')
        if plan.get('model_identity_hash')!=receipt['model_identity_hash']:raise ValueError('Plan model identity differs from preflight')
        if file_hash(work/'source_snapshot.zip')!=plan['source_snapshot_sha256']:raise ValueError('Source snapshot hash mismatch')
        job=None
        for candidate in plan['jobs']:
            path=work/'runs'/candidate['run_id']/'manifest.json'
            if not path.exists() or read_json(path)['status']!='complete':job=candidate;break
        if job is None:return None
        directory=work/'runs'/job['run_id'];manifest_path=directory/'manifest.json'
        existing=read_json(manifest_path) if manifest_path.exists() else None
        if existing and not resume:raise RuntimeError('Run incomplete/failed; inspect artifacts and explicitly use --resume')
        if existing and existing.get('provenance_failed'):raise ValueError('Run provenance failed; use a new workspace')
        client=ModelClient(cfg['model']);identity=client.identity()
        if digest(identity)!=receipt['model_identity_hash']:raise ValueError('Model/server identity changed since preflight')
        env=environment()
        if existing and (existing['experiment']!=receipt['experiment'] or existing['environment']!=env or existing['model_identity']!=identity):
            raise ValueError('Resume provenance differs; use a new workspace')
        directory.mkdir(parents=True,exist_ok=True)
        predictions_path=directory/'predictions.jsonl'
        preds=read_jsonl(predictions_path) if predictions_path.exists() else []
        for i,p in enumerate(preds):
            if i>=len(b['test']) or p['item_id']!=b['test'][i]['id'] or p['reference']!=b['test'][i]['gloss']:
                raise ValueError('Saved predictions are not the exact expected item prefix')
        manifest=existing or {**job,'started_utc':now(),'expected_n':len(b['test']),
            'experiment':receipt['experiment'],'model_identity':identity,'environment':env,
            'config':settings(cfg),'source_snapshot_sha256':plan['source_snapshot_sha256'],
            'gloss_prompt_hash':b['manifest']['artifacts'][CONDITIONS[job['condition']]['prompt']+'.md']}
        manifest.update(status='running',error=None,n=len(preds),finished_utc=None)
        write_json(manifest_path,manifest)
        try:
            for i in range(len(preds),len(b['test'])):
                item=b['test'][i];messages,ids=messages_for(cfg,b,idx,job['condition'],i)
                response=client.complete(messages,job['seed'])
                append_jsonl(directory/'raw_responses.jsonl',{'item_id':item['id'],'recorded_utc':now(),
                    'messages_hash':digest(messages),'selected_example_ids':[b['pool'][j]['id'] for j in ids],
                    'response':response['raw']})
                runtime=client.verify_runtime_context()
                gloss=parse_gloss(response['text'],response['finish_reason'])
                row={'item_id':item['id'],'source':item['text'],'reference':item['gloss'],'hypothesis':gloss,
                     'doc_id':item['doc_id'],'prompt_tokens':response['prompt_tokens'],
                     'completion_tokens':response['completion_tokens'],'latency_s':response['latency_s'],
                     'n_shots':len(ids),'messages_hash':digest(messages),'runtime':runtime,
                     'selected_example_ids':[b['pool'][j]['id'] for j in ids]}
                append_jsonl(predictions_path,row);preds.append(row)
                manifest.update(n=len(preds),total_prompt_tokens=sum(p['prompt_tokens'] for p in preds),
                                total_completion_tokens=sum(p['completion_tokens'] for p in preds))
                write_json(manifest_path,manifest)
                print(f"{job['run_id']} {i+1}/{len(b['test'])}",flush=True)
            manifest['runtime']=client.verify_runtime_context()
            if digest(client.identity())!=plan['model_identity_hash']:
                manifest['provenance_failed']=True
                raise ValueError('Model identity changed during run; use a new workspace')
            manifest.update(status='complete',finished_utc=now(),predictions_sha256=file_hash(predictions_path))
            write_json(manifest_path,manifest);archive_run(cfg,directory)
        except BaseException as exc:
            manifest.update(status='failed',finished_utc=now(),error=f'{type(exc).__name__}: {exc}')
            write_json(manifest_path,manifest);raise
        finally:ledger(cfg)
        return manifest
