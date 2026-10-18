"""Development holdout drawn only from original pool collections."""
import copy
import random
from pathlib import Path
import yaml
from .data import records
from .storage import write_jsonl,write_json,locked


def make_dev(cfg,fraction=.2):
    if not 0<fraction<1:raise ValueError('Development fraction must be between zero and one')
    rows=records(cfg['paths']['pool']);docs=sorted({r['doc_id'] for r in rows})
    if len(docs)<4:raise ValueError('At least four original pool collections needed for development splitting')
    random.Random(cfg['seed']).shuffle(docs)
    n=max(2,min(len(docs)-2,round(len(docs)*fraction)));held=set(docs[:n])
    dest=cfg['workspace']/'development';dest.parent.mkdir(parents=True,exist_ok=True)
    with locked(cfg['workspace']/'.workspace.lock'):
        dest.mkdir()
        pool=[r for r in rows if r['doc_id'] not in held];dev=[r for r in rows if r['doc_id'] in held]
        write_jsonl(dest/'pool.jsonl',pool);write_jsonl(dest/'test.jsonl',dev)
        config=copy.deepcopy({k:v for k,v in cfg.items() if k not in ('workspace','_config_path')})
        config['paths'].update(pool=str(dest/'pool.jsonl'),test=str(dest/'test.jsonl'),workspace=str(dest/'work'))
        (dest/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        write_json(dest/'split_manifest.json',{'seed':cfg['seed'],'development_documents':sorted(held),
              'pool_n':len(pool),'test_n':len(dev),'note':'Only original pool records used; final test was not read. Near duplicates require independent inspection.'})
    return {'directory':str(dest),'config':str(dest/'config.yaml'),'pool_n':len(pool),'test_n':len(dev)}
