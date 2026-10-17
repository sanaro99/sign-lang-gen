"""Independent local-model experiments; never edits an existing prepared workspace."""
import copy
import os
from pathlib import Path
import yaml

PRESETS={
    'nemotron35': {'name':'nemotron-3.5-lightning:30b','num_ctx':262144,'think':False,'max_tokens':2048},
    'nemotron35super': {'name':'nemotron-3.5-super:120b','num_ctx':262144,'think':False,'max_tokens':2048},
    'gemma4dense': {'name':'gemma4:31b','num_ctx':262144,'think':False,'max_tokens':2048},
    'gemma4moe': {'name':'gemma4:26b','num_ctx':262144,'think':False,'max_tokens':2048},
    'qwen36': {'name':'qwen3.6:35b-a3b','num_ctx':262144,'think':False,'max_tokens':2048},
    'qwen38': {'name':'qwen3.8:27b','num_ctx':262144,'think':False,'max_tokens':2048},
    'qwen35': {'name':'qwen3.5:35b','num_ctx':262144,'think':False,'max_tokens':2048},
    'qwen27': {'name':'qwen3.5:27b','num_ctx':262144,'think':False,'max_tokens':2048},
    'llama70': {'name':'llama3.3:70b','num_ctx':131072,'think':False,'max_tokens':2048},
    'gptoss120': {'name':'gpt-oss:120b','num_ctx':131072,'think':'low','max_tokens':8192},
}


def make_config(preset,base,output):
    base,output=Path(base).resolve(),Path(output).resolve()
    if output.exists(): raise FileExistsError('Config exists; choose a new output name')
    cfg=copy.deepcopy(yaml.safe_load(base.read_text(encoding='utf-8')))
    if cfg['model']['backend']!='ollama': raise ValueError('Model presets require an Ollama base config')
    cfg['model'].update(PRESETS[preset]);cfg['model']['gpu_policy']='full'
    for key in ('pool','test','translations'):
        cfg['paths'][key]=os.path.relpath((base.parent/cfg['paths'][key]).resolve(),output.parent)
    cfg['paths']['signbank_csvs']=[os.path.relpath((base.parent/p).resolve(),output.parent) for p in cfg['paths']['signbank_csvs']]
    cfg['paths']['workspace']='work-'+output.stem
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f: yaml.safe_dump(cfg,f,sort_keys=False)
    return output
