"""Freeze selection once, then validate the model and the largest exact request."""
from datetime import datetime, timezone
import numpy as np
from .config import code_hash
from .data import bundle
from .inference import ModelClient, request_json
from .legacy.anonymize import anonymize_text
from .prompts import CONDITIONS, build_messages
from .selection import normalized, nearest, diverse_static
from .storage import read_json, write_json, file_hash, digest, locked


def build_index(cfg):
    work = cfg['workspace']; b = bundle(cfg)
    with locked(work/'.workspace.lock'):
        dest = work/'index'
        if dest.exists(): return load_index(cfg, b)['meta']
        ec = cfg['embedding']; texts = [r['text'] for r in b['pool']+b['test']]
        if cfg['retrieval']['anonymize']: texts = [anonymize_text(t) for t in texts]
        if ec['backend'] == 'ollama':
            tags = request_json(ec['base_url'].rstrip('/')+'/api/tags').get('models', [])
            tag = next((r for r in tags if r.get('name') == ec['model'] or r.get('model') == ec['model']), None)
            if tag is None: raise ValueError('Embedding model missing from Ollama; pull the configured tag')
            vectors = []
            for start in range(0, len(texts), ec.get('batch_size', 32)):
                r = request_json(ec['base_url'].rstrip('/')+'/api/embed', {
                    'model': ec['model'], 'input': texts[start:start+ec.get('batch_size',32)],
                    'truncate': False, 'keep_alive': '5m'}, timeout=ec.get('timeout',600))
                batch = r['embeddings']
                if len(batch) != len(texts[start:start+ec.get('batch_size',32)]): raise ValueError('Embedding response count mismatch')
                vectors.extend(batch)
            identity = {'backend': 'ollama', 'model': ec['model'], 'digest': tag.get('digest')}
        elif ec['backend'] == 'sentence_transformers':
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(ec['model'], revision=ec.get('revision'), device=ec.get('device','cpu'))
            vectors = model.encode(texts, batch_size=ec.get('batch_size',32), normalize_embeddings=True)
            identity = {'backend': 'sentence_transformers', 'model': ec['model'], 'revision': ec.get('revision','not-pinned')}
        else: raise ValueError('embedding.backend must be ollama or sentence_transformers')
        vectors = normalized(vectors); n = len(b['pool'])
        if len(vectors) != len(texts): raise ValueError('Embedding count mismatch')
        k = max([cfg['retrieval']['k'], 1])
        choices = nearest(vectors[:n], vectors[n:], k)
        dest.mkdir()
        np.save(dest/'vectors.npy', vectors)
        write_json(dest/'selections.json', choices.tolist())
        meta = {'prepared': b['manifest']['fingerprint'], 'embedding': identity,
                'vectors_hash': file_hash(dest/'vectors.npy'), 'selections_hash': file_hash(dest/'selections.json')}
        meta['fingerprint'] = digest(meta); write_json(dest/'manifest.json',meta)
        return meta


def load_index(cfg, b=None):
    b = b or bundle(cfg); path = cfg['workspace']/'index'; meta = read_json(path/'manifest.json')
    if meta['prepared'] != b['manifest']['fingerprint']: raise ValueError('Index belongs to different prepared inputs')
    for name,key in [('vectors.npy','vectors_hash'),('selections.json','selections_hash')]:
        if file_hash(path/name) != meta[key]: raise ValueError(f'Index hash mismatch: {name}')
    return {'meta': meta, 'choices': read_json(path/'selections.json'), 'vectors': np.load(path/'vectors.npy',allow_pickle=False)}


def messages_for(cfg, b, index, condition, item):
    spec = CONDITIONS[condition]
    if spec['selection'] == 'retrieval': ids = index['choices'][item][:cfg['retrieval']['k']]
    elif spec['selection'] == 'static': ids = diverse_static(b['pool'], spec['k'], spec['set_seed'])
    else: ids = list(range(len(b['pool'])))
    shots = [b['pool'][i] for i in ids]
    messages = build_messages(b['test'][item]['text'], shots, b['dictionary'] if spec['dictionary'] else None,
                              b['prompts'][spec['prompt']], cfg.get('shots_as_messages',False))
    return messages, ids


def experiment_identity(cfg, b=None, index=None):
    b = b or bundle(cfg); index = index or load_index(cfg,b)
    return {'prepared': b['manifest']['fingerprint'], 'index': index['meta']['fingerprint'], 'code': code_hash()}


def preflight(cfg):
    with locked(cfg['workspace']/'.workspace.lock'):
        return _preflight(cfg)


def _preflight(cfg):
    b = bundle(cfg); idx = load_index(cfg,b); client = ModelClient(cfg['model'])
    identity = client.identity(); max_tokens = 0; probes = []
    plan_path = cfg['workspace']/'plan.json'
    if plan_path.exists():
        plan = read_json(plan_path)
        if plan.get('model_identity_hash') != digest(identity):
            raise ValueError('Plan model identity changed; use a new workspace')
        if plan['experiment'] != experiment_identity(cfg,b,idx):
            raise ValueError('Plan provenance changed; use a new workspace')
    guard = client.verify_no_truncation()
    if cfg['model']['backend']=='ollama':
        # Detect CPU fallback using a tiny public request before an expensive dictionary prefill.
        client.complete([{'role':'user','content':'Reply with OK.'}],cfg['seed'],max_tokens=1)
        client.verify_runtime_context()
    for condition in cfg['conditions']:
        # Length depends on retrieved example text too, so inspect every request before probing.
        largest = max(range(len(b['test'])), key=lambda i: len(str(messages_for(cfg,b,idx,condition,i)[0]).encode('utf-8')))
        messages,_ = messages_for(cfg,b,idx,condition,largest)
        if cfg['model']['backend'] == 'ollama':
            response = client.complete(messages,cfg['seed'],max_tokens=1)
            count = response['prompt_tokens']; runtime = client.verify_runtime_context()
        else:
            count = client.tokenize(messages)
            runtime = {'backend':'openai','gpu_verification':'external-server'}
            if count + cfg['model']['max_tokens'] + 32 > cfg['model']['num_ctx']: raise ValueError('Largest prompt exceeds context')
        max_tokens = max(max_tokens,count); probes.append({'condition':condition,'item':largest,'prompt_tokens':count,'messages_hash':digest(messages),'runtime':runtime})
    receipt = {'experiment':experiment_identity(cfg,b,idx),'model_identity':identity,'model_identity_hash':digest(identity),
               'max_prompt_tokens':max_tokens,'probes':probes,'overflow_guard':guard,
               'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(cfg['workspace']/'preflight.json',receipt)
    return receipt
