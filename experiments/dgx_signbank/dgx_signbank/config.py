"""Explicit, portable YAML configuration. Never accepts credentials in URLs/files."""
from pathlib import Path
from urllib.parse import urlsplit
import copy
import yaml
from .prompts import CONDITIONS
from .storage import digest

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict): raise ValueError('Config must be a YAML mapping')
    cfg = copy.deepcopy(cfg); cfg['_config_path'] = str(path)
    paths = cfg.get('paths', {})
    for key in ['pool', 'test', 'translations', 'workspace']:
        if key not in paths: raise ValueError(f'Missing paths.{key}')
        paths[key] = str((path.parent / paths[key]).resolve())
    paths['signbank_csvs'] = [str((path.parent / p).resolve()) for p in paths.get('signbank_csvs', [])]
    cfg['workspace'] = Path(paths['workspace'])
    cfg.setdefault('conditions', ['A', 'B', 'C', 'D']); cfg.setdefault('repeats', 3); cfg.setdefault('seed', 7)
    cfg.setdefault('bootstrap_resamples', 1000)
    if not cfg['conditions'] or len(set(cfg['conditions'])) != len(cfg['conditions']) or set(cfg['conditions']) - set(CONDITIONS):
        raise ValueError('Invalid or duplicate conditions')
    if not isinstance(cfg['repeats'], int) or cfg['repeats'] < 1: raise ValueError('repeats must be positive')
    cfg.setdefault('retrieval', {}); cfg['retrieval'].setdefault('k', 50); cfg['retrieval'].setdefault('anonymize', True)
    if not isinstance(cfg['retrieval']['k'], int) or cfg['retrieval']['k'] < 1: raise ValueError('retrieval.k must be positive')
    model = cfg.get('model', {})
    if model.get('backend') not in ('ollama', 'openai'): raise ValueError('model.backend must be ollama or openai')
    if not model.get('name'): raise ValueError('model.name required')
    for key, default in [('num_ctx', 131072), ('max_tokens', 2048), ('temperature', 0.0), ('timeout', 600)]:model.setdefault(key, default)
    if model['backend']=='ollama':
        model.setdefault('gpu_policy','full')
        if model['gpu_policy'] not in ('full','any','allow_cpu'): raise ValueError('gpu_policy must be full, any, or allow_cpu')
    if model['num_ctx'] <= model['max_tokens'] or model['max_tokens'] < 1: raise ValueError('Invalid context/output budget')
    for section in [model, cfg.get('embedding', {})]:
        if 'api_key' in section: raise ValueError('Use api_key_env, not a literal API key')
        if 'base_url' in section:
            parsed = urlsplit(section['base_url'])
            if parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.username or parsed.password or parsed.query:
                raise ValueError('Endpoint must be an HTTP(S) URL without credentials or query parameters')
    cfg['model'] = model
    return cfg


def settings(cfg):
    return {k: v for k, v in cfg.items() if k not in ('paths', 'workspace', '_config_path')}


def settings_hash(cfg):
    return digest(settings(cfg))


def code_hash():
    from .storage import file_hash
    files = [*sorted((ROOT/'dgx_signbank').rglob('*.py')), *sorted((ROOT/'prompts').glob('*.md'))]
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in files})
