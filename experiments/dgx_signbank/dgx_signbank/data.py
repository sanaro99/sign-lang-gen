"""Freeze inputs once. Subsequent stages read only verified private snapshots."""
from datetime import datetime, timezone
import shutil
from .config import ROOT, settings, settings_hash
from .dictionary import build_dictionary
from .storage import read_jsonl, write_jsonl, write_json, read_json, file_hash, digest, locked


def records(path):
    rows = read_jsonl(path); seen = set()
    if not rows: raise ValueError(f'Empty input {path}')
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('text', 'gloss', 'doc_id')):
            raise ValueError('Each record requires nonempty text, gloss, doc_id')
        if row['text'] in seen: raise ValueError('Duplicate source text is not a stable item identity')
        seen.add(row['text']); row['id'] = digest(row['text'])[:24]
    return rows


def prepare(cfg):
    work = cfg['workspace']; work.mkdir(parents=True, exist_ok=True)
    with locked(work/'.workspace.lock'):
        dest = work/'prepared'
        if dest.exists(): raise FileExistsError('Prepared inputs exist; use a new workspace for a new experiment')
        pool, test = records(cfg['paths']['pool']), records(cfg['paths']['test'])
        if {r['doc_id'] for r in pool} & {r['doc_id'] for r in test}: raise ValueError('Document leakage between pool and test')
        if {r['text'] for r in pool} & {r['text'] for r in test}: raise ValueError('Exact source leakage between pool and test')
        dictionary = build_dictionary(cfg['paths']['signbank_csvs'], cfg['paths']['translations'])
        staging = work/'prepared.staging'
        if staging.exists(): raise FileExistsError('Staging directory exists from failed prepare; inspect/remove it before retry')
        staging.mkdir()
        try:
            write_jsonl(staging/'pool.jsonl', pool); write_jsonl(staging/'test.jsonl', test)
            write_json(staging/'dictionary.json', dictionary)
            for name in ['current', 'minimal']: shutil.copyfile(ROOT/'prompts'/f'{name}.md', staging/f'{name}.md')
            artifacts = {p.name: file_hash(p) for p in staging.iterdir() if p.is_file()}
            metadata = {'created_utc': datetime.now(timezone.utc).isoformat(), 'artifacts': artifacts,
                        'settings': settings(cfg), 'settings_hash': settings_hash(cfg),
                        'source_hashes': {k: file_hash(cfg['paths'][k]) for k in ['pool', 'test', 'translations']},
                        'pool_n': len(pool), 'test_n': len(test), 'dictionary_keys': len(dictionary['entries']),
                        'dictionary_candidates': sum(map(len, dictionary['entries'].values()))}
            metadata['fingerprint'] = digest({'artifacts': artifacts, 'settings_hash': metadata['settings_hash']})
            write_json(staging/'manifest.json', metadata); staging.rename(dest)
        except BaseException:
            # Incomplete staging is deliberately retained for inspection.
            raise
    return metadata


def bundle(cfg):
    path = cfg['workspace']/'prepared'; meta = read_json(path/'manifest.json')
    if settings_hash(cfg) != meta['settings_hash']: raise ValueError('Config settings changed; use a new workspace')
    for name, expected in meta['artifacts'].items():
        if file_hash(path/name) != expected: raise ValueError(f'Prepared artifact hash mismatch: {name}')
    return {'pool': read_jsonl(path/'pool.jsonl'), 'test': read_jsonl(path/'test.jsonl'),
            'dictionary': read_json(path/'dictionary.json'), 'manifest': meta,
            'prompts': {k: (path/f'{k}.md').read_text(encoding='utf-8') for k in ['current','minimal']}}
