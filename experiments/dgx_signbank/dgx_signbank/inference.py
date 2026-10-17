"""HTTP model adapters. No hidden retries; a failed generation is explicit."""
import json
import os
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def request_json(url, payload=None, api_key_env=None, timeout=600, overflow_probe=False):
    headers = {'Content-Type': 'application/json'}
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key: raise ValueError(f'Set environment variable {api_key_env}')
        headers['Authorization'] = 'Bearer ' + key
    req = Request(url, data=json.dumps(payload).encode() if payload is not None else None, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as response: return json.load(response)
    except HTTPError as exc:
        if overflow_probe:
            # Used ONLY for a public synthetic probe, never for corpus prompts.
            detail = exc.read(8192).decode('utf-8', errors='replace').lower()
            if exc.code in (400, 413, 500) and 'context' in detail and any(
                    term in detail for term in ('exceed', 'too long', 'larger than')):
                return {'overflow_rejected': True, 'http_status': exc.code}
        # Server bodies can echo private requests or secrets; preserve the status, not the body.
        raise RuntimeError(f'HTTP {exc.code} from model endpoint') from None


def parse_gloss(text, finish_reason):
    if finish_reason not in ('stop', 'eos', None): raise ValueError(f'Generation did not finish normally: {finish_reason}')
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 1: raise ValueError('Expected one nonempty gloss line; raw response preserved')
    result = re.sub(r'^Gloss:\s*', '', lines[0], flags=re.I)
    if not result or result.startswith('```'): raise ValueError('Invalid gloss response')
    return result


class ModelClient:
    def __init__(self, settings):
        self.settings = settings
        self.base = settings['base_url'].rstrip('/')
        self.key = settings.get('api_key_env')
        self.timeout = settings.get('timeout', 600)

    def call(self, route, payload=None):
        return request_json(self.base+route, payload, self.key, self.timeout)

    def identity(self):
        s = self.settings
        if s['backend'] == 'ollama':
            tags = self.call('/api/tags')['models']
            match = next((m for m in tags if m.get('name') == s['name'] or m.get('model') == s['name']), None)
            if match is None: raise ValueError(f"Model {s['name']} not installed on Ollama")
            show = self.call('/api/show', {'model': s['name']})
            lengths = [v for k, v in show.get('model_info', {}).items() if k.endswith('.context_length') and 'vision' not in k and isinstance(v,int)]
            capacity = max(lengths) if lengths else None
            if capacity is None: raise ValueError('Ollama did not report model context capacity')
            if s['num_ctx'] > capacity: raise ValueError('Requested context exceeds model context capacity')
            return {'backend': 'ollama', 'model': s['name'], 'digest': match.get('digest'),
                    'context_capacity': capacity, 'server_version': self.call('/api/version').get('version'),
                    'details': match.get('details', {})}
        models = self.call('/models')['data']
        match = next((m for m in models if m['id'] == s['name']), None)
        if match is None: raise ValueError('Configured model absent from server /models')
        capacity = match.get('max_model_len')
        if capacity and s['num_ctx'] > capacity: raise ValueError('Requested context exceeds server context capacity')
        revision = s.get('model_revision', '')
        if not revision or revision.startswith('REPLACE_'):
            raise ValueError('Set model_revision to the pinned weights/container provenance')
        # vLLM creates fresh timestamps and permission UUIDs on every /models call.
        stable = {k: match[k] for k in ('id', 'root', 'parent', 'max_model_len', 'owned_by') if k in match}
        return {'backend': 'openai', 'model': s['name'], 'server_model': stable,
                'context_capacity': capacity, 'model_revision': revision}

    def tokenize(self, messages):
        # vLLM's tokenizer is outside /v1 and uses the actual server chat template.
        root = self.base[:-3] if self.base.endswith('/v1') else self.base
        body = {'model': self.settings['name'], 'messages': messages, 'add_generation_prompt': True}
        extras = self.settings.get('request_extra', {})
        if any(k in extras for k in ('truncate_prompt_tokens', 'truncate', 'shift')):
            raise ValueError('Prompt truncation overrides are forbidden')
        for key in ('chat_template', 'chat_template_kwargs', 'add_generation_prompt',
                    'continue_final_message', 'add_special_tokens'):
            if key in extras: body[key] = extras[key]
        r = request_json(root+'/tokenize', body, self.key, self.timeout)
        if not isinstance(r.get('count'), int): raise ValueError('Tokenization endpoint did not return count')
        return r['count']

    def complete(self, messages, seed, max_tokens=None):
        s = self.settings; limit = max_tokens or s['max_tokens']; started = time.perf_counter()
        if s['backend'] == 'ollama':
            body = {'model': s['name'], 'messages': messages, 'stream': False, 'keep_alive': '30m',
                    'truncate': False, 'shift': False,
                    'options': {'num_ctx': s['num_ctx'], 'num_predict': limit,
                                'temperature': s['temperature'], 'seed': seed}}
            if 'think' in s: body['think'] = s['think']
            if 'use_mmap' in s: body['options']['use_mmap'] = s['use_mmap']
            raw = self.call('/api/chat', body)
            text = raw.get('message', {}).get('content', '')
            reason = raw.get('done_reason'); pt = raw.get('prompt_eval_count'); ct = raw.get('eval_count')
            if not raw.get('done'): raise ValueError('Ollama response is incomplete')
        else:
            pt_expected = self.tokenize(messages)
            if pt_expected + limit + 32 > s['num_ctx']: raise ValueError('Request exceeds context budget')
            body = {'model': s['name'], 'messages': messages, 'stream': False,
                    'max_tokens': limit, 'temperature': s['temperature'], 'seed': seed}
            extras = s.get('request_extra', {})
            if set(extras) & set(body): raise ValueError('request_extra cannot override experiment settings')
            body.update(extras)
            raw = self.call('/chat/completions', body)
            choice = raw['choices'][0]; text = choice['message'].get('content') or ''; reason = choice['finish_reason']
            pt = raw.get('usage', {}).get('prompt_tokens'); ct = raw.get('usage', {}).get('completion_tokens')
            if pt != pt_expected: raise ValueError('Tokenizer and generation prompt counts differ; check template/server settings')
        if not isinstance(pt, int) or not isinstance(ct, int): raise ValueError('Server omitted token counts')
        # Applied to every request, including a one-token prefill probe. Never accept a full window.
        if pt + s['max_tokens'] + 32 > s['num_ctx']: raise ValueError('Prompt fills context; possible truncation')
        return {'text': text, 'prompt_tokens': pt, 'completion_tokens': ct, 'finish_reason': reason,
                'latency_s': time.perf_counter()-started, 'raw': raw}

    def verify_no_truncation(self):
        if self.settings['backend'] != 'ollama': return {'method': 'server-tokenizer-counts', 'rejected': None}
        # A bounded, corpus-free request intentionally exceeds a tiny context.
        # Unknown JSON flags may be ignored by older Ollama versions: test behavior.
        body = {'model': self.settings['name'], 'stream': False, 'truncate': False, 'shift': False,
                'keep_alive': '30m', 'messages': [{'role': 'user', 'content':
                    'Synthetic context overflow guard. ' + ' '.join(f'guard{i:05d}' for i in range(8192))}],
                'options': {'num_ctx': 512, 'num_predict': 1, 'temperature': 0, 'seed': 7}}
        if 'think' in self.settings: body['think'] = self.settings['think']
        if 'use_mmap' in self.settings: body['options']['use_mmap'] = self.settings['use_mmap']
        result = request_json(self.base+'/api/chat', body, self.key, self.timeout, overflow_probe=True)
        if not result.get('overflow_rejected'):
            raise ValueError('Ollama overflow guard failed: server may ignore truncate/shift=false; update Ollama or use vLLM')
        return {'method': 'synthetic-overflow-rejection', 'rejected': True,
                'probe_num_ctx': 512, 'http_status': result['http_status']}

    def verify_runtime_context(self):
        if self.settings['backend'] != 'ollama': return {'backend': 'openai', 'gpu_verification': 'external-server'}
        models = self.call('/api/ps').get('models', [])
        active = next((m for m in models if m.get('name') == self.settings['name'] or m.get('model') == self.settings['name']), {})
        allocated = active.get('context_length')
        if not isinstance(allocated,int) or allocated < self.settings['num_ctx']:
            raise ValueError('Cannot verify allocated Ollama context; update Ollama and inspect ollama ps')
        size, vram = active.get('size'), active.get('size_vram')
        known = isinstance(size,int) and size>0 and isinstance(vram,int) and 0<=vram<=size
        policy = self.settings.get('gpu_policy','full')
        if policy!='allow_cpu' and (not known or vram<=0):
            raise ValueError('GPU placement unavailable or CPU fallback detected; inspect ollama ps and server GPU support')
        if policy=='full' and vram<size:
            raise ValueError('Full GPU offload required; partial CPU/GPU placement detected')
        return {'backend':'ollama','context_length':allocated,'size_bytes':size,'size_vram_bytes':vram,
                'gpu_fraction':min(1.0,vram/size) if known else None,'gpu_policy':policy}
