import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest


@pytest.fixture
def setup(tmp_path):
    data=tmp_path/'data';data.mkdir()
    def write(name,rows):
        (data/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    pool=[{'text':f'pool {i}', 'gloss':'APPLE BOOK', 'doc_id':f'pool-doc-{i}', 'sent_idx':0} for i in range(4)]
    test=[{'text':f'test {i}', 'gloss':'APPLE BOOK', 'doc_id':f'test-doc-{i}', 'sent_idx':0} for i in range(2)]
    write('pool.jsonl',pool);write('test.jsonl',test)
    (data/'translations.json').write_text(json.dumps({'apple':['APPLE'],'book':['BOOK'],'unused':['UNUSED']}))
    (data/'signs.csv').write_text('main entry gloss label,entry/variant gloss label\nAPPLE,APPLE\nBOOK,BOOK\n')
    class Handler(BaseHTTPRequestHandler):
        calls=[];empty_next=False;digest="sha256:fixed";ignore_truncation=False;vram=1000
        def log_message(self,*args):pass
        def do_GET(self):
            result=({'models':[{'name':'test-model','digest':type(self).digest,'context_length':8192,'size':1000,'size_vram':type(self).vram},{'name':'test-embed','digest':'sha256:embedding'}]} if self.path!='/api/version' else {'version':'test'})
            self.send(result)
        def do_POST(self):
            d=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.calls.append((self.path,d))
            if self.path=='/api/show': self.send({'model_info':{'test.context_length':8192},'capabilities':['completion']})
            elif self.path=='/api/embed':self.send({'embeddings':[[1.0,float(len(s)%3+1)] for s in d['input']]})
            elif self.path=='/api/chat':
                if d.get('options',{}).get('num_ctx')==512 and not type(self).ignore_truncation:
                    self.send({'error':'the input length exceeds the context length'},status=400);return
                content='' if type(self).empty_next else 'APPLE BOOK';type(self).empty_next=False
                self.send({'message':{'content':content},'done_reason':'stop','prompt_eval_count':100,'eval_count':2,'done':True})
            else:self.send({'error':'unknown'})
        def send(self,d,status=200):
            b=json.dumps(d).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    cfg={'paths':{'pool':str(data/'pool.jsonl'),'test':str(data/'test.jsonl'),'signbank_csvs':[str(data/'signs.csv')],'translations':str(data/'translations.json'),'workspace':str(tmp_path/'work')},
         'model':{'backend':'ollama','base_url':base,'name':'test-model','num_ctx':8192,'max_tokens':32,'temperature':0.0,'think':False},
         'embedding':{'backend':'ollama','base_url':base,'model':'test-embed'},'retrieval':{'k':2,'anonymize':True},'conditions':['A','B','C','D'],'repeats':1,'seed':7,'bootstrap_resamples':50}
    import yaml
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    yield path,Handler
    server.shutdown();server.server_close();thread.join()


def test_prepare_freezes_full_dictionary_and_refuses_document_leakage(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare, bundle
    path,_=setup;c=load_config(path);prepare(c)
    b=bundle(c)
    assert b['dictionary']['entries']['unused']==['UNUSED']
    assert len(b['pool'])==4 and len(b['test'])==2
    with pytest.raises(FileExistsError):prepare(c)


def test_index_provenance_refuses_mutated_prepared_data(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare,bundle
    from dgx_signbank.preparation import build_index
    path,_=setup;c=load_config(path);prepare(c);build_index(c)
    (c['workspace']/'prepared/pool.jsonl').write_text('{}\n')
    with pytest.raises(ValueError,match='hash'):bundle(c)


def test_native_context_and_full_dictionary_reach_http_server(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,handler=setup;c=load_config(path);prepare(c);build_index(c);receipt=preflight(c)
    requests=[payload for url,payload in handler.calls if url=='/api/chat']
    assert requests and requests[-1]['options']['num_ctx']==8192
    assert any('UNUSED' in r['messages'][0]['content'] for r in requests)
    assert receipt['max_prompt_tokens']>=100
    assert all(r['truncate'] is False and r['shift'] is False for r in requests)
    assert receipt['overflow_guard']['rejected'] is True


def test_context_overflow_blocks_preflight(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,_=setup;c=load_config(path);c['model']['max_tokens']=8150
    prepare(c);build_index(c)
    with pytest.raises(ValueError,match='context'):preflight(c)


def test_rounds_are_separate_and_complete_results_evaluate(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    from dgx_signbank.evaluation import evaluate
    path,_=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);plan=make_plan(c)
    assert [j['condition'] for j in plan['jobs']]==['A','B','C','D']
    for _ in range(4):run_next(c)
    assert run_next(c) is None
    result=evaluate(c)
    assert len(result['runs'])==4
    assert all(r['n']==2 and r['sign_f1']==1 for r in result['runs'])
    assert result['copy_floor']['sign_f1']==1


def test_failed_output_requires_explicit_resume_and_preserves_raw_response(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    path,handler=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);make_plan(c)
    handler.empty_next=True
    with pytest.raises(ValueError):run_next(c)
    with pytest.raises(RuntimeError,match='resume'):run_next(c)
    result=run_next(c,resume=True)
    assert result['status']=='complete' and result['n']==2
    raw=(c['workspace']/'runs'/result['run_id']/'raw_responses.jsonl').read_text().splitlines()
    assert len(raw)==3


def test_document_overlap_is_rejected_before_dictionary_processing(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    path,_=setup;c=load_config(path)
    from pathlib import Path
    f=Path(c['paths']['test']);rows=[json.loads(l) for l in f.read_text().splitlines()]
    rows[0]['doc_id']='pool-doc-0';f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='Document leakage'):prepare(c)


def test_modified_config_cannot_resume_old_experiment(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare,bundle
    path,_=setup;c=load_config(path);prepare(c);c['model']['temperature']=1.0
    with pytest.raises(ValueError,match='settings changed'):bundle(c)


def test_vllm_adapter_counts_template_tokens_and_reads_usage(setup):
    from dgx_signbank.inference import ModelClient
    path,handler=setup
    from dgx_signbank.config import load_config
    c=load_config(path);url=c['model']['base_url']
    original=handler.do_POST
    def post(self):
        if self.path=='/tokenize':
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.calls.append((self.path,body));self.send({'count':10})
        elif self.path=='/v1/chat/completions':
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.calls.append((self.path,body));self.send({'choices':[{'message':{'content':'APPLE BOOK'},'finish_reason':'stop'}],'usage':{'prompt_tokens':10,'completion_tokens':2}})
        else:original(self)
    handler.do_POST=post
    client=ModelClient({**c['model'],'backend':'openai','base_url':url+'/v1'})
    r=client.complete([{'role':'user','content':'translate'}],7)
    assert r['text']=='APPLE BOOK' and r['prompt_tokens']==10
    assert any(route=='/tokenize' and payload['add_generation_prompt'] for route,payload in handler.calls)


def test_cli_help_is_available_without_model_or_data():
    import subprocess,sys
    r=subprocess.run([sys.executable,'-m','dgx_signbank','--help'],capture_output=True,text=True)
    assert r.returncode==0 and 'run-next' in r.stdout and 'preflight' in r.stdout


def test_source_snapshot_and_private_archive_are_created(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    path,_=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);make_plan(c);m=run_next(c)
    assert (c['workspace']/'source_snapshot.zip').is_file()
    assert m['source_snapshot_sha256']
    assert (c['workspace']/'backups'/(m['run_id']+'.zip')).is_file()


def test_development_split_never_uses_final_test_records(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.development import make_dev
    from dgx_signbank.storage import read_jsonl
    path,_=setup;c=load_config(path);result=make_dev(c,.5)
    from pathlib import Path
    dev=read_jsonl(Path(result['directory'])/'test.jsonl');pool=read_jsonl(Path(result['directory'])/'pool.jsonl')
    assert len(dev)==2 and len(pool)==2
    assert all(r['text'].startswith('pool ') for r in dev+pool)
    assert not {r['doc_id'] for r in dev}&{r['doc_id'] for r in pool}


def test_model_digest_cannot_change_between_matrix_conditions(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    path,handler=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);make_plan(c);run_next(c)
    handler.digest='sha256:changed'
    with pytest.raises(ValueError,match='model identity'):preflight(c)


def test_vllm_tokenizer_uses_generation_template_options(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.inference import ModelClient
    path,handler=setup;c=load_config(path);url=c['model']['base_url'];original=handler.do_POST
    def post(self):
        if self.path=='/tokenize':
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));self.calls.append((self.path,body));self.send({'count':10})
        else:original(self)
    handler.do_POST=post
    client=ModelClient({**c['model'],'backend':'openai','base_url':url+'/v1',
                       'request_extra':{'chat_template_kwargs':{'enable_thinking':False}}})
    assert client.tokenize([{'role':'user','content':'translate'}])==10
    body=next(body for route,body in handler.calls if route=='/tokenize')
    assert body['chat_template_kwargs']=={'enable_thinking':False}


def test_vllm_identity_ignores_server_restart_timestamp(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.inference import ModelClient
    path,handler=setup;c=load_config(path);url=c['model']['base_url'];original=handler.do_GET
    handler.created=1
    def get(self):
        if self.path=='/v1/models':self.send({'data':[{'id':'test-model','created':type(self).created,'permission':[{'id':f'perm-{type(self).created}'}],'owned_by':'vllm','max_model_len':8192}]})
        else:original(self)
    handler.do_GET=get
    client=ModelClient({**c['model'],'backend':'openai','base_url':url+'/v1','model_revision':'fixed-weight-sha'})
    a=client.identity();handler.created=2;b=client.identity()
    assert a==b


def test_ollama_ignoring_no_truncation_is_refused(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,handler=setup;c=load_config(path);prepare(c);build_index(c);handler.ignore_truncation=True
    with pytest.raises(ValueError,match='overflow'):preflight(c)
    assert not (c['workspace']/'preflight.json').exists()


def test_evaluation_refuses_completed_run_with_different_model(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    from dgx_signbank.evaluation import evaluate
    from dgx_signbank.storage import read_json,write_json
    path,_=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);make_plan(c);m=run_next(c)
    mp=c['workspace']/'runs'/m['run_id']/'manifest.json';changed=read_json(mp)
    changed['model_identity']['digest']='sha256:other';write_json(mp,changed)
    with pytest.raises(ValueError,match='model identity'):evaluate(c)


def test_preliminary_comparisons_use_declared_holm_family(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    from dgx_signbank.evaluation import evaluate
    path,_=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);make_plan(c)
    run_next(c);run_next(c);result=evaluate(c)
    assert result['preliminary'] is True and result['holm_family_size']==4
    assert len(result['comparisons'])==1
    metric=result['comparisons'][0]['sign_f1']
    assert metric['p_holm']==min(1.0,4*metric['p_bootstrap'])


def test_model_changing_during_run_cannot_produce_complete_result(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    from dgx_signbank.runner import make_plan,run_next
    from dgx_signbank.storage import read_json
    path,handler=setup;c=load_config(path);prepare(c);build_index(c);preflight(c);plan=make_plan(c)
    original=handler.do_POST
    def post(self):
        original(self)
        if self.path=='/api/chat':type(self).digest='sha256:changed-during-run'
    handler.do_POST=post
    with pytest.raises(ValueError,match='identity'):run_next(c)
    m=read_json(c['workspace']/'runs'/plan['jobs'][0]['run_id']/'manifest.json')
    assert m['status']=='failed' and m['provenance_failed'] is True
    handler.digest='sha256:fixed'
    with pytest.raises(ValueError,match='provenance'):run_next(c,resume=True)


@pytest.mark.parametrize('vram',[0,500,None,2000])
def test_full_gpu_policy_rejects_cpu_partial_or_unknown_placement(setup,vram):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,handler=setup;c=load_config(path);c['model']['gpu_policy']='full';handler.vram=vram
    prepare(c);build_index(c)
    with pytest.raises(ValueError,match='GPU'):preflight(c)


def test_preflight_records_gpu_allocation(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,_=setup;c=load_config(path);c['model']['gpu_policy']='full'
    prepare(c);build_index(c);receipt=preflight(c)
    assert all(p['runtime']['gpu_fraction']==1.0 for p in receipt['probes'])


def test_cpu_fallback_is_rejected_before_large_corpus_request(setup):
    from dgx_signbank.config import load_config
    from dgx_signbank.data import prepare
    from dgx_signbank.preparation import build_index,preflight
    path,handler=setup;c=load_config(path);handler.vram=0
    prepare(c);build_index(c)
    with pytest.raises(ValueError,match='GPU'):preflight(c)
    assert all(len(body['messages'])==1 for route,body in handler.calls if route=='/api/chat')


def test_doctor_checks_nvidia_and_ollama_without_dataset(setup,monkeypatch):
    from dgx_signbank.config import load_config
    from dgx_signbank.hardware import doctor
    import subprocess
    path,_=setup;c=load_config(path);c['model']['gpu_policy']='full'
    def run(args,**kwargs):
        assert args[0]=='nvidia-smi'
        return subprocess.CompletedProcess(args,0,stdout='NVIDIA GB10, 580.00\n',stderr='')
    monkeypatch.setattr(subprocess,'run',run)
    result=doctor(c)
    assert result['runtime']['gpu_fraction']==1.0
    assert 'GB10' in result['nvidia_smi']
    assert not (c['workspace']/'prepared').exists()


def test_preset_configs_preserve_data_paths_and_have_separate_workspaces(tmp_path):
    from dgx_signbank.presets import make_config
    from dgx_signbank.config import load_config,ROOT
    q=load_config(make_config('qwen35',ROOT/'configs/portable-ollama.yaml',tmp_path/'qwen.yaml'))
    g=load_config(make_config('gptoss120',ROOT/'configs/portable-ollama.yaml',tmp_path/'gpt.yaml'))
    assert q['model']['name']=='qwen3.5:35b' and q['model']['num_ctx']==262144
    assert g['model']['think']=='low' and g['model']['max_tokens']>=8192
    assert q['workspace']!=g['workspace'] and q['paths']['pool']==g['paths']['pool']
    assert q['model']['gpu_policy']==g['model']['gpu_policy']=='full'
    with pytest.raises(FileExistsError):make_config('qwen35',ROOT/'configs/portable-ollama.yaml',tmp_path/'qwen.yaml')


@pytest.mark.parametrize('preset,tag',[('qwen36','qwen3.6:35b-a3b'),('qwen38','qwen3.8:27b')])
def test_current_qwen_presets_use_explicit_tags_and_long_context(tmp_path,preset,tag):
    from dgx_signbank.presets import make_config
    from dgx_signbank.config import ROOT,load_config
    c=load_config(make_config(preset,ROOT/'configs/portable-ollama.yaml',tmp_path/(preset+'.yaml')))
    assert c['model']['name']==tag and c['model']['num_ctx']==262144
    assert c['model']['think'] is False


def test_configs_in_sibling_directories_do_not_share_workspace(tmp_path):
    from dgx_signbank.presets import make_config
    from dgx_signbank.config import ROOT,load_config
    a=load_config(make_config('qwen36',ROOT/'configs/portable-ollama.yaml',tmp_path/'qwen/config.yaml'))
    b=load_config(make_config('llama70',ROOT/'configs/portable-ollama.yaml',tmp_path/'llama/config.yaml'))
    assert a['workspace']!=b['workspace']


@pytest.mark.parametrize('preset,tag',[('gemma4dense','gemma4:31b'),('gemma4moe','gemma4:26b')])
def test_current_gemma_presets_use_new_family(tmp_path,preset,tag):
    from dgx_signbank.presets import make_config
    from dgx_signbank.config import ROOT,load_config
    c=load_config(make_config(preset,ROOT/'configs/portable-ollama.yaml',tmp_path/(preset+'.yaml')))
    assert c['model']['name']==tag and c['model']['num_ctx']==262144


@pytest.mark.parametrize('preset,tag',[('nemotron35','nemotron-3.5-lightning:30b'),('nemotron35super','nemotron-3.5-super:120b')])
def test_current_nemotron_presets_use_bounded_context(tmp_path,preset,tag):
    from dgx_signbank.presets import make_config
    from dgx_signbank.config import ROOT,load_config
    c=load_config(make_config(preset,ROOT/'configs/portable-ollama.yaml',tmp_path/(preset+'.yaml')))
    assert c['model']['name']==tag and c['model']['num_ctx']==262144
    assert c['model']['gpu_policy']=='full'
