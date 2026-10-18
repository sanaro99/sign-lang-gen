import pytest
from test_pipeline import setup


def test_real_pipeline_smoke_uses_synthetic_data_and_explicit_cpu_policy(setup,tmp_path):
    from dgx_signbank.smoke import run_smoke
    from dgx_signbank.config import load_config
    from dgx_signbank.storage import read_json
    path,handler=setup;base=load_config(path);handler.vram=0
    dest=tmp_path/'smoke'
    report=run_smoke(dest,base['model']['base_url'],'test-model','test-embed',allow_cpu=True,num_ctx=2048)
    assert report['status']=='passed' and report['completed_runs']==4 and report['predictions']==8
    assert report['research_result'] is False and report['gpu_policy']=='allow_cpu'
    c=load_config(dest/'config.yaml')
    assert c['paths']['test'].startswith(str(dest)) and c['workspace']==dest/'work'
    assert c['model']['num_ctx']==2048
    assert c['model']['use_mmap'] is True
    assert all(body['options'].get('use_mmap') is True for route,body in handler.calls if route=='/api/chat')
    rendered=read_json(dest/'work/rendered-B.json')
    assert 'UNUSED' in str(rendered['messages'])
    with pytest.raises(FileExistsError):run_smoke(dest,base['model']['base_url'],'test-model','test-embed',allow_cpu=True)


def test_smoke_keeps_gpu_requirement_without_explicit_cpu_opt_in(setup,tmp_path):
    from dgx_signbank.smoke import run_smoke
    from dgx_signbank.config import load_config
    path,handler=setup;base=load_config(path);handler.vram=0
    with pytest.raises(ValueError,match='GPU'):
        run_smoke(tmp_path/'smoke',base['model']['base_url'],'test-model','test-embed')
