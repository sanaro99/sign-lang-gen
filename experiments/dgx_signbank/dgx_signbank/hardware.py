"""Local NVIDIA visibility plus actual model-server placement, without corpus access."""
from datetime import datetime, timezone
import subprocess
from urllib.parse import urlsplit
from .inference import ModelClient
from .storage import write_json


def doctor(cfg):
    model = cfg['model']
    if model['backend']!='ollama': raise ValueError('This hardware diagnostic targets the local Ollama setup')
    if urlsplit(model['base_url']).hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('Run doctor on the Spark against its loopback Ollama endpoint; client hardware cannot verify a remote host')
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],
                              capture_output=True,text=True,timeout=20,check=False)
    except (FileNotFoundError,subprocess.TimeoutExpired):
        raise ValueError('nvidia-smi unavailable; verify the Spark NVIDIA driver') from None
    if result.returncode or not result.stdout.strip(): raise ValueError('nvidia-smi could not find an NVIDIA GPU')
    client=ModelClient(model);identity=client.identity()
    probe=client.complete([{'role':'user','content':'Reply with OK.'}],cfg['seed'],max_tokens=1)
    runtime=client.verify_runtime_context()
    if not runtime.get('gpu_fraction'): raise ValueError('Doctor requires GPU placement even with allow_cpu configured')
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'nvidia_smi':result.stdout.strip(),
            'model_identity':identity,'runtime':runtime,'probe_prompt_tokens':probe['prompt_tokens'],
            'cuda_backend_note':'Placement plus NVIDIA visibility is checked; confirm the CUDA backend in Ollama startup logs. This is not a CUDA profiler trace.'}
    write_json(cfg['workspace']/'hardware.json',report)
    return report
