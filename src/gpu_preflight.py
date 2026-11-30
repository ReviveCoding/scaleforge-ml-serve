"""Check the Project11 resource decision and the selected physical GPU before use."""
import json
import os
from pathlib import Path
import subprocess

from telemetry_e7 import gpu_sample


def check_project_resources():
    status_path=Path(os.environ.get('G2_PROJECT_STATUS',Path.home() / ".config/scaleforge/resources.json"))
    status=json.loads(status_path.read_text(encoding='utf-8-sig'))
    if (status.get('performance_experiments_allowed') is not True
            or status.get('active_unrelated_dqv_workload') is not False):
        raise RuntimeError('Project11 resource status has not cleared device work')


def check(allow_self=False):
    check_project_resources()
    selector=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    if not selector or ',' in selector:
        raise ValueError('one physical GPU selector is required')
    # The site queue can reserve an idle GPU. Query its read-only executable by
    # argument vector; exit 0 permits this process, 75 means a temporary hold.
    queue_check=os.environ.get('G2_GPU_QUEUE_CHECK')
    if not queue_check:raise RuntimeError('G2_GPU_QUEUE_CHECK must identify the site queue checker')
    queue=subprocess.run([queue_check,selector],capture_output=True,text=True,timeout=12)
    if queue.returncode==75:raise InterruptedError('shared GPU queue is occupied')
    if queue.returncode:raise RuntimeError('shared GPU queue check failed')
    sample=gpu_sample(selector)
    if sample[-1]!='ok':raise RuntimeError('GPU health query failed: '+sample[-1])
    processes=subprocess.run(['nvidia-smi','--id='+selector,'--query-compute-apps=pid',
                              '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=12)
    if processes.returncode:raise RuntimeError('GPU process query failed')
    lines=processes.stdout.strip().splitlines()
    if any(not p.strip().isdigit() for p in lines):raise ValueError('invalid GPU process query')
    owners={int(p) for p in lines}
    if owners-({os.getpid()} if allow_self else set()):
        raise InterruptedError('another process is using the selected GPU')
    return sample
