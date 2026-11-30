"""Dependency-free, write-once evidence and explicit run identity checks."""
import hashlib
import json
import os
from pathlib import Path
import sys
from importlib import metadata
import platform
import tempfile


def save_new(path, obj):
    path = Path(path)
    payload = json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish complete bytes without replacing a destination created concurrently.
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.'+path.name, delete=False) as f:
            name = f.name
            f.write(payload)
        os.link(name, path)
    finally:
        if name is not None:
            Path(name).unlink()


def run_identity(root, device):
    root = Path(root)
    dependencies={}
    for name in ('design','design_e5','runtime','serving','engine','engine_e5','outputs',
                 'gpu_diagnostic','fetch_adapters','fetch_model','workload',
                 'scaleforge.modeling.prompts','scaleforge.evaluation.answers'):
        filename=getattr(sys.modules.get(name),'__file__',None)
        if filename:
            path=Path(filename).resolve()
            dependencies[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    configs={}
    if 'G2_BASE' in os.environ:
        default=Path(os.environ['G2_BASE'])/'e5/assets'
        asset_roots={Path(getattr(sys.modules.get(m),'ASSETS',default)).resolve()
                     for m in ('design','outputs')}
        for assets in asset_roots:
            for pattern in ('adapters/*/adapter_config.json','upstream/configs/model/baselines.yaml',
                            'weights/*.json','weights/*.txt','weights/*.jinja'):
                for path in assets.glob(pattern):
                    configs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    history=getattr(sys.modules.get('outputs'),'HISTORY',None)
    if history is not None:
        manifest=Path(history)/'vendor/original/evidence/execution_manifest.json'
        configs[str(manifest)]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    packages={}
    for name in ('torch','transformers','tokenizers','peft','safetensors','accelerate'):
        try:packages[name]=metadata.version(name)
        except metadata.PackageNotFoundError:packages[name]=None
    bundle = root/'bundle.json'
    bundle_fields = {'bundle_id':json.loads(bundle.read_bytes())['bundle_id']} if bundle.is_file() else {}
    return dict(**bundle_fields, schema=2, device=device, imports=dependencies, configs=configs, packages=packages, python=platform.python_version(),
                platform=platform.platform(), cpus=sorted(os.sched_getaffinity(0))[:4],
                environment={k: v for k,v in os.environ.items() if k in ('G2_BASE', 'G2_PRIMITIVE_CACHE_CAPACITY', 'OMP_NUM_THREADS', 'OMP_WAIT_POLICY', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'OPENBLAS_NUM_THREADS', 'DNNL_PRIMITIVE_CACHE_CAPACITY', 'ONEDNN_PRIMITIVE_CACHE_CAPACITY')},
                inputs={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for folder, pattern in [('src', '*.py'), ('data', '*.json')]
                        for p in sorted((root/folder).glob(pattern))})


def verify_frontend(engine, front):
    if (front.weight_hash!=engine.weight_hash or front.asset_hashes!=engine.asset_hashes
            or front.eos!=engine.eos or front.tok.pad_token_id!=engine.tok.pad_token_id
            or front.prompt!=engine.prompt):
        raise ValueError('frontend and engine release identities differ')
    directory=Path(front.tok.name_or_path)
    for filename,digest in front.asset_hashes.items():
        if hashlib.sha256((directory/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError('frontend asset differs from manifest: '+filename)


def run_destination(path, identity, resume=False):
    if path is None:
        raise ValueError('an explicit fresh --output destination is required')
    path = Path(path)
    if resume:
        manifest = path/'identity.json'
        if not manifest.is_file() or json.loads(manifest.read_text()) != identity:
            raise ValueError('resume identity differs or is absent; use a fresh destination')
        if (path/'finished.json').exists():
            raise FileExistsError('completed run is sealed')
    else:
        path.mkdir(parents=True, exist_ok=False)
        save_new(path/'identity.json', identity)
    return path


def preserve_metadata(path, current, keys, required=False):
    path = Path(path)
    if path.exists():
        prior = json.loads(path.read_text())
        if any(prior.get(k) != current.get(k) for k in keys):
            raise ValueError('resume metadata differs; use a fresh destination')
    else:
        if required:raise ValueError('resume metadata is absent; use a fresh destination')
        save_new(path, current)
