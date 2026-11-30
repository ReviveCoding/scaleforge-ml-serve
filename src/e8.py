"""G2 E8 offline plan validation and explicit, separately invoked experiment execution."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from e8_contract import ROOT, ARMS, design, checked, load_json
from e8_protocol import manifest
from e8_execute import Production, dispatch


def defaults(root, ram, vram):
    checked(ram > 0 and vram > 0, "positive RAM/VRAM budgets required")
    return dict(
        scope="production",
        budgets=dict(ram=ram, vram=vram),
        cache_bytes=8 * 1024**2,
        entries=128,
        ttl=60.0,
        subscriber_limit=128,
        retry_delay=0.5,
        max_retries=2,
        swap_threshold=0.0,
        random_seed=480617,
        cpu_loader="disk",
        primary_cap=6,
        history_root=str(root / "evidence/e7" if (root / "evidence/e7").is_dir() else root),
        inputs={},
        qualification={},
        authorities={
            "A": dict(scope="service", epoch="acl-v1", routes=["base", "bank"]),
            "B": dict(scope="service", epoch="acl-v1", routes=["base", "code"]),
        },
    )


def paths(hash_assets=False):
    base = Path(os.environ.get("G2_GPU_BASE", Path.home() / ".local/share/scaleforge/runtime"))
    paths = {
        "project_status": Path(
            os.environ.get("G2_PROJECT_STATUS", Path.home() / ".config/scaleforge/resources.json")
        ),
        "queue": Path(os.environ["G2_GPU_QUEUE_CHECK"]) if os.environ.get("G2_GPU_QUEUE_CHECK") else None,
        "gpu_python": Path(
            os.environ.get("G2_GPU_PYTHON", Path.home() / ".local/share/scaleforge/gpu-venv/bin/python")
        ),
        "gpu_packages": Path(os.environ.get("G2_GPU_PKG", base / "pkg")),
        "study": base / "study/runtime.py",
        "weights": base / "e5/assets/weights/model.safetensors",
        "bank": base / "e5/assets/adapters/bank/adapter_model.safetensors",
        "code": base / "e5/assets/adapters/code/adapter_model.safetensors",
        "prompt": base / "e5/assets/upstream/configs/model/baselines.yaml",
    }
    info = {}
    for key, p in paths.items():
        try:
            present = p is not None and p.exists()
        except OSError:
            present = False
        item = dict(path=str(p) if p else None, exists=present)
        if key in ("gpu_python", "queue"):
            item["executable"] = bool(present and p.is_file() and os.access(p, os.X_OK))
        if hash_assets and present and p.is_file() and key not in ("project_status", "gpu_python", "queue"):
            sha = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024**2), b""):
                    sha.update(chunk)
            item["sha256"] = sha.hexdigest()
        info[key] = item
    flags = {}
    if info["project_status"]["exists"]:
        status = json.loads(paths["project_status"].read_text(encoding="utf-8-sig"))
        flags = {
            k: status.get(k) for k in ("performance_experiments_allowed", "active_unrelated_dqv_workload")
        }
    from e8_assets import verify_assets

    return dict(
        paths=info,
        offline_assets=verify_assets(base, hashes=hash_assets),
        resource_policy=flags,
        G2_GPU_ID=os.environ.get("G2_GPU_ID"),
        device_measurements=None,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    init = sub.add_parser("freeze")
    init.add_argument("bundle", type=Path)
    init.add_argument("--ram-bytes", required=True, type=int)
    init.add_argument("--vram-bytes", required=True, type=int)
    env = sub.add_parser("environment")
    env.add_argument("--hash-assets", action="store_true")
    env.add_argument("--device-preflight", action="store_true")
    for mode in ("plan", "execute"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("stage", choices=ARMS)
        cmd.add_argument("--action")
        cmd.add_argument("--bundle", type=Path, required=True)
        cmd.add_argument("--job", type=Path)
        if mode == "execute":
            cmd.add_argument("--resume", action="store_true")
    return p


def main(argv=None, *, runtime_factory=Production):
    args = parser().parse_args(argv)
    if args.mode == "freeze":
        from run_bundle import initialize

        bundle = args.bundle.resolve()
        job = defaults(ROOT, args.ram_bytes, args.vram_bytes)
        initialize(bundle, e8_job=job)
        return dict(bundle=str(bundle), id=manifest(bundle)["bundle_id"], design=design(bundle)["sha256"])
    if args.mode == "environment":
        result = paths(args.hash_assets)
        if args.device_preflight:
            from gpu_preflight import check

            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["G2_GPU_ID"]
            result["device_measurements"] = check()
        return result
    bundle = args.bundle.resolve()
    job = load_json(args.job or bundle / "e8-job.json")
    if args.mode == "execute" and runtime_factory is Production:
        checked(ROOT == bundle, "invoke the frozen bundle/src/e8.py to execute")
    return dispatch(
        bundle,
        args.stage,
        args.action,
        job,
        runtime_factory(bundle, job),
        execute=args.mode == "execute",
        resume=getattr(args, "resume", False),
    )


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2, allow_nan=False))
