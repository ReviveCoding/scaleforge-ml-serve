"""Stage the original device workload from a verified local research checkout."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from e8_contract import checked, digest, load_json
from e8_data import validate_formats


def read_formats(source, warmup_digest):
    fields = {}
    nodes = ast.parse((source / "src/e8_data.py").read_bytes()).body
    for node in nodes:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        name = node.targets[0]
        if isinstance(name, ast.Name):
            if name.id == "PROMPTS":
                fields.update(ast.literal_eval(node.value))
            elif name.id == "FINAL_TEMPLATE":
                fields["final"] = ast.literal_eval(node.value)
    runner = ast.parse((source / "src/run_gpu.py").read_bytes())
    warmups = {n.value for n in ast.walk(runner)
               if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and digest(n.value) == warmup_digest}
    checked(len(warmups) == 1, "archived warmup does not match the release")
    fields["warmup"] = warmups.pop()
    return validate_formats(fields)


def stage(source, destination):
    spec = load_json(ROOT / "DATA_MANIFEST.json")
    payloads = {}
    for name, expected in spec["workload_files"].items():
        data = (source / "data" / name).read_bytes()
        checked(hashlib.sha256(data).hexdigest() == expected, "archived workload differs: " + name)
        payloads[name] = data
    formats = read_formats(source, spec["answer_format_sha256"]["warmup"])
    payloads["answer_formats.json"] = (json.dumps(formats, ensure_ascii=False, indent=2) + "\n").encode()
    for name, data in payloads.items():
        target = destination / name
        if target.is_symlink() or (target.exists() and target.read_bytes() != data):
            raise FileExistsError("different local input already exists: " + name)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        for name, data in payloads.items():
            staged = Path(tmp) / name
            staged.write_bytes(data)
            try:
                os.link(staged, destination / name)
            except FileExistsError:
                target = destination / name
                if target.is_symlink() or target.read_bytes() != data:
                    raise
    return sorted(payloads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="original G2 project containing src/ and data/")
    args = parser.parse_args()
    for name in stage(args.checkout, ROOT / "data"):
        print(name)
