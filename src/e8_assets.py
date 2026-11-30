"""Verify both migrated file locations and the exact offline tree opened by the archived engine."""

import os
from pathlib import Path
from e8_contract import checked, load_json, sha_file

MIGRATED = Path(os.environ.get("G2_MODEL_STORE", Path.home() / ".local/share/scaleforge/models"))
DEFAULT_MANIFEST = MIGRATED / "manifests/G2_MODEL_ASSETS.json"


def verify_assets(base, *, hashes=False, required=False):
    manifest = Path(os.environ.get("G2_ASSET_MANIFEST", DEFAULT_MANIFEST))
    if not manifest.is_file():
        checked(not required, "offline asset manifest missing")
        return dict(manifest=str(manifest), ready=False, files=[])
    expected = load_json(manifest)
    checked(expected["model"] == "Qwen/Qwen2.5-1.5B-Instruct", "different model family")
    rows = []
    for file in expected["files"]:
        group, relative = file["relative_path"].split("/", 1)
        checked(
            group in ("weights", "adapters")
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts,
            "invalid asset path",
        )
        copied = (
            MIGRATED / ("base/Qwen2.5-1.5B-Instruct_G2" if group == "weights" else "adapters/G2_ScaleForge")
        ) / relative
        path = base / "e5/assets" / group / relative

        def inspect(p):
            try:
                present = p.is_file() and p.stat().st_size == file["bytes"]
            except OSError as exc:
                return dict(path=str(p), size_matches=False, digest_matches=None, error=exc.strerror)
            return dict(
                path=str(p),
                size_matches=present,
                digest_matches=sha_file(p) == file["sha256"] if hashes and present else None,
            )

        rows.append(
            dict(
                file=file["relative_path"],
                expected=file["sha256"],
                migrated=inspect(copied),
                runtime=inspect(path),
            )
        )
    checked(
        {
            "weights/model.safetensors",
            "weights/tokenizer.json",
            "adapters/bank/adapter_model.safetensors",
            "adapters/code/adapter_model.safetensors",
        }
        <= {r["file"] for r in rows},
        "incomplete asset manifest",
    )
    ready = all(r["runtime"]["size_matches"] and (not hashes or r["runtime"]["digest_matches"]) for r in rows)
    checked(ready or not required, "offline runtime asset fingerprint mismatch")
    return dict(
        manifest=str(manifest),
        manifest_sha256=sha_file(manifest),
        files=rows,
        ready=ready,
        hashes_checked=hashes,
    )
