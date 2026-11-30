# Evidence and device setup

## What the release can reproduce

The E7 evidence covers 136 arrival windows on CPU and GPU, with 2,176 normal requests and 272 controls. The independent verifier recomputes the counts from timestamped worker deliveries and reference token IDs. It reconciles each of the 2,176 scored requests with its seed, device and policy window, then checks the paired structured comparison, adapter timing aggregates and all four E8 receipt-to-result hashes. The fit and calibration used historical windows from separate devices, seeds, sessions and time ranges.

`evidence/e7/results/` contains projections of the original window records. Request bodies and audit text are represented by SHA-256 fingerprints for matching repeated inputs. The projection retains numeric answers, reference and emitted token IDs, timestamps, status and control outcomes. Non-numeric decoded text is fingerprinted. The analysis summary and offline result files retain their original bytes. `evidence/e7/source-digests.json` records the original window and oracle hashes. Projected window bytes have different hashes. The prior exposure index contains question identifiers and fingerprints.

| E8 record | Inputs and output |
| --- | --- |
| History | Recomputed 125 values from 25 measured conditions |
| Fit | 128 CPU decisions across eight windows, including 10 completions, 16 censored observations and 102 undispatched requests |
| Calibrate | 384 GPU decisions across 24 windows, using the previously fitted model |
| Register | 575 eligible unique GSM8K training questions. Assigned 64 to development, 32 to calibration, 32 to selection and 128 to the initial confirmation registry |

## Resume on a different computer

The Git bundle contains the development history and tag. Run `sha256sum -c SHA256SUMS` alongside the two release downloads before cloning. The ZIP supports planning and evidence checks without a Git checkout. Extract it to a local Linux filesystem before freezing a run. A frozen run records its input files and source paths. Create a fresh run bundle when a working directory has moved.

To continue a historical run at its original checkpoint, use the private research package. It includes the original checkout, runtime dependencies, device-specific assets and the four offline receipts. Its restore guide keeps the archived paths valid in a separate Linux workspace. Model weights, answer keys and local environment settings are distributed separately from GitHub.

## Reconstruct a device workload

The device path uses the original research runtime and locally provisioned model assets. The separate ScaleForge training project supplies the original model configuration and curation protocol. Its revision is recorded in [the data preparation script](../scripts/register_public.py).

1. Restore the G2 research checkout and its CPU or GPU runtime from the project backup. Retain the `study/`, `e5/study/`, `e5/history/` and `e5/assets/` layouts of that runtime.
2. From this repository, run `python3 scripts/import_workload.py /path/to/original/G2-checkout`. This validates each archived input before staging it under `data/`. The text inputs are local runtime assets. Git ignores them. Create a fresh bundle after import so that its manifest includes their exact bytes.
3. Configure the site resource decision, queue check, interpreter and model manifest for the intended hardware. Use `python3 -B src/e8.py environment --hash-assets` to inspect paths and fingerprints. Successful model execution also requires the pinned adapters, tokenizer and runtime dependencies.
4. Supply the reviewed job and its split-scoped inputs. Run `plan` for the intended stage and check its prerequisites. The historical results refer to the archived research bundle. A newly frozen bundle has a distinct identity and must satisfy its own receipt and resource checks before execution.

| Setting | Purpose |
| --- | --- |
| `G2_GPU_BASE`, `G2_CPU_BASE` | Root of the restored runtime for each device |
| `G2_GPU_PYTHON`, `G2_CPU_PYTHON`, `G2_GPU_PKG` | Device-specific interpreter and offline GPU package directory |
| `G2_MODEL_STORE`, `G2_ASSET_MANIFEST` | Migrated asset directory and verified model manifest |
| `G2_PROJECT_STATUS`, `G2_GPU_QUEUE_CHECK`, `G2_GPU_ID` | Site resource decision, queue checker and physical GPU selector |
| `G2_SHARED_LOCKS` | Shared directory for device locks across local runs |

Only development and calibration records have been published for the E8 predictors. The registration record contains identifiers and hashes. The answer keys and confirmation source texts remain in separate custody.
