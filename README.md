# ScaleForge-ML-Serve

ScaleForge-ML-Serve measures whether a model server can deliver the correct token sequence before a request's deadlines. It implements guarded block verification, adapter switching, request admission and queue scheduling for Qwen2.5-1.5B-Instruct. Requests retain their scheduled arrival times when the server queues, rejects or cancels them.

## Recorded results

On eight paired development seeds, extending guarded verification to two-field copy requests raised strict success from 84/128 to 93/128 and reduced model forward calls from 643 to 491. Both policies recorded zero parity or control errors. Independent policy selection and confirmation remain open. In a separate held-out formatting study, delimiter formatting produced 64/64 correct outputs against 36/64 with the original format. [E8 technical report](docs/technical-report.md) · [Evidence ledger](evidence/e8-followup/checkpoint.json) · [Résumé brief](docs/resume-brief.md)

On an RTX 4090 Laptop GPU, width-8 guarded verification met the strict endpoint for 31 of 128 structured requests. Single-token first-come, first-served decoding met it for 12 of the same 128 requests. Across eight paired seeds, 22 requests gained strict success and three lost it. The mean difference was 2.375 successes per 18-second arrival window. The paired bootstrap 95% interval was 0.25 to 4.625 and the exact two-sided sign-flip p-value was 0.125.

The endpoint requires an exact task answer, agreement with independent greedy decoding, and compliance with three timing limits. The first-token and final-response clocks start at scheduled arrival. The limits are 4.332 seconds to the first token, 0.722 seconds for the within-response p95 inter-token gap, and 7.219 seconds to the final answer. Rejected and timed-out requests stay in the denominator. The selected GPU condition completed 100, rejected 19 and timed out nine. Observed token and control violations were both zero.

The E8 offline records cover an independent recount of 125 totals across 25 conditions, service-time fitting from 128 CPU decisions, deadline calibration from 384 GPU decisions, and registration of distinct GSM8K questions. Release v0.1.1 preceded the E8 device pilots. The current evidence ledger covers 34 follow-up GPU starts, including ten completed results and 24 interruptions. The E7 performance comparison applies to its original structured workload.

## Reproduce the checks

Use Linux or WSL with Python 3.10 or 3.12. For continued development, clone the release bundle offline. For inspection or planning, extract the release ZIP and run the same commands from its top-level directory. Each export records its source commit.

```bash
git clone -b main scaleforge-ml-serve-v0.1.1.bundle scaleforge-ml-serve
cd scaleforge-ml-serve
```

### Offline verification

Use the current checkout for the E8 follow-up. The v0.1.1 bundle predates the device pilots. Run each verifier against the evidence from its own revision. These checks use the Python standard library.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
python3 -B scripts/verify_evidence.py
python3 -B scripts/verify_e8_followup.py
python3 -B tests/preexperiment_suite.py
PYTHONPATH=src:analysis:tests python3 -B -m unittest \
  test_review_repairs.LauncherLockTests \
  test_adapter_pilot.PilotTests.test_gpu_shell_entry_reaches_project_guard_without_model_packages
```

### Plan a pilot

To inspect the next GPU pilot, use a new bundle directory. Planning computes the cells and prerequisites without opening a model or starting a worker.

```bash
python3 -B src/e8.py freeze ./runs/plan-01 --ram-bytes 17179869184 --vram-bytes 8589934592
python3 -B src/e8.py plan E8.1 --action pilot --bundle ./runs/plan-01
```

### Device replay

For a live workload, restore the G2 runtime, the device interpreter and offline packages using the [device setup instructions](docs/reproduction.md#reconstruct-a-device-workload). The [E8 report](docs/technical-report.md) distinguishes completed measurements from interruptions. A saved plan alone contains no timing measurements.

## Repository guide

| Location | Contents |
| --- | --- |
| `src/` | Gateway, CPU and GPU serving policies, worker lifecycle, deadline models and stage execution |
| `analysis/` | Worker-event recount, paired comparisons, eligibility checks and reporting |
| `evidence/e7/` | Numeric event records, reference token IDs, scored requests and the original summary |
| `evidence/e8/` | Four original offline receipts and their result files |
| `experiment-design.json` | Stage dependencies, timing limits and experiment settings |
| `tests/` | In-memory worker, regression cases, launcher isolation and plan checks |

Read the [evidence and device setup](docs/reproduction.md), [E7 measurement report](docs/e7-results.ko.md) and [E8 experiment design](docs/experiment-design.ko.md) for the workload and evaluation details.
