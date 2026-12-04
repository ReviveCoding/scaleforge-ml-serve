# ScaleForge-ML-Serve résumé brief

Built and evaluated a multi-tenant LLM serving system for Qwen2.5-1.5B-Instruct with LoRA routing, guarded token verification and scheduled-arrival deadlines. The work spans runtime design, event-level measurement, paired experiments and recovery from interrupted GPU studies.

## Representative contributions

- **Extended guarded decoding to two-field copy requests** to improve deadline-qualified service. Paired each policy against fixed width-8 on identical arrivals and independently recounted token events. Strict success rose from 84/128 to 93/128 and model forward calls fell from 643 to 491 across eight development seeds on an RTX 4090 Laptop GPU. Keywords include speculative verification, LLM serving, PyTorch and paired evaluation.
- **Replicated a delimiter-format improvement on held-out inputs** to test exact string delivery. Compared two registered formats on the same 64 cases and checked token parity. Correct outputs rose from 36 to 64, with 28 gains, zero losses and zero token errors. Keywords include structured generation, output validation and held-out evaluation.
- **Built interruption-aware evidence accounting** to recover valid comparisons from device-limited research. Matched immutable offer journals to process lifetimes, raw checksums and settlements across 34 historical GPU starts. Preserved ten completed results and 24 interruptions, and identified eight reusable cells among ten raw windows in the four outstanding development matrices. Keywords include experiment infrastructure, checkpoint recovery, SHA-256 and provenance.

## Alternative contributions

- **Evaluated host-resident adapter switching** to reduce deadline failures. Compared disk and host loading under paired structured and mixed arrivals. Host residency recorded 93/128 strict successes against 61/128 for disk, with 32 gained and zero lost. The independent loader campaign remains on hold after interruption. Keywords include LoRA, adapter residency, serving latency and GPU memory.
- **Recovered interrupted experiment records** to keep GPU budgets auditable. Replayed process termination on both sides of research entry using three private locks and independently verified child exit records. Both launched test processes counted once, and a failed process creation counted zero. Keywords include process supervision, fault injection and reproducible measurement.
- **Designed a single-run confirmation matrix** to test a development gain under workload variation. Verified the registered nested-bootstrap calculation and checked seed exposure. The frozen grid selected 96 seeds, with 92.4% estimated power at observed variability and 59.6% under 1.5× variability. The proposed evaluation spans 384 windows across two policies and two workloads. Keywords include statistical power, bootstrap, AB/BA assignment and multiple comparisons.
- **Tested dedicated-worker recovery** to check whether interrupted requests could reach a client twice. Injected a disconnect, restarted the worker and joined the two delivery journals by original request. Observed zero duplicate deliveries across 16 normal requests and two controls in the registered case. Keywords include fault injection, idempotency and request accounting.

## Technical skills

Python, PyTorch, CUDA memory telemetry, Qwen, LoRA, KV caching, open-loop load generation, tenant isolation, latency analysis, paired experimental design, bootstrap power, Holm correction, WSL and reproducible release engineering.

The quantitative claims cover G2 serving and its declared workloads. Two-field verification remains at the development stage. [Technical report](technical-report.md) · [Numeric evidence](../evidence/e8-followup/two-field.json)
