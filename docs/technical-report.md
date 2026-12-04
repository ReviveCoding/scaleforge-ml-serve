# ScaleForge-ML-Serve research report

## Research decision

Extending guarded verification to two-field copy requests raised strict success from **84 to 93 of 128** scheduled normal requests on the development workload. It reduced model forward calls from **643 to 491**. Eight paired seeds support the development comparison. **Hold** is the current decision. The registered power calculation selected 96 fresh seeds, and the independent policy-selection evidence required to open confirmation is outstanding. The delimiter-format study has a separate, completed held-out result. [Numeric field comparison](../evidence/e8-followup/two-field.json) · [Historical evidence ledger](../evidence/e8-followup/checkpoint.json)

## Objective, architecture and algorithms

The research asks when a server can deliver an exact answer and reproduce independent greedy token output within an interactive latency budget. The open-loop generator schedules requests before execution. A tenant-aware gateway applies authorization, admission, cancellation and queueing. The backend runs Qwen2.5-1.5B-Instruct with bank and code LoRA adapters. The experiments vary one serving policy or a prespecified group of policies while holding the paired offered trace fixed. CPU inference has its own device identity and four-logical-CPU configuration.

The verification path extracts a candidate sequence from a supported copy request and checks proposed tokens against the model. The worker advances through matching tokens and handles mismatches through canonical decoding and cache realignment. The two-field treatment allows the parsed, selected field of a two-code request to use that verification path. The control uses the fixed width-8 policy. Both run on the same physical RTX 4090 Laptop GPU with BF16 weights. The model weight SHA-256 is `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`.

## Experimental units, workloads and endpoint

Each structured window offers 16 normal requests in two waves plus one authorization control and one cancellation control. The arrival window spans 18 seconds. Short and long inputs exercise structured tasks, adapter routes and tenant identities. Mixed workloads introduce registered arithmetic questions. Arithmetic accuracy uses unique questions as its unit. String formatting uses its own held-out cases. Development, calibration, policy selection and confirmation retain separate identities and denominators.

For normal original request (i), strict success is the product of five indicators. They require a completed exact answer, token parity, a first token within 4.331527 seconds, a within-response p95 inter-token gap within 0.721921 seconds and completion within 7.219212 seconds. First-token and completion clocks start at scheduled arrival. Each offered original can contribute at most one success. Rejected, timed-out, aborted, deferred and incomplete originals stay in the denominator. The score includes full-output and applicable partial-prefix parity checks and evaluates controls separately. For seed (s), the paired effect is the candidate success count minus the control count. A five-window design averages those differences inside each seed before inference.

## Results by comparison

| Study and population | Measured result | Decision |
| --- | --- | --- |
| E7 structured verification, eight paired GPU seeds | Width-1 12/128 and width-8 31/128. There were 22 gains and three losses. | Historical development baseline |
| E8.1 adapter residency, paired structured and mixed windows | Disk 61/128 and host residency 93/128. There were 32 gains and zero losses. | Positive pilot. Independent loader campaign held after interruption |
| E8.0 structured GPU baseline | Guard Verify 75/128, canonical 42/128, scalar 25/128 | Validated baseline |
| E8.6 arithmetic at the primary cap | Scratch 13/64 and equal-budget direct 10/64 in development. Independent selection yielded 3/32 and 5/32. | Scratch closed before confirmation |
| Held-out string formatting | Original 36/64 and delimited 64/64, with 28 newly correct, zero lost and zero token errors | Completed held-out replication |
| E8.8 batching | Full 84/128, chunk 19/128 and mixed batch 20/128 | Mixed batch failed development promotion |
| E8.8 retry policies | Fixed retry 70/128, backoff 59/128 and allocation 53/128 | Neither treatment advanced |
| E8.8 dedicated worker recovery | One injected interruption and one restart across 18 original offers. Zero duplicate deliveries. | Passed this recovery case |
| E8.8 field verification | Width-8 84/128 and two-field 93/128 | Passed development. Independent confirmation pending |

The table preserves each study's comparator, workload and scope. Matching counts in different rows belong to different experiments. The historical E7 audit independently reconstructed 125 totals across 25 conditions. [Historical evidence ledger](../evidence/e8-followup/checkpoint.json)

## Two-field ablation and cost

| Endpoint | Fixed width-8 | Two-field |
| --- | ---: | ---: |
| Strict successes / normal offers | 84/128 | 93/128 |
| Final-correct / normal offers | 105/128 | 112/128 |
| Final-correct / long offers | 51/64 | 54/64 |
| Exact task answers / normal offers | 113/128 | 113/128 |
| First-token deadline met | 94/128 | 102/128 |
| Model forward calls | 643 | 491 |
| Verification calls | 110 | 136 |
| Proposed / accepted tokens | 736 / 736 | 924 / 902 |
| Replayed / rollback counters | 0 / 0 | 50 / 6 |
| Median first-token latency, seconds | 2.680 | 2.387 |
| Median final-response latency, seconds | 3.499 | 2.910 |
| p95 first-token latency, seconds | 7.195 | 6.597 |
| Peak sampled process RSS, bytes | 2,039,435,264 | 2,039,705,600 |
| Peak reserved CUDA memory, bytes | 3,653,238,784 | 3,655,335,936 |

Each arm completed 127 normal requests and rejected one. The latency summaries cover the 127 observed responses per arm. The increase was 7.03125 percentage points, or 10.71% relative to fixed width-8. Fourteen offers gained strict success and five lost it. Forward calls fell by 23.64% while verification calls and replay work increased. Both arms recorded zero parity and control errors. These counters do not establish an energy saving.

The eight seed differences were 6, −4, 3, −1, 1, 0, 0 and 4, giving a mean of 1.125 strict successes per registered window. Original offer journals, process lifetimes, checksums and signed-off settlements locate seven complete pairs in one process session and one complete pair in its successor. Identical offered-trace digests bind the arms within every seed. [Numeric field comparison](../evidence/e8-followup/two-field.json)

## Power, selection and independent confirmation

The frozen analyzer uses a practical effect of one additional strict success per serving unit, 1,000 simulated trials per grid point and 30,000 bootstrap resamples per trial. The smallest registered sample reaching 80% power under observed variability is 96 seeds.

| Seeds | 16 | 24 | 32 | 48 | 64 | 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observed variability | 28.4% | 37.3% | 48.9% | 66.7% | 77.9% | 92.4% |
| 1.5× variability | 16.1% | 21.4% | 25.2% | 36.4% | 45.3% | 59.6% |

The 1.5× sensitivity reaches only 59.6% at the largest registered size. The feasibility check found zero seed overlap against 272 prior device, session and seed records. The planned AB/BA allocation is 48/48. Each arm must run both a structured window and a 25% mixed window at cap six. The four guard metrics share the corresponding measured windows. That requires **384 physical windows**, 6,144 normal presentations and 768 controls in one registered run. The nominal arrival horizons sum to 6,912 seconds. Measured structured development windows took 36.8–50.8 seconds including setup and scoring. Mixed-window confirmation runtime remains unmeasured.

The acquired serving-selection cohort on JwB contains the guard-verify arm for deadline prediction. It supplies no independent choice between two-field and width-8. The serving Holm family remains open while candidate eligibility is unresolved. The confirmation rule requires a mean gain of at least one, a positive lower 95% confidence bound, zero permitted loss under the one-sided 95% bounds for protected populations, zero parity and control errors, and Holm-adjusted significance. An interrupted enrolled claim remains in the family with p=1. No E8.9 confidence interval, adjusted significance or promotion has been observed. [Power inputs and rates](../evidence/e8-followup/two-field.json)

## Device limits, failures and outstanding research

The reconciled follow-up ledger contains 34 historical GPU starts, ten completed results and 24 interruptions. Three completed results were normal negative findings. The adaptive-width, load, sharing and worker matrices total 544 cells. Ten older raw windows survive. Eight cells belong to complete, reusable within-session comparisons, leaving 536 measurements at this checkpoint. The existing 14-start development budget comprises 11 planned partitions and three repair-only starts. The sharing design allocates one process per seed and no repair-only starts. [Partition and attempt ledger](../evidence/e8-followup/checkpoint.json)

The prior worker run increased board memory use by 10,675 MiB against an 8,192 MiB ceiling, an excess of 2,483 MiB. Reserved CUDA memory at window entry rose from 3,470 MiB with one worker to 6,938 MiB with two. The last board-memory trough occurred 4.47 seconds after a two-worker window, during the transition toward one worker. The base tensor payload is 2,944.4 MiB and each adapter payload is 70.4 MiB. File payload, allocator reservation and device-wide free-memory change measure different quantities. The traces lack an allocation breakdown for KV cache, temporary verification buffers, fragmentation and delayed release at the switch. The revised transition synchronizes and releases unused cached blocks before construction. A hardware qualification is still required for independent workers under the original ceiling.

Windows and WSL admit a GPU partition only after 300 seconds of continuous eligible observations. The native launcher enforces four CPUs, a 10 GiB memory scope and zero swap. A missing sample, an occupied lease, conflicting project work or a resource threshold can defer execution before a research start. The live host check found both open project sessions and an external project workload while GPU compute ownership and reservations were empty. A separately registered native dispatcher can recheck the existing slots after the projects become idle and their sessions close.

On December 4, the replacement Windows dispatcher verified that both earlier managers had exited. At 17:35 UTC, Windows had 7,187 MiB available. Load cleared its 6,778 MiB RAM floor and Width fell below its 11,465 MiB floor. At 17:53 UTC a fresh Load preflight read 13,673 MiB, with no GPU owner or reservation. Open project sessions and an external workload still prevented admission. No continuation GPU process had started at this checkpoint. The 16 measured structured windows give a median duration of 39.47 seconds. Applying that median to 384 windows gives 4.21 hours of measurement under the assumption that mixed windows take the same time. Mixed-workload timing and single-run setup remain outstanding.

An interruption rehearsal used real OS processes and private file locks on the research host. Terminating the child immediately before or after its research entry marker consumed one start in each fixture. A failed process creation consumed zero. When the manager exited after the child returned, the recorded exit status, registered command and child process group allowed its settlement to be completed once. These checks exercised the execution ledger without loading a model. Hardware memory release during independent-worker turnover still requires a physical GPU measurement.

CPU planning uses an isolated copy of the frozen bundle. The earlier isolated CPU process returned −15 after a shared-workload conflict and produced no trial. The windows branch needs a passed isolated result. Formats, correction and isolated precision have independent plans, and precision windows needs a passed precision result. Deadline-scheduler evaluation needs a third physical device with genuine arrival, dispatch, delivery and terminal observations. A prospective feature-only rollback pair now binds an original and updated prefix from the measured workload with identical weights and a restoration fingerprint. Its live restart, latency, reference correctness and memory outcomes remain open.

## Reproduction and scope

Run `python3 -B scripts/verify_e8_followup.py` from the release root. It reconstructs request and seed counts, checks same-session offers, and recomputes the measured transitions from the distributed numeric records. The private research package also contains the original journals, event streams, source registrations, settlements and model retrieval pointers. The frozen release is `5d3c68b3768a47d76b941499f55bad382005c193` and the frozen bundle is `de31aa4abbb94451b6e968baec3b843b`. Its raw field receipt starts with `43a4ded34f48`, and the separate power receipt starts with `54041cdfaeab`.

The evidence supports held-out string-format replication, a development-stage serving gain for two-field verification, and the stated negative decisions for arithmetic selection, batching and retry policies. Independent two-field confirmation, performance on other physical devices and load-specific robustness remain open. All figures above concern G2 serving or its stated task workload. Training performance from the upstream ScaleForge-ML project is outside these comparisons.
