# Best recorded Mac + RTX 5090 results: reviewed 3 December 2026

All measurements below were made **1 December**, on the MacBook M5 Max and RTX 5090
Thunderbolt 5 dock. No new GPU run was made for this update. The older dated pages
remain historical comparisons. A higher figure under different conditions is a new row,
not a replacement for an older row.

Thanks to Ash Hart ([@ashhart](https://github.com/ashhart)) for
[TensorFold](https://github.com/ashhart/TensorFold) and to Mia
([@MiaAI-Lab](https://github.com/MiaAI-Lab)) for the
[v3.5 recipe and speed patches](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-5090-TensorFold).
The engine, the patches and incoai's draft model are their work, not ours.

Receipts: [copied JSONL and source hashes](../benchmarks/rtx5090-2026-12-01/).
Single-stream decode is `(completion_tokens - 1) / (last delta - first delta)`;
prefill is prompt tokens / client time to first token. Burst throughput is total
completion tokens / the whole concurrent burst wall time. These boundaries differ.

## Maximum stream count and throughput on the Mac RTX 5090

**Measured 1 December 2026: 20 simultaneous streams ran without DFlash2; 17 ran with
DFlash2. The highest total throughput was at 16 streams, not at the highest count.**
Eighteen streams with DFlash2, 2K context and a 1.8 GiB reserve aborted at startup
(exit 134), so this is not a successful 18-stream result.

Inkling 2 Mini NVFP4, greedy, 200 tokens per request. Totals include all streams'
completed tokens divided by burst wall time. The per-stream column is **median total /
stream count**, an equal-share figure, not each request's separately measured decode rate.
These are the best recorded configurations at each count, **not one fixed-settings scaling
sweep**: builds, context, drafting policy and resident replay differ. All source rows,
including slow repeats, are in [burst.jsonl](../benchmarks/rtx5090-2026-12-01/burst.jsonl).

| Streams | Median total tok/s | Best total tok/s | Median share per stream | Rounds | Context / configuration |
|---:|---:|---:|---:|---:|---|
| 1 | 220.8 | 221.1 | 220.8 | 3 | 8K, patches 0001–0028, DFlash2, memory-saving, shared costs off |
| 4 | 446.4 | 516.9 | 111.6 | 3 | 8K, v3.5, DFlash2, memory-saving, default shared costs |
| 8 | 622.2 | 681.1 repeated arm; 684.6 separate single burst | 77.8 | 3 +1 separate | 8K, v3.5, DFlash2, memory-saving, default shared costs |
| 13 | 881.0 | 886.0 | 67.8 | 3 | 8K, patches 0001–0028, DFlash2, memory-saving, shared costs off |
| **16** | **1,020.2** | **1,024.9** | **63.8** | 178 steady +2 recording | 2K, v3.5, DFlash2, memory-saving, experimental resident replay, shared costs off |
| 17 | 996.3 | 1,009.3 | 58.6 | 3 | 2K, v3.5, DFlash2, memory-saving, 2.4GiB reserve, no resident replay, shared costs off |
| 17 | 862.8 | 864.1 | 50.8 | 3 | 2K, v3.5, no drafter, memory-saving, no draft reserve, no resident replay |
| **20** | **936.0** | **937.1** | **46.8** | 3 | 2K, v3.5, no drafter, memory-saving, no draft reserve, no resident replay |

Default shared costs can cause drafting to turn itself off across repeated bursts on this
card; the 4-stream peak is well above its median, and the 8-stream median uses the three-run `v35-fast-burst-g0` arm (best 681.1);
the separate `v35-fast-burst` arm reached 684.6 once. They are observations, not stable-service guarantees.
The 13-stream experimental 5090-specific cost table reached median 884.9 / best 896.1 tok/s,
but **only 62 of 65 replies matched** its undrafted reference; it is excluded from the table's
exact-result choices. It must not be silently substituted for the shared-costs-off row.

Receipt labels, in table order: `base-fast-burst-sc0`(1), `v35-fast-burst-g0`(4),
`v35-fast-burst-g0`(8 median) / `v35-fast-burst`(8 single peak), `base-fast-burst-sc0`(13), `soak-pmres-giveup-16u`(16),
`v35-c2k-17-fp8-dflash2-r24`, `v35-c2k-17-fp8`, `v35-c2k-20-fp8`.
Context/flags are checked against saved launchers; [settings and failure evidence](../benchmarks/rtx5090-2026-12-01/stream-settings.json)
records the source files and observed startup failure. The 16-stream median is 178 steady
rounds; all 180 rounds, including 941.6 and 939.5, remain in the copied receipt.

## Recipe v3.5, NVFP4 weights

Greedy, DFlash2 unless specified, one stream, 8,192 context, 200 output tokens,
one warm-up then three measured requests per prompt. All 200 tokens are reasoning;
the visible answer field is empty. “Exact” means KV/attention settings, not BF16 weights.
The source arms below are in [single.jsonl](../benchmarks/rtx5090-2026-12-01/single.jsonl).

| Workload/settings | Earlier published figure | Verified best recorded range | Receipt arm |
|---|---:|---:|---|
| prose, exact KV/attention, DFlash2 | README 211.7–214.7 (27 Nov) | 228.8–230.4 tok/s | `v35-exact`, prose |
| code, exact KV/attention, DFlash2 | Dec1 page 364.4–370.0 | unchanged | `v35-exact`, code |
| document reproduction, exact KV/attention, DFlash2 | Dec1 page 398.5–399.3 | unchanged | `v35-exact`, copy |
| code, experimental resident replay, DFlash2 | Dec1 page pooled 367.7–375.9 | this three-run arm 367.9–375.9 | `pmres-v35-exact-code` |
| code, experimental resident replay, no drafter | Dec1 page pooled 126.3–126.7 | this three-run arm 126.3–126.7 | `pmres-v35-exact-code-nodraft` |

Resident replay changes the execution path; its code figure does not replace the default
370.0 upper endpoint. See the [Dec1 account](measurements-2026-12-01-rtx5090-v35.md#tokens-recorded-on-the-card-experimental)
for recording failures, the give-up workaround, and the limits of the exactness checks.

At 16 streams, 2,048 context each, memory-saving attention/KV, DFlash2, shared costs off,
and resident replay: [burst.jsonl](../benchmarks/rtx5090-2026-12-01/burst.jsonl),
`soak-pmres-giveup-16u`, contains 180 rounds. The first two are 941.6 and 939.5 tok/s;
rounds 3–180 have median **1,020.2**, range **1,009.1–1,024.9 tok/s total**, zero errors.
This supports the existing steady-state figure; 1,024.9 is a peak, not the median.
The dated page reports all 2,880 replies matching its undrafted reference; throughput
JSON alone is not an independent proof of those reply comparisons.

Prompt reading, separate memory-saving run with DFlash2 and nonce-prefixed prompts:
[prefill.jsonl](../benchmarks/rtx5090-2026-12-01/prefill.jsonl), `v35-fast-prefill`,
three samples at 19,325–19,326 prompt tokens, 14 cached template tokens:
**18,941.3–19,231.1 tok/s**. This retains the Dec1 result, with its receipt now copied.
It is not the 64K Moby-Dick workload below.

## Rebased build and TFQ-Pro: different conditions

This is the rebased PR build `20d30e54f`, context 8,192, greedy, three samples per prompt,
200 reasoning tokens. It is not the recipe v3.5 build above, so its slower figures do not
replace those headlines. TFQ-Pro is a different quantization/checkpoint
(`TensorFold/Inkling-2-Mini-TFQ-Pro`, revision `74918dc8`, TFQ3), compared with the
original ModelOpt NVFP4. Ranges, rather than a single selected run, are shown.

| Checkpoint / drafting | Prose tok/s | Code tok/s | Copy tok/s | `single.jsonl` arm |
|---|---:|---:|---:|---|
| Original NVFP4, no drafter | 82.2–82.3 | 76.2 | 117.3 | `main-rebased-bf16-nodraft` |
| Original NVFP4, DFlash2 | 101.1 | 119.1–119.2 | 145.0–145.3 | `main-rebased-nvfp4-dflash2` |
| TFQ-Pro, no drafter | 73.7 | 75.6 | 142.5–142.6 | `tfqb-tfqpro-nodraft` |
| TFQ-Pro, DFlash2 | 98.6 | 138.9–139.1 | 190.5–190.7 | `tfqb-tfqpro-dflash2` |

The original and TFQ-Pro texts differ on all three captured prompts;
[text-checks.json](../benchmarks/rtx5090-2026-12-01/text-checks.json) records comparisons
and full hashes. Faster copy output is therefore not a like-for-like output speedup.
The TFQ-Pro drafter comparison was reported exact in the run notes; copied timing
receipts do not independently establish full token agreement. No equivalence to the
original NVFP4 checkpoint is claimed, and no global agreement percentage is inferred
from these three prompts.

## Moby-Dick, 64K and 128K workloads

Different long-prompt workload, same recipe v3.5 build, one stream, greedy, thinking
requested off, fresh server per request. At 64K context, the request has 64,122 tokens.
The first 256 generated tokens are deliberation before copying; **their complete decode
interval is the primary metric**, not a faster selected copying segment.
All rows are in [moby.jsonl](../benchmarks/rtx5090-2026-12-01/moby.jsonl).

| Workload / cache-attention mode | Prompt-reading tok/s | Decode tok/s | Receipt arms |
|---|---:|---:|---|
| 64K, exact, first256, no drafter | 11,271.1 | 97.9 | `moby-exact-nodraft-1` |
| 64K, exact, first256, DFlash2 (2 requests) | 11,333.3–11,341.1 | 230.2–230.3 | `moby-exact-dflash2-1`, `-2` |
| 64K, memory-saving, first256, no drafter | 16,712.5 | 86.6 | `moby-fast-nodraft-1` |
| 64K, memory-saving, first256, DFlash2 (2 requests) | 16,679.0–16,692.3 | 200.4–200.5 | `moby-fast-dflash2-1`, `-2` |
| 128K, memory-saving, first256, DFlash2 (1 request) | 13,514.4 | 139.9 | `moby128k-fast-dflash2` |
| 128K, memory-saving, full1,724-token reply, DFlash2 (1 request) | 13,509.5 | 249.3 | `moby129k2k-fast-dflash2` |

The last row has a different 128,125-token prompt and output length; it is not an
improvement on the first256 row, whose prompt has 129,840 tokens. Stored text for the
64K exact and memory-saving first256 replies matches the respective no-drafter reply
byte for byte; hashes are copied. The 1,724-token pair also has equal stored text.
The 1,024-token diagnostic rows remain in the receipt. Their whole-reply exact rate
reaches 334.4 tok/s; the faster copy-only segment is not promoted as a decode headline.
No claim is made that this reproduces another publisher's unspecified prompt/stream mix.

## Exclusions and exactness limits

- The experimental 5090-specific shared cost table remains excluded: 62 of 65 replies
  matched at 13 users / 8K; three differed. Its higher throughput is not an exact result.
- Kernel contract status and same-card Linux validation remain separate from served-text
  checks. The contract is not a clean pass; the [Dec1 limitations](measurements-2026-12-01-rtx5090-v35.md#kernel-contract)
  remain in force.
- No FITQ result on the Mac 5090 exists. No new Spark FITQ row or Inkling 2 Small result
  is included in this Mac/5090 update. Historical GB10 pages remain unchanged.
- Historical September models, layer splits and network figures remain dated results;
  the newer Mac/5090 workload is not a replacement measurement for them.
