# Inkling 2 Mini on the RTX 5090 dock with Mia's v3.5: 1 December 2026

Follows [measurements-2026-11-27-rtx5090-egpu-tensorfold.md](measurements-2026-11-27-rtx5090-egpu-tensorfold.md).
Same MacBook (Apple M5 Max), same RTX 5090, same Thunderbolt 5 dock. This page compares two builds made by the
[recipe](../recipes/inkling-2-mini-rtx5090-mac/): Mia's patches 0001 to 0028 (the 27 November build) and Mia's v3.5,
which adds her patches 0030 to 0050. Both were measured back to back in one session on the same tfcuda.

Reviewed receipts and additional, separately labelled TFQ/Moby-Dick workloads are in
[the 3 December audit](measurements-2026-12-03-best-recorded.md). Historical ranges below are retained.

## Setup

- TensorFold: 0001-0028 build at the recipe's clean-room tree (patches applied to `dc2ca8a1`, then `macos.patch`);
  v3.5 = the same plus Mia's 0030 to 0050 from her repository at `0a0bdcf3` (0050 applied with `git apply`).
- Kernel images: nvcc 13.3.73 in `nvidia/cuda:13.3.1-devel-ubuntu24.04`, `-Dsm=120 -Dnative-fp-decode=true`.
  v3.5 builds 141 images (one new, `qmmf_nat8`).
- tfcuda: this repository's tfcuda with the zstd fix (v3.5's `nvfp4_experts` image is zstd-compressed with a flag the
  earlier tfcuda did not read, so the v3.5 server did not start). The 0001-0028 build gives byte-identical text on the
  earlier and the fixed tfcuda.
- macuda: commit `e797e31`. Zig 0.17.0.
- `TENSORFOLD_MEMORY_PRESSURE=0` for every several-users run (TensorFold otherwise follows macOS memory pressure and
  may run one stream at a time on a busy Mac). The one-stream and prompt-reading rows were run without it; it only
  limits how many streams run at once.
- DFlash2 drafter, greedy (`temperature 0`), 200 tokens, prompts from the recipe's `ask.py` and `ask_many.py`.
  One stream: three timed runs after one warm-up. Several users: all requests sent at once, three rounds.
- Every server was stopped while idle and the card checked (macuda's preflight) between runs.

## One stream

Decode tok/s (all 200 tokens are the model's thinking; the answer field is still empty at 200):

| Prompt | Exact, 0001-0028 | Exact, v3.5 | Memory-saving, 0001-0028 | Memory-saving, v3.5 |
|---|---|---|---|---|
| prose | 213.0 to 214.7 | 228.8 to 230.4 | 200.6 to 207.8 | 200.2 to 200.5 |
| code | 357.6 to 361.8 | 364.4 to 370.0 | 296.6 to 298.4 | 273.6 to 274.4 |
| document reproduction | 289.2 to 289.9 | 398.5 to 399.3 | 149.3 to 161.1 | 197.8 to 198.4 |

Drafted tokens accepted / drafted, and verify rounds for the 200 tokens (from the server's log):

| Prompt | Exact, 0001-0028 | Exact, v3.5 | Memory-saving, 0001-0028 | Memory-saving, v3.5 |
|---|---|---|---|---|
| prose | 115/217, 84 | 127/248, 72 | 117/265, 82 | 108/214, 92 |
| code | 157/218, 42 | 158/219, 41 | 147/262, 52 | 139/234, 60 |
| document reproduction | 146/223, 54 | 162/189, 37 | 87/294, 112 | 119/240, 81 |

Speed follows the number of verify rounds. Without a drafter both builds decode at the same speed (exact mode: prose
122.7 and 122.6, code 121.2 and 121.2, document 114.4 and 114.4 tok/s), while v3.5 needs fewer verify rounds on prose
and document reproduction; this test alone does not show where the gain comes from.

Exactness: with DFlash2 the text is byte-identical to the same build without a drafter on every prompt (v3.5 in both
modes, 0001-0028 in exact mode). v3.5's text is not identical to 0001-0028's: in exact mode the code prompt's text is
the same and prose and document reproduction differ; in memory-saving mode all three differ. v3.5's new prompt
kernels add in a different order.

## Prompt reading

Tok/s = prompt tokens / time to first token, one request at a time, each prompt starting with its own nonce line so
only the 14-token chat-template prefix is served from the prompt cache:

| Prompt tokens | 0001-0028 | v3.5 |
|---|---|---|
| 5,045 to 5,049, exact | 10,452 to 10,476 | 11,613 to 11,625 |
| 5,044 to 5,053, memory-saving | 14,003 to 14,065 | 17,543 to 17,550 |
| 19,325 to 19,326, memory-saving | 14,216 to 14,432 | 18,941 to 19,231 |
| 96,911 to 96,917, memory-saving | 11,436 to 11,522 | 14,794 to 14,976 |

## Several users

### Drafting switched itself off under load

With the drafter and several users, repeating the same burst made each round slower, on both builds: by the third
round of the same burst size almost nothing was drafted any more (0001-0028 at 13 users: 1,296, then 606, then 1
drafted tokens; v3.5: 871, 787, 661, 686, 662 tok/s over five rounds). No prompt was served from the prompt cache.

Cause: for rounds shared by several users TensorFold compares "draft" against "do not draft" using measured round
times minus a forward cost predicted from a cost table (`TF_INKLING2_SHARED_COSTS`, on by default, timed on a DGX
Spark). On the 5090 the table predicts 62.3 ms for a 13-row forward that takes about 18 ms in total, so the measured
"do not draft" price comes out negative (`TF_SHARED_PRICE_LOG=1`: `plain=-45.112`). Not drafting then always looks
cheaper; drafting is re-tried only once every 256 rounds of that user count, and loses again.

With `TF_INKLING2_SHARED_COSTS=0`, 13 users, five rounds: 0001-0028 876.6 / 884.8 / 885.8 / 886.2 / 885.9 tok/s and
v3.5 860.0 / 864.2 / 863.8 / 863.4 / 862.7, with the same amount drafted every round. All 39 replies of three rounds
were byte-identical to a server without a drafter.

### With `TF_INKLING2_SHARED_COSTS=0`

Memory-saving mode, 8,192 context each, DFlash2, three rounds:

| Users | 0001-0028 tok/s | v3.5 tok/s | last user's first token |
|---|---|---|---|
| 1 | 215.4 to 221.1 | 201.2 to 201.7 | 0.05 s |
| 4 | 433.0 to 435.8 | 420.4 to 422.5 | 0.15 to 0.17 s |
| 8 | 615.7 to 618.8 | 589.6 to 594.3 | 0.28 to 0.32 s |
| 13 | 879.4 to 886.0 | 861.8 to 864.3 | 0.44 to 0.51 s |

13 is the most that fit at this context with the drafter: 20 users need 14.10 GiB and about 10.6 GiB is free after
the weights.

### The 27 November "Several streams" table, again

Its own flags (`--context 2048`, exact-mode settings, no drafter unless stated, 20 streams with `--kv-cache fp8` and
`TF_INKLING2_ATTN_FP8=1`), plus `TF_INKLING2_SHARED_COSTS=0`; rows without a drafter without
`TENSORFOLD_MEMORY_RESERVE_GIB=3` (only the drafter needs it); three rounds, total tok/s:

| Streams | 27 Nov | 0001-0028 | v3.5 |
|---|---|---|---|
| 1 | 115 to 122 | 121 | 120 |
| 8 | 516 to 565 | 548 to 578 | 524 to 560 |
| 8, with DFlash2 | 523 to 619 | 629 to 634 | 620 to 624 |
| 11 | 667 to 692 | 686 to 690 | 635 to 693 |
| 20, 8-bit cache and attention | 891 to 909 | 896 | 848 to 937 |

With the drafter, 20 streams do not fit at this context (12.16 GiB needed, 10.5 to 10.7 GiB free with the drafter's
reserve; 16 fit). 16 streams, same flags plus DFlash2 (memory-saving cache and attention, `TF_INKLING2_SHARED_COSTS=0`):

| 16 streams | 0001-0028 | v3.5 |
|---|---|---|
| without a drafter | 793.0 / 862.7 / 862.4 | 750.4 / 836.2 / 836.3 |
| with DFlash2 | 961.6 / 962.5 / 955.9 | 997.5 / 995.1 / 999.4 |

The drafted replies (16 per round, three rounds, both builds: 48 each) were byte-identical to the no-drafter server's.

## Tried and left out

- Mia's 0029 (8,192-row prompt chunks, from her RTX PRO 6000 recipe; her 5090 recipe leaves it out). In memory-saving
  mode it looked much faster (code 274 to 385 tok/s, prompt reading +6 to 14%), but with the drafter it changes the
  code and document-reproduction text against the same build without a drafter. In exact mode it is exact and changes
  nothing. Left out.
- v3.5's switches off one at a time (`TF_INKLING2_DFLASH2_VCAP=0`, `..._DFLASH2_PRICING_V2=0`, `TF_INKLING2_REPRICE=0`):
  the first makes everything slower; the other two move one-stream speed by 1 to 3% either way.
- Five more TensorFold switches, all compiled into this build and read on this path, against a baseline of 362.6 to
  364.2 tok/s (exact, code prompt, DFlash2): `TF_INKLING2_HEAD_BF16X_SHAPE=1` to `4` 361.9 to 364.0,
  `TF_NVFP4_SPLIT_DOWN=1` 362.1 to 363.4, `TF_NVFP4_DECODE_WARPS=1` 358.2 to 359.7; memory-saving mode
  `TF_INKLING2_DFLASH2_HOTVOCAB=0` 270.8 to 276.3 against 273.7 to 279.5; 16 streams `TF_INKLING2_DFLASH2_CHANCES_SHARED=1`
  990.9 to 995.6 against 991.1 to 995.5. Text unchanged in every run. No gain.
- More streams with the drafter at `--context 2048`: 18 do not fit with a 1.8 GiB reserve (an 880 MiB allocation at
  start-up was 250 MiB short); 17 fit with a 2.4 GiB reserve and ran 887 to 1,009 tok/s, no faster than 16.
- Longer launch chains (`TINYNV_CHAIN_DEPTH`): not run; macuda's own sweep found its default of 128 the fastest and
  1,024 14 to 17% slower.
- A cost table timed on this card instead of `TF_INKLING2_SHARED_COSTS=0` (a TensorFold change, not in Mia's patches):
  13 streams at 8K 878.2 to 896.1 tok/s against 860.0 to 864.2 with the setting; 16 streams at 2K 1,001.9 to 1,018.1 against
  995.1 to 999.4; drafting stays on. Text: at 16 streams all 48 replies matched the server without a drafter, but at 13
  streams 3 of 65 did not (all three in the same round), so as tried it is not exact. Left out of the recipe.

## Where one stream's time goes

macuda's card-clock profile (`TINYNV_KERNEL_PROFILE=1`, about 1% slower, text unchanged), v3.5 exact, code prompt:
without the drafter 8.3 ms a token, of which 96.6% is kernels and the gaps between kernels inside a launch chain, and
3.4% (0.29 ms) the card waiting for the Mac between tokens; with DFlash2 2.8 ms a token, 95% and 5%. The profile
cannot separate a kernel's own time from the gap before it, so the in-chain gaps are not known. A rough estimate, not a
bound: the shortest kernels take 1.2 µs an interval, gap included, and if every launch's gap were about that size the
gaps would be up to about 11% (DFlash2) or 16% (no drafter). About 1,160 kernel
launches a token without the drafter.

## Tokens recorded on the card (experimental)

`TFCUDA_GRAPH_RESIDENT=1 TINYNV_GRAPH_RESIDENT=1`: macuda records a CUDA graph's launches once, keeps the recording on
the card and runs it as one batch on every later launch of that graph. With the earlier tfcuda it recorded only one
small drafter graph: TensorFold's main per-token graph (about 1,150 launches) also holds six device-to-device
copies, and tfcuda recorded only graphs made of kernel launches. This repository's tfcuda now records those copies
too, since macuda already runs them as kernels on the same queue, and prepares each graph node's arguments once
instead of on every launch. With one stream, every graph launch was then recorded or replayed from the card (328 of
328 with DFlash2, 796 of 796 without).

With 16 streams the first version stalled on some rounds: the card runs out of memory for recordings, and each new
graph TensorFold made then tried to record, failed, and macuda's clean-up of the failed allocation walked a linked
list while holding the card's lock, about 0.4 s each time (found with macOS `sample` on the server). tfcuda now stops
recording after the first refusal and prints why once; graphs already recorded keep running from the card.

| v3.5 | Without | With |
|---|---|---|
| one stream, exact, code prompt, DFlash2 | 362.6 to 364.3 | 367.7 to 375.9 |
| one stream, exact, code prompt, no drafter | 121.2 to 121.5 | 126.3 to 126.7 |
| one stream, memory-saving, code prompt, DFlash2 | 273.7 to 279.5 | 279.6 to 290.3 |
| 16 streams, `--context 2048`, memory-saving, DFlash2 | 991.1 to 995.5 | 1,009.1 to 1,024.9 |

All rows were measured within 90 minutes on the same card, not unplugged in between; the one-stream ranges pool the runs of that morning. All texts were byte-identical with and without it. 16 streams: the first two
rounds run at about 940 tok/s while recordings are made; the "With" range is rounds 3 to 180 of a ten-minute run (median
1,020.2), which had no errors and all 2,880 replies byte-identical to a server without a drafter, at up to 64.5 °C and
394 W, no throttling. The same results came from the tfcuda exactly as published here (one stream 367.7 to 375.3, no
drafter 126.3 to 126.4, 16 streams 1,010.5 to 1,013.1 after the first two rounds). Not tried: other models, other
context sizes, more than ten minutes.

## Power

As the card's own firmware reports it (macuda publishes the reading while a process holds the card; not checked
against a meter), averaged over each measured request: about 270 to 310 W for one stream, 334 to 336 W (v3.5) and
346 to 357 W (0001-0028) with 13 users. The card's cap is its own 575 W, which this route cannot change; clocks were at
full boost with no throttling.

## Kernel contract

TensorFold's kernel contract on this route, 1 December: every check it could run passed (3,857, none wrong). Its overall
result is a FAIL with no summary: 38 checks of kernels that need thread-block clusters or cooperative launch are
refused by name, 12 are findings the contract itself marks as known, 2 are notes on how two tests are declared, 8
planted controls could not run, and it stops at a timing step macuda's driver does not support yet. It does not cover
Mia's patches.

## Not done

- One card, one Mac, one day. No meter on the power.
- Several-users runs use 13 fixed prompts; exactness under `TF_INKLING2_SHARED_COSTS=0` was checked on those.
- The cost-table issue is handled here by a setting, not fixed in TensorFold itself.
- The recorded tokens are an experimental macuda mode; its slow clean-up after a failed recording is avoided in tfcuda,
  not fixed in macuda.
