# Recipe: Inkling 2 Mini on an RTX 5090 driven from a Mac

Run Thinking Machines' Inkling 2 Mini on an NVIDIA RTX 5090 in a Thunderbolt 5 dock, served by TensorFold from
macOS, with Mia's speed patches and incoai's DFlash2 draft model. First measured on 27 November 2026; updated on
1 December 2026 to Mia's v3.5 patches (see [v3.5 on this route](#v35-on-this-route-1-december-2026)).

![Inkling 2 Mini on an RTX 5090 driven from a MacBook: 370 tok/s one stream on a coding prompt, 1,020 tok/s with 16 users at once, 19.2k tok/s prompt reading](images/inkling-5090-mac.jpg)

## What runs where

| On the Mac | On the RTX 5090 |
|---|---|
| TensorFold's server process: HTTP, tokenizer, scheduling, sampling, the drafter's control logic | Every model kernel: all layers of Inkling 2 Mini, the DFlash2 draft model, attention, experts, logits |
| [tfcuda](../../tfcuda/), our translation library, turning TensorFold's CUDA driver calls into macuda calls | The model weights and the KV cache, in the card's 32 GB |
| [macuda](https://github.com/Davinchy/macuda)'s user-space driver, which builds command buffers and submits them over Thunderbolt | |

Nothing of the model runs on the Mac's own GPU or CPU. The Mac drives the card; every token is computed on the 5090.

## v3.5 on this route (1 December 2026)

Mia's v3.5 adds her patches 0030 to 0050 on top of 0001 to 0028. Measured on 1 December 2026 on the same Mac, card and
dock, both builds back to back in one session on the same tfcuda, DFlash2 drafter, greedy, 200 tokens, three timed runs
after one warm-up. The steps below build v3.5.

One stream, tok/s (all 200 tokens are the model's thinking text):

| Prompt | Exact, 0001-0028 | Exact, v3.5 | Memory-saving, 0001-0028 | Memory-saving, v3.5 |
|---|---|---|---|---|
| prose | 213 to 215 | 229 to 230 | 201 to 208 | 200 |
| code | 358 to 362 | 364 to 370 | 297 to 298 | 274 |
| document reproduction | 289 to 290 | 398 to 399 | 149 to 161 | 198 |

Prompt reading (prefill), tok/s, prompt cache defeated:

| Prompt length | 0001-0028 | v3.5 |
|---|---|---|
| about 5,000 tokens, exact | 10,450 to 10,480 | 11,610 to 11,630 |
| about 5,000 tokens, memory-saving | 14,000 to 14,070 | 17,540 to 17,550 |
| about 19,300 tokens, memory-saving | 14,220 to 14,430 | 18,940 to 19,230 |
| about 96,900 tokens, memory-saving | 11,440 to 11,520 | 14,790 to 14,980 |

Many users at once, memory-saving mode, 8,192 context each, DFlash2, all requests sent together, three rounds, with
`TF_INKLING2_SHARED_COSTS=0` (see [Run](#run)):

| Users | 0001-0028 tok/s | v3.5 tok/s | last user's first token |
|---|---|---|---|
| 1 | 215 to 221 | 201 to 202 | 0.05 s |
| 4 | 433 to 436 | 420 to 422 | 0.15 to 0.17 s |
| 8 | 616 to 619 | 590 to 594 | 0.28 to 0.32 s |
| 13 (most that fit at this context with the drafter) | 879 to 886 | 862 to 864 | 0.44 to 0.51 s |

What that shows:
- v3.5 is faster in exact mode on every prompt (+2% to +38%) and reads prompts faster (+11% to +33%).
- In memory-saving mode v3.5 is slower on the code prompt (274 against 297) and slightly slower with many users.
- Drafting stays exact: with DFlash2 the text is byte-identical to the same build without a drafter (one stream: v3.5
  in both modes and 0001-0028 in exact mode, every prompt; 13 users: all 39 replies over three rounds). v3.5's text is
  not identical to 0001-0028's, because its new prompt kernels add in a different order.
- Mia's 0029 (wider prompt chunks, from her RTX PRO 6000 recipe) stays out, as in her 5090 recipe: here it changes the
  text in memory-saving mode when the drafter is on.
- Power, as the card's own firmware reports it (not checked against a meter): about 270 to 310 W for one stream,
  334 to 357 W with 13 users. The card's cap is its own 575 W, which this route cannot change.

All numbers and the method: [docs/measurements-2026-12-01-rtx5090-v35.md](../../docs/measurements-2026-12-01-rtx5090-v35.md).

## One stream: exact and memory-saving modes on three prompts (0001-0028, 27 November)

All with the DFlash2 drafter, one stream, greedy, 200 tokens, three timed runs after one warm-up. Kernels rebuilt
with nvcc 13.3.73 and `-Dnative-fp-decode=true`. The prompts are in [`ask.py`](ask.py). Prose and code
rows include a second, clean-room build made from a fresh clone by following the steps below (27 Nov 2026).

| Prompt | Exact (16-bit) tok/s | Memory-saving (8-bit) tok/s |
|---|---|---|
| prose (the eGPU question) | 211.7 to 214.7 | 199.3 to 207.4 |
| code (parse_csv with tests) | 352.3 to 361.6 | 293.5 to 297.5 |
| document reproduction (repeat a given text) | 289.2 to 289.9 (see note) | 164.3 to 169.5 |

- Document reproduction, exact mode: an earlier version of this page said 386.6 to 387.7. That came from our first
  build, not the clean-room build the steps give; the clean-room build does 289 to 290 (its drafter accepts 65% of
  the drafts on this prompt, not 81%). Re-measured 1 December 2026.
- Exact: Mia's 16-bit settings: bf16 KV cache, the three `TF_INKLING2_*` switches below unset.
- Memory-saving: Mia's 8-bit defaults: `--kv-cache fp8`, `TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 TF_INKLING2_ATTN_FP8_TC=1`.
- Naming: Mia calls these defaults "fast"; this recipe uses "memory-saving" because the smaller cache fits more streams, while single-stream generation with the drafter can be slower.
- What is counted: Inkling 2 Mini thinks before it answers, and in these 200-token runs all 200 tokens are still
  thinking (the final answer field is empty). So tok/s here is the speed of the model's reasoning text on each prompt.
  "Code" means a coding prompt, not a finished code answer; the reasoning on it is more predictable, which is why the
  drafter helps more there.

Speed with a drafter depends strongly on how predictable the text is: code and copying go fastest. Without a drafter
the exact mode does 122 tok/s on the prose prompt.

Why the memory-saving mode generates slower with the drafter: the 8-bit settings shift the big model's numbers slightly, so it
rejects more of the draft model's guesses. Drafted tokens accepted, one request each, same prompts, DFlash2:

| Prompt | 16-bit | 8-bit |
|---|---|---|
| prose | 115/217 (53%) | 117/265 (44%) |
| code | 157/241 (65%) | 147/280 (52%) |
| document reproduction | 160/197 (81%), first build; the clean-room build: 146/223 (65%) | 102/282 (36%) |

Without a drafter on the prose prompt: 16-bit 121 tok/s, 8-bit attention alone 132, 8-bit cache alone 116. Mia's
own notes state about +22% for 8-bit attention at one stream on her card; we measured about +9% here.

So the memory-saving (8-bit) settings save memory (20 streams fit instead of 11) and read long prompts faster; for one stream
with the drafter, the 16-bit settings generate faster on this setup.

Prompt reading (prefill), tok/s:

| Prompt length | Exact (16-bit) | Memory-saving (8-bit) |
|---|---|---|
| 5,246 tokens | 10,660 to 10,687 | 13,673 to 13,734 |
| 20,046 tokens | | 14,205 to 14,237 |
| 100,046 tokens | | 11,602 to 11,617 |

"Exact" here means Mia's bf16 settings. On the 5090, drafted text was byte-identical to undrafted text. Separately,
on a Linux GB10 box (not the 5090), her 28 patches gave the same tokens as the branch they are built on, on three
tested prompts. That branch itself differs from upstream TensorFold main on long prompts, so this is not a claim of
identity with upstream.

About the 227 tok/s figure that was quoted elsewhere: that was the exact mode on a different, conversational prompt
typed into a chat page. Speed with a drafter depends on the text; use the fixed prompts above to compare.

## Several streams

Exact mode settings, no drafter unless stated, 200 tokens per stream, three rounds, all streams running together,
`TENSORFOLD_MEMORY_PRESSURE=0`. Server flags `--context 2048 --parallel N`; for 20 streams also `--kv-cache fp8` and
`TF_INKLING2_ATTN_FP8=1`.

| Streams | Total tok/s, 27 Nov | 1 Dec, 0001-0028 | 1 Dec, v3.5 |
|---|---|---|---|
| 1 | 115 to 122 | 121 | 120 |
| 8 | 516 to 565 | 548 to 578 | 524 to 560 |
| 8, with DFlash2 | 523 to 619 | 629 to 634 | 620 to 624 |
| 11 (most that fit at 16-bit) | 667 to 692 | 686 to 690 | 635 to 693 |
| 20, 8-bit cache and attention (most that fit) | 891 to 909 | 896 | 848 to 937 |

The 1 December columns also have `TF_INKLING2_SHARED_COSTS=0` (see [Run](#run)). The rows without a drafter run
without `TENSORFOLD_MEMORY_RESERVE_GIB=3`, which only the drafter needs; with it, 11 streams do not fit.

With the drafter, the most streams at this context is 16 (the drafter's 3 GiB reserve leaves room for 16, not 20), and
16 streams with DFlash2 are faster than 20 without it: 16 streams, `--context 2048`, memory-saving cache and attention
(`--kv-cache fp8`, `TF_INKLING2_ATTN_FP8=1`), `TF_INKLING2_SHARED_COSTS=0`, three rounds, total tok/s:

| 16 streams | 0001-0028 | v3.5 |
|---|---|---|
| without a drafter | 793 to 863 | 750 to 836 |
| with DFlash2 | 956 to 963 | 995 to 999 |

All 48 drafted replies were byte-identical to the same server without a drafter, on both builds.

TensorFold watches macOS memory pressure and, when macOS reports pressure, runs one stream at a time; for a
throughput test we set `TENSORFOLD_MEMORY_PRESSURE=0`.

## You need

- A Mac with Apple silicon and a Thunderbolt 5 or 4 port, an RTX 5090 in an eGPU dock (we used a Minisforum DEG2).
- macuda installed and working, including its TinyGPU system extension: follow macuda's README until its own checks
  pass, and build its driver (`sh setup.sh shim` in the macuda checkout), which tfcuda links against. This is the
  only part that touches the system.
- Zig 0.17.0 for macOS (TensorFold's build refuses any other version; check with `zig version`), Homebrew `zstd`,
  Xcode or the Command Line Tools.
- Once, a Linux machine (x86-64 or ARM64) with Docker and Zig 0.17.0 for Linux on that machine's architecture, to
  compile the CUDA kernels. The Mac cannot run nvcc. No GPU is needed on that machine.
- About 20 GB for the model, 1 GB for the draft model.

## Steps

1. **Driver library.** In this repository's [tfcuda](../../tfcuda/) folder:
   ```
   MACUDA=<macuda checkout> sh build.sh
   ```
   The last line printed is `exported cu* symbols: 78`. You get `out/libcuda.so.1`.

2. **TensorFold with Mia's patches.** Commit `dc2ca8a1` is the head of a TensorFold pull request, not on any branch of
   the fork, so a plain clone does not contain it: fetch it by hash. Mia's patches are plain diffs (`git am` refuses
   them), so apply each with `git apply` and commit it:
   ```
   git clone https://github.com/jschmied/TensorFold.git
   git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-5090-TensorFold mia-recipe
   cd TensorFold
   git fetch origin dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568
   git switch -c inkling-mac dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568
   for p in ../mia-recipe/patches/00*.patch; do
     git apply "$p" && git add -A && git commit -q -m "$(basename "$p")" || { echo "failed: $p"; break; }
   done
   ```
   That applies all of Mia's patches in order: `0001` to `0028` and v3.5's `0030` to `0050` (her 5090 recipe has no
   `0029`). Tested with Mia's repository at commit `0a0bdcf3`; for the 27 November numbers it was `86f1d69`, which
   stops at `0028`. Patch 0016 prints a harmless warning about a blank line at the end of a file. `git commit` needs
   a git name and email set.

3. **Three small changes for macOS**, in the patched tree:
   ```
   git apply <this recipe folder>/macos.patch
   ```
   [`macos.patch`](macos.patch) changes three lines:
   - `zig/build/product.zig`, the CUDA OS gate: allow `.macos` next to `.linux` and `.windows`.
   - `zig/build/product.zig`, the prebuilt-image profile check: check against the native-fp-decode profile,
     i.e. `catalog.profile(catalog.nativeFp(b.allocator, k, true), target_sm)` instead of
     `catalog.profile(k, target_sm)`, because the kernels in step 4 are built with `-Dnative-fp-decode=true`.
   - `zig/src/cuda/qmmf.zig`: `.clusters = capability_major >= 1000` instead of `>= 9`. macuda has no
     thread-block cluster launch, so this selects the path TensorFold uses before sm_90.

4. **CUDA kernels, on the Linux machine.** Copy the patched tree there (for example with `rsync -a`), then, in it:
   ```
   mkdir -p out-fatbins
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e ZIG_GLOBAL_CACHE_DIR=/src/.zig-global \
     -v "$PWD":/src -v <zig-0.17.0-for-linux>:/opt/zig:ro -v "$PWD/out-fatbins":/out -w /src \
     nvidia/cuda:13.3.1-devel-ubuntu24.04 \
     /opt/zig/zig build fatbins -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Dnative-fp-decode=true --prefix /out
   ```
   `<zig-0.17.0-for-linux>` is the unpacked Zig folder, the one that holds the `zig` binary. Create `out-fatbins`
   first: otherwise Docker creates it owned by root and the build, running as you, cannot write into it.
   The images land in `out-fatbins/fatbin/`: 141 `.fatbin` files with v3.5, about 50 MB (140 and 47 MB with 0001 to
   0028). Copy that folder's `.fatbin` files
   to the Mac. nvcc 13.2 or later is required: with an older nvcc or without
   `-Dnative-fp-decode=true`, the 8-bit prefill switch stops the card.

5. **Build the server on the Mac**, in the patched tree:
   ```
   zig build -Dgpu=sm_120 -Dfatbins=<folder with the .fatbin files>
   ```
   `zig` must be 0.17.0 (Homebrew's `zig` may be older; put the 0.17.0 folder first on `PATH` or call its `zig` by
   path). `-Dfatbins` names the folder that directly holds the `.fatbin` files, the copy of `out-fatbins/fatbin/`.
   You get `zig-out/native/bin/tensorfold-native`. Building does not touch the GPU.

6. **Model and draft model.** `thinkingmachines/Inkling-2-Mini` (Mia's recipe pins revision
   `7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6`; the weight files' SHA-256 are what matter:
   `model-00001-of-00001.safetensors` `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`,
   `mtp.safetensors` `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`), in the Hugging Face cache,
   where the server looks it up by name. `incoai/Inkling-2-Mini-DFlash2` at revision
   `4f9088ea66c21f2b99ed657d1941c306b03e84d2`, into a folder `DFlash2` (any path; `--drafter` takes it).

## Run

Exact mode:
```
DYLD_LIBRARY_PATH=<tfcuda>/out TENSORFOLD_DEVICE_CHECK=0 TENSORFOLD_MEMORY_RESERVE_GIB=3 \
  zig-out/native/bin/tensorfold-native serve thinkingmachines/Inkling-2-Mini \
  --host 127.0.0.1 --port 8766 --name inkling-2-mini --context 8192 --drafter DFlash2
```
Memory-saving mode: the same command with `--kv-cache fp8` added, and `TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1
TF_INKLING2_ATTN_FP8_TC=1` in front of it.

With more than one user, also put `TF_INKLING2_SHARED_COSTS=0` in front. TensorFold otherwise decides how much to draft
for several users from a cost table timed on a DGX Spark; on the 5090 that table makes not drafting look free, and after
a burst or two the server stops drafting (it tries again only about once every 256 rounds). With 13 users this costs
15 to 25% (0001-0028: 713 to 753 tok/s instead of 879 to 886; v3.5 drops to 661 instead of 862). The setting changes how much is drafted, not the
text: all 39 replies in our 13-user test were byte-identical to a server without a drafter.

- `TENSORFOLD_DEVICE_CHECK=0`: TensorFold's device check looks at the Mac's own GPU, not the card.
- `TENSORFOLD_MEMORY_RESERVE_GIB=3`: without it the first drafted request ran out of card memory.

### Optional and experimental: tokens recorded on the card

macuda can record the kernel launches of a token once, keep the recording on the card, and run it as one batch for
every later token, instead of the Mac sending each launch again. macuda leaves this off by default (its notes say "off
until measured on both decodes and soaked"), and it needs this repository's tfcuda from 1 December 2026 or later. To try
it, put `TFCUDA_GRAPH_RESIDENT=1 TINYNV_GRAPH_RESIDENT=1` in front of either run line.

Measured on 1 December with v3.5, all rows within 90 minutes on the same card; the text was byte-identical with and without it, and with
and without the drafter:

| | Without | With |
|---|---|---|
| one stream, exact, code prompt, DFlash2 | 362.6 to 364.3 | 367.7 to 375.9 |
| one stream, exact, code prompt, no drafter | 121.2 to 121.5 | 126.3 to 126.7 |
| one stream, memory-saving, code prompt, DFlash2 | 273.7 to 279.5 | 279.6 to 290.3 |
| 16 streams, `--context 2048`, memory-saving, DFlash2 | 991.1 to 995.5 | 1,009.1 to 1,024.9 |

The first two rounds of 16 streams are slower (about 940 tok/s) while the recordings are made. Recordings take card
memory; when there is no room for another one, tfcuda prints `resident recording refused (...)` once and runs later
graphs launch by launch, as without the setting. A ten-minute run of 180 rounds of 16 streams had no errors, and all
2,880 replies were byte-identical to a server without a drafter; the card stayed at or below 64.5 °C, with no
throttling.

### Repeating the tables

One stream: start the server in the mode of the column, wait until it answers, then run
`python3 ask.py 8766 inkling-2-mini 200 <prompt>` four times; the first is warm-up. `<prompt>` is the row:

| Row | `ask.py` argument |
|---|---|
| prose | `prose` (the default) |
| code | `code` |
| document reproduction | `copy` |

Without a drafter: leave out `--drafter DFlash2`. For the acceptance figures, use the same prompts and read the
server's log of drafted and accepted tokens.

Several streams: start the server with `TENSORFOLD_MEMORY_PRESSURE=0` in front of the command, `--context 2048
--parallel N` instead of `--context 8192`, and without `--drafter DFlash2` unless the row says DFlash2. Then run
`python3 ask_many.py 8766 inkling-2-mini N` three times; it sends N different prompts at once, 200 tokens each, and
prints the total tok/s.

| Row | Server | `ask_many.py` |
|---|---|---|
| 1 | exact mode, `--parallel 1` | `1` |
| 8 | exact mode, `--parallel 8` | `8` |
| 8, with DFlash2 | exact mode, `--parallel 8 --drafter DFlash2` | `8` |
| 11 | exact mode, `--parallel 11` | `11` |
| 20 | `TF_INKLING2_ATTN_FP8=1` in front, `--parallel 20 --kv-cache fp8` | `20` |

## Known limits

- No thread-block cluster launch on this route (step 3, third change).
- TensorFold's full kernel contract has not completed on this route. On 1 December every check it could run passed
  (3,857, none wrong), but its overall result is a FAIL with no summary: 38 checks of kernels that need thread-block
  clusters or cooperative launch are refused by name, 12 are findings the contract itself marks as known, 2 are notes
  on how two tests are declared, 8 planted controls could not run, and it stops at a timing step the driver does not
  support yet. It does not cover Mia's patches.
- Tested on one MacBook Pro M5 Max (macOS 27), one RTX 5090, one dock, on one day.
- Sleep and unplugging the dock while serving are untested.

## Credits

- Mia, [@MiaAI-Lab](https://github.com/MiaAI-Lab): the TensorFold patches that give the speed (0001 to 0028, and v3.5's
  0030 to 0050).
- professorpalmer: v3.5's patch 0050 (stray tool calls on requests with no tools).
- Inco AI, [@incoai](https://github.com/incoai): the DFlash2 draft model.
- Ash Hart, [@ashhart](https://github.com/ashhart): [TensorFold](https://github.com/ashhart/TensorFold).
- Jürgen Schmied, [@jschmied](https://github.com/jschmied): the TensorFold branch Mia's patches are built on.
- Antonio Torres, [@Davinchy](https://github.com/Davinchy): [macuda](https://github.com/Davinchy/macuda), the
  user-space NVIDIA driver for macOS this route runs on.
- Thinking Machines: Inkling 2 Mini.

All measurements and every table:
[docs/measurements-2026-11-27-rtx5090-egpu-tensorfold.md](../../docs/measurements-2026-11-27-rtx5090-egpu-tensorfold.md).
