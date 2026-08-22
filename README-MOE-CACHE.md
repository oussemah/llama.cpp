# MoE cache & prompt-processing model — server usage notes

Notes on running `llama-server` with the parameters and environment variables
introduced by Oussema's patches on this branch (MoE VRAM expert cache +
prompt-processing expert swapping). Backend-level cache tuning basics are
documented separately in [docs/backend/CUDA-MOE-CACHE.md](docs/backend/CUDA-MOE-CACHE.md).

## Test host ("node1")

| Component | Details |
| --- | --- |
| Motherboard | Gigabyte Z790 AORUS ELITE AX (Intel Z790 PCH) |
| CPU | Intel Core i5-14500 (Raptor Lake): 6 P-cores + 8 E-cores = 14 cores / 20 threads, max turbo 5.0 GHz |
| RAM | 128 GiB DDR5 (~125.5 GiB usable), single NUMA node |
| GPU #1 | NVIDIA RTX 3090 24 GB — CPU-attached PCIe Gen4 x16 (all 16 lanes) |
| GPU #2 | NVIDIA RTX 3090 24 GB — PCH slot, Gen4 x8 |
| GPU #3 | NVIDIA RTX 3060 LHR 12 GB — PCH slot, Gen4 x16 |
| Interconnect | No NVLink / GPU-to-GPU P2P; all inter-GPU traffic goes through the host |
| Storage | Crucial P3 Plus 1 TB NVMe (root/home), Kingston OM8PGP4 512 GB NVMe (projects), 320 GB SATA HDD (cold storage) |
| OS / driver | Ubuntu 24.04 LTS, kernel 6.8, NVIDIA driver 610.43.02 |

PCIe notes relevant for inference:

- Combined VRAM pool is **60 GB** across the three cards.
- GPUs #2 and #3 sit behind the Z790 PCH and share its DMI 3.0 x8 uplink to
  the CPU with the NVMe drives and NIC — avoid saturating disk I/O during
  expert fills.
- All three GPUs idle down at PCIe Gen1 to save power and re-negotiate to
  Gen4 under load; keep workloads resident to avoid repeated link-up latency.
- RTX 3090 #1 has the fastest path to system RAM, making it the best target
  for cache dispatch latency.
- Full details: `/home/ous/hardware-summary.md`.

## New command-line parameters

| Parameter | Meaning |
| --- | --- |
| `--moe-cache MODE` | Cache hottest CPU-resident MoE experts in spare VRAM. `auto` (default), `on`, `off`/`0`, or a fixed per-device budget in MiB. Env alias: `LLAMA_ARG_MOE_CACHE`. |
| `--prompt-processing-model FNAME` | Lower-quant model whose per-expert tensors replace the main model's experts while a long prompt is processed. Requires `-np 1` and a host-resident MoE expert cache — do **not** combine with `--moe-cache off` (the server refuses to load). Env alias: `LLAMA_ARG_PROMPT_PROCESSING_MODEL`. |
| `--prompt-processing-min-tokens N` | Minimum number of uncached prompt tokens before the swap to the prompt-processing model happens; smaller prompts are processed entirely with the main model (default: `4100`). Env alias: `LLAMA_ARG_PROMPT_PROCESSING_MIN_TOKENS`. |
| `--prompt-processing-gpu-moe N` | Number of prompt-processing expert layers (counted from the end of the model) to copy into VRAM while the prompt-processing model is active; released again at swap-out (default: `0`). Env alias: `LLAMA_ARG_PROMPT_PROCESSING_GPU_MOE`. |
| `--expert-trace` | Log expert routing distributions during decode and prompt processing plus Jaccard overlap / hit rate at each swap. Requires `--prompt-processing-model`. Env alias: `LLAMA_ARG_EXPERT_TRACE`. |

## Environment variables added by these patches

### Prompt-processing expert swap

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLAMA_EXPERT_SWAP_CACHE` | `0` | Opt in (`1`) to letting prompt-processing batches use the MoE VRAM cache instead of bypassing it during the swap. **Not recommended** — PP inserts churn decode-hot pools (see Measurements). |
| `LLAMA_EXPERT_SWAP_NO_PRELOAD` | `0` | With `1`, skip preloading prompt-hot experts at load time; pools start cold and fill on demand. |
| `LLAMA_EXPERT_SWAP_PRELOAD_MAX` | `2048` | Maximum number of experts preloaded into the pools. |
| `LLAMA_EXPERT_SWAP_PRELOAD_PCT` | `80` | Percentage of the preload budget actually used. |
| `LLAMA_EXPERT_SWAP_PREFETCH` | `1` | Background page prefaulting of prompt-processing expert ranges before a swap. Set `0` to disable. |
| `LLAMA_EXPERT_SWAP_PREFETCH_PCT` | `80` | Share of the prefault byte target (0-100). |
| `LLAMA_EXPERT_SWAP_MLOCK` | `1` | `mlock` prompt-processing expert pages so swaps do not stall on page faults. Set `0` to disable. Requires `ulimit -l unlimited`. |

### MoE cache admission / residency controls

| Variable | Default | Meaning |
| --- | --- | --- |
| `GGML_CUDA_MOE_CACHE_MLOCK` | `1` | Pin cached expert pages in host memory (`ulimit -l unlimited` required). |
| `GGML_CUDA_MOE_CACHE_ELITE_PCT` | `20` | Admission promotes only experts in the top `N`% by miss frequency (100 = admit anything). |
| `GGML_CUDA_MOE_CACHE_DEMAND_DECAY` | `4096` | Decay demand counters every `N` lookups so stale hot experts age out. |
| `GGML_CUDA_MOE_CACHE_BUDGET_MB_DEVICES` | — | Per-device budget **cap** on top of the automatic `free-minus-reserve` budget, format `"phys:MiB,phys:MiB,..."`, e.g. `"0:11800"` caps physical GPU 0 at 11800 MiB. |

Debug tracing:

| Variable | Meaning |
| --- | --- |
| `LLAMA_EXPERT_TRACE_DEBUG` | Extra debug output from the context-side expert trace. |
| `GGML_CPU_MOE_TRACE_DEBUG` | Extra debug output from the CPU-side MoE trace. |

The remaining backend knobs (`GGML_CUDA_MOE_CACHE_RESERVE_MB`,
`GGML_CUDA_MOE_CACHE_MODE`, `GGML_CUDA_MOE_CACHE_STATS`, ...) are documented
in [docs/backend/CUDA-MOE-CACHE.md](docs/backend/CUDA-MOE-CACHE.md).

Important: in `auto` mode the automatic budget is `free VRAM − reserve` per
device; `GGML_CUDA_MOE_CACHE_BUDGET_MB` only acts as a **cap**. Raising it
from `40000` to `44000` has no effect when per-device caps already bind
GPU 0.

## Tuned production launch (DeepSeek V4 Flash)

Tuned on node1 against the profile in `~/.local/bin/start_dsv4_flash_q4kxl.sh`:
DeepSeek-V4-Flash-0731 UD-Q4_K_XL target with DSpark drafting and a
lower-quant AD-IQ2_M prompt-processing model. `sudo` + `ulimit -l unlimited`
because both mlock variables are enabled. The single biggest win is
**moving the draft sidecar from CPU to GPU1** (see Measurements).

```sh
sudo bash -c '
pkill -x llama-server 2>/dev/null; sleep 2;
ulimit -l unlimited && \
GGML_CUDA_MOE_CACHE_RESERVE_MB=512 \
GGML_CUDA_MOE_CACHE_ADMIT_AFTER=1 \
GGML_CUDA_MOE_CACHE_INSERTS=256 \
GGML_CUDA_MOE_CACHE_QUEUE_MB=2048 \
GGML_CUDA_MOE_CACHE_MODE=on \
GGML_CUDA_MOE_CACHE_BUDGET_MB=40000 \
GGML_CUDA_MOE_CACHE_BUDGET_MB_DEVICES=0:11800,1:11000,2:11000 \
GGML_CUDA_MOE_CACHE_STATS=1024 \
GGML_CUDA_MOE_CACHE_MLOCK=1 \
GGML_CUDA_MOE_CACHE_ELITE_PCT=60 \
GGML_CUDA_MOE_CACHE_DEMAND_DECAY=4096 \
LLAMA_EXPERT_SWAP_NO_PRELOAD=0 \
LLAMA_EXPERT_SWAP_PREFETCH=1 \
LLAMA_EXPERT_SWAP_MLOCK=1 \
./build/bin/llama-server \
  --host 0.0.0.0 --port 8080 \
  -m /path/to/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
  --prompt-processing-model /path/to/DeepSeek-V4-Flash-0731-AD-IQ2_M-00001-of-00004.gguf \
  --prompt-processing-min-tokens 4100 \
  --prompt-processing-gpu-moe 0 \
  -md /path/to/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 5 -ngld 99 --spec-draft-device CUDA1 \
  -c 167936 --parallel 1 \
  --split-mode layer \
  -t 16 -tb 20 \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --flash-attn on \
  --moe-cache auto \
  --jinja --reasoning on --reasoning-format deepseek \
  -lv 4
'
```

Changes vs. the previous `start_dsv4_flash_q4kxl.sh` defaults:

- `-ngld 0` → `-ngld 99 --spec-draft-device CUDA1` and
  `BUDGET_MB_DEVICES=0:11800` → `0:11800,1:11000,2:11000`: caps GPU1 (and GPU2)
  at 11000 MiB to make room for the ~11 GB Q8_0 draft sidecar on GPU1.
  Draft forward time drops ~6× (≈65 ms → ≈10 ms per 5-token call in logs;
  cumulative `dur(g)` 96 s → 15 s on the same workload).
- `--prompt-processing-min-tokens 8192` → `4100`: matches the new default
  in `common/common.h:514`; long-prompt swapping now engages earlier without
  hurting short prompts.
- `--prompt-processing-gpu-moe 0` kept at 0: pinning PP expert layers
  (`1..4`) showed no measurable PP gain (≈65 t/s in both arms, `n_gb` traces
  identical) while stealing pool VRAM during the swap window.
- `BUDGET_MB=40000` → `44000` is a no-op in `auto` (see note above); left at
  `40000` unless you switch to a fixed budget mode.

What the pieces do on this host:

- `--moe-cache auto` plus fit keeps decode experts host-resident and spends
  the spare VRAM on cache pools; pools total ~29 GB across the three GPUs
  (e.g. 7828 + 10544 + 10994 MiB in the draft-on-GPU1 run).
- Prompts whose uncached token count reaches `4100` swap the expert tensors
  to the AD-IQ2_M prompt-processing model; shorter prompts run entirely on
  the main model. The final prompt batch always decodes with the main model,
  so generation quality is unaffected.
- `-ngld 99 --spec-draft-device CUDA1` keeps the ~11 GB DSpark sidecar on
  the PCH-attached 3090 #2 (still sharing the DMI link, but GPU draft is
  6× faster than the 20-thread CPU draft and frees host threads for target
  expert CPU work).
- `-t 16 -tb 20`: 16 prompt threads, 20 batch threads matching the 20 logical
  CPUs of the i5-14500.
- With both mlock settings enabled, pinned RSS is ~106 GB of the 128 GiB
  available — keep other large processes off this machine.

## Measurements (node1, 2026-08-22, `moe-cache-ppswap` @ `2cd644295` + 4100 default)

Prompts synthesized at ~1.8k (below swap threshold) and ~14k (above) tokens,
each `n_predict 2048 ignore_eos true cache_prompt false`, prose essay workload
(low draft acceptance), DSpark `n_max 5`, context `167936`, `performance`
governor (all cores 4.6 GHz) — same binary, same load order.

| Config | `GGML_CUDA_MOE_CACHE_*` / draft | medium 1.8k pp t/s | medium 1.8k **tg t/s** | long 14k pp t/s | long 14k **tg t/s** | warm 1.8k tg t/s |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (`start_dsv4_flash_q4kxl.sh` defaults, draft CPU) | `RESERVE 512 … BUDGET_DEVICES 0:11800` | 44.71 | **7.68** | 66.15 | **8.53** | 6.98 |
| **tuned** (draft on GPU1) | `… BUDGET_DEVICES 0:11800,1:11000,2:11000` + `-ngld 99 --spec-draft-device CUDA1` | 34.92 | **10.70 (+39%)** | 61.42 | **16.00 (+87%)** | **10.04 (+44%)** |

Why draft-on-GPU wins: `spec … dur(g)` (total time spent in draft forward
passes) goes from `96455 ms` / 1425 calls (≈68 ms/call) on CPU to `≈15500 ms`
(≈9 ms/call) on GPU1 for the same token budget, so each accepted token
spends less wall time even at the same ~2-3 mean acceptance length.

Other knobs tested and **not** recommended for this host:

- `GGML_CUDA_MOE_CACHE_BUDGET_MB=44000`: no effect in `auto` (the per-device
  caps already bind; verified at `ggml/src/ggml-cuda/moe-cache.cu:493-499`).
- `LLAMA_EXPERT_SWAP_CACHE=1` (let PP batches reuse the VRAM cache): long PP
  unchanged (≈65 t/s), warm decode **−35%** (14.08 → 9.32 t/s in the powersave
  run) — PP inserts churn decode-hot pools (admission ≈400k, evictions ≈8k at
  teardown vs. ≈6k/4k in the winning config).
- `--prompt-processing-gpu-moe 4`: no PP gain (65.67 → 61.42 t/s), decode within
  noise (10.70 → 10.70 warm), steals ~40 MB of pool VRAM during swaps.

For a minimal smoke test without the speculative/prompt-processing parts:

```sh
CUDA_VISIBLE_DEVICES=0,1 ./build/bin/llama-server \
    -m /path/to/moe-model.gguf \
    --fit on --moe-cache auto \
    -ngl 99 -fa on -c 8192 -np 1 \
    -t 16 -tb 20
```

Check the log for `[moe-cache] enabled` after the first pool allocation;
use `-lv 4` for detailed backend diagnostics.
