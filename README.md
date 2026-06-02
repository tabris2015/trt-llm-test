# trt-llm-test

Local TensorRT-LLM testbench. RTX 3090, 24GB VRAM, CUDA 13 host.

## Decisions

| Topic | Choice | Reason |
|---|---|---|
| Install | NGC Docker `nvcr.io/nvidia/tensorrt-llm/release:1.1.0` | Avoids host CUDA 13 / TRT-LLM CUDA 12.x conflict. |
| Default quant | INT4 AWQ | Required for >8B models on 24GB; baseline for the small ones too. |
| First model | `ibm-granite/granite-4.1-8b` (`GraniteForCausalLM`) | Pure transformer; TRT-LLM has a `granite` type. |
| Storage | `./workspace/` (gitignored) | Models, checkpoints, engines all local. |
| First dimensions | Speed + VRAM | Tool calling and reasoning evals deferred. |

## Layout

```
bench/         host-side scripts (vram sampler, orchestrator)
configs/       per-run knobs (kv cache fraction, extra LLM-API options)
docker/        run.sh wrapper
results/       per-run output dirs (gitignored)
workspace/     mounted into container (gitignored)
  models/      raw HF weights
  checkpoints/ TRT-LLM converted checkpoints (if needed)
  engines/     built TRT engines (cached by trtllm-bench)
  datasets/    synthetic prompt datasets for trtllm-bench
```

## Usage (once Docker image is pulled and weights are present)

```bash
# Interactive shell in the container
./docker/run.sh

# End-to-end benchmark
./bench/run_bench.sh ibm-granite/granite-4.1-8b int4_awq 1024 256 100 baseline
```

`run_bench.sh` starts the VRAM sampler, generates a synthetic dataset, then
runs `trtllm-bench throughput` and `trtllm-bench latency` inside the container.
Results land in `results/<RUN_ID>/`.

## Hardware constraints

RTX 3090 = Ampere (SM 86). **No native FP8.** Realistic quant paths:
- INT4 AWQ (recommended default)
- INT8 weight-only
- W8A8 SmoothQuant
- FP16 / BF16 (only for <=10B models)

## Results so far

Granite 4.1 8B, ISL 1024 / OSL 256 / 100 req / batch 8:

| Config | Output tok/s | Peak VRAM | p50 lat |
|---|---|---|---|
| bf16, KV frac 0.85 | 248 | 23.5 GB | 56 s |
| W4A16_AWQ, KV frac 0.85 | 410 | 22.3 GB | 34 s |
| W4A16_AWQ, `KV_MAX_TOKENS=12288` | 409 | **7.9 GB** | 35 s |

Key finding: TRT-LLM pre-reserves `free_gpu_memory_fraction` (0.85) of free VRAM
as the paged KV pool at startup, regardless of need — so AWQ's smaller weights
were masked by a bigger pool. Capping `max_tokens` to just above
`batch * (isl+osl)` cut footprint by ~14 GB with no throughput loss. Use this to
budget VRAM when co-locating models.

## Model VRAM budget (rough, INT4 AWQ + headroom for 8K KV)

| Model | Weights | Fits? |
|---|---|---|
| Granite 4.1 8B | ~5 GB | yes, ample |
| Gemma 3 27B class | ~14 GB | tight; ~4K context only |
| Qwen 3 32B class | ~17 GB | very tight; small batch only |
| Qwen VL | TBD when ID resolved | TBD |
