# trt-llm-test

Local TensorRT-LLM testbench for measuring **speed + VRAM** of LLMs on a single
RTX 3090 (Ampere SM 86, 24 GB, CUDA 13 host). Built to find the minimum-footprint
config per model so multiple models can eventually be co-located on one card.

## Decisions

| Topic | Choice | Reason |
|---|---|---|
| Install | NGC Docker (see `docker/run.sh`) | Avoids host CUDA 13 / TRT-LLM CUDA conflict. |
| Image | `release:1.3.0rc16` | First with Gemma 4 support. RC-quality; rollback target = stable `1.2.0`. |
| Backend | **pytorch** (default in TRT-LLM 1.2+) | No engine build; runs checkpoints directly. Legacy `tensorrt` build path kept behind `BACKEND=tensorrt`. |
| Default quant | W4A16 AWQ (`int4_awq`) | Only useful low-bit path on Ampere (see constraints). |
| Storage | `./workspace/` (gitignored) | Weights, quantized checkpoints, engines all local. |
| Dimensions | Speed + VRAM | Tool-calling / reasoning evals deferred. |

## Layout

```
bench/         host-side scripts
  run_bench.sh    end-to-end driver (dataset -> [build] -> VRAM sample -> throughput -> summary)
  quantize_hf.py  ModelOpt -> unified HF checkpoint (pytorch-backend loadable)
  quantize.sh     wrapper for the legacy ModelOpt TRT-checkpoint export
  vram_sampler.py host-side nvidia-smi sampler
configs/       reference KV/LLM-API option files
docker/        run.sh container wrapper (override image via TRTLLM_IMAGE)
results/       per-run output dirs (gitignored)
workspace/     mounted into container (gitignored)
  models/      raw HF weights
  quantized/   ModelOpt quantized checkpoints (<slug>_<quant>/)
  datasets/    synthetic prompt datasets
```

## Usage

```bash
# Interactive shell in the container
./docker/run.sh

# Quantize a model to AWQ (pytorch-backend loadable; standard CausalLM)
./docker/run.sh bash -c "python3 /bench/quantize_hf.py \
  --model_dir /workspace/models/<slug> \
  --output_dir /workspace/quantized/<slug>_W4A16_AWQ --qformat int4_awq --calib_size 128"

# Benchmark (pytorch backend; bf16 = raw weights, W4A16_AWQ = quantized checkpoint)
KV_MAX_TOKENS=12288 ./bench/run_bench.sh <hf_id> W4A16_AWQ 1024 256 100 8 capped
#                                          model    quant     isl osl  n  bs tag
```

Env knobs: `BACKEND` (pytorch|tensorrt), `KV_FRACTION`, `KV_MAX_TOKENS` (cap KV
pool tokens), `KV_DTYPE`, `QUANT_CKPT`. Results land in `results/<RUN_ID>/` with a
per-run `llm_api_options.yaml` for provenance.

## Hardware constraints (Ampere SM 86)

Supported low-bit paths: **W4A16 AWQ**, W4A16 GPTQ. Not usable: NVFP4 / W4A8
(Hopper/Blackwell), FP8 (listed but 0 FP8 TFLOPS on the 3090 — no acceleration).
→ **W4A16 AWQ is the choice.** bf16 only fits models up to ~10B.

## Results

Granite 4.1 8B, ISL 1024 / OSL 256 / 100 req / batch 8 (tensorrt backend, image 1.1.0):

| Config | Output tok/s | Peak VRAM | p50 lat |
|---|---|---|---|
| bf16, KV frac 0.85 | 248 | 23.5 GB | 56 s |
| W4A16_AWQ, KV frac 0.85 | 410 | 22.3 GB | 34 s |
| W4A16_AWQ, `KV_MAX_TOKENS=12288` | 409 | **7.9 GB** | 35 s |

**Key finding — cap the KV pool.** TRT-LLM pre-reserves `free_gpu_memory_fraction`
(0.85) of free VRAM as the paged KV pool at startup regardless of need, masking
AWQ's smaller weights. Capping `max_tokens` to just above `batch*(isl+osl)` cut the
footprint ~14 GB with no throughput loss. Granite is weight-bound at ~7.9 GB
(4.8 GB AWQ weights + 1.9 GB KV + ~1.2 GB overhead).

## Progress log

- **Granite 4.1 8B** benchmarked (above). Repo public: github.com/tabris2015/trt-llm-test.
- **INT8 KV cache:** not reachable via trtllm-bench (tensorrt runtime rejects
  `kv_cache.dtype`; build enum has no KV-quant). ~1 GB gain on granite anyway. The
  pytorch path / `quantize_hf.py --kv_cache_dtype` can bake it in for big models.
- **Upgraded to image 1.3.0rc16** to chase Gemma 4; refactored `run_bench.sh` for
  the pytorch backend; added `quantize_hf.py` (the bundled `quantize.py` only emits
  the legacy TRT checkpoint, which the pytorch backend can't load).
- **Gemma 4 E4B — NOT VIABLE on 1.3.0rc16.** The rc/stack are sound (bf16 loads
  fully), but Gemma 4's days-old quant support is broken: ModelOpt's
  `export_hf_checkpoint` rewrites the attention weights in a layout the gemma4
  loader can't consume (fails on `o_proj` / fused `qkv` with factor-of-2 shape
  mismatches, even with attention left in bf16). Also needed `*per_layer*` excluded
  (PLE gates). Parked pending upstream fixes; raw weights kept.
- **Pivoting to Qwen3-8B** (standard CausalLM, no multimodal/PLE/fusion baggage) as
  the granite peer, on the same 1.3.0rc16 image.

## Next steps

1. Self-quantize `Qwen/Qwen3-8B` to W4A16 AWQ via `quantize_hf.py`, capped
   throughput run (ISL1024/OSL256/bs8) → compare footprint & tok/s to granite.
2. Re-baseline granite on 1.3.0rc16 (tensorrt build) for a same-stack comparison.
3. Pick a VLM for the eventual co-location pair; revisit Gemma 4 when its TRT-LLM
   quant path matures.
4. Deferred: tool-calling / reasoning evals; `trtllm-serve` co-location with
   per-model VRAM budgets.
