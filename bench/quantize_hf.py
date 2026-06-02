#!/usr/bin/env python3
"""Quantize an HF model with ModelOpt and export a *unified HF checkpoint*
(hf_quant_config.json embedded) that the TRT-LLM pytorch backend loads directly.

This exists because TRT-LLM's bundled examples/quantization/quantize.py only emits
the legacy TensorRT-LLM checkpoint format (export_tensorrt_llm_checkpoint), which
(a) the pytorch backend can't load and (b) crashes on multimodal composite configs
(e.g. Gemma4Config has no top-level vocab_size). We call export_hf_checkpoint instead.

For multimodal models the vision/audio towers are left in original precision — they
are dead weight for a text-throughput benchmark and only invite calibration/export
breakage. Only the language model is quantized.

Usage (inside the container):
    python3 /bench/quantize_hf.py --model_dir /workspace/models/<m> \
        --output_dir /workspace/quantized/<m>_W4A16_AWQ --qformat int4_awq --calib_size 128
"""
from __future__ import annotations

import argparse
import torch
from pathlib import Path

import modelopt.torch.quantization as mtq
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoConfig, AutoTokenizer

# Map our qformat names to ModelOpt config attribute names (resolved lazily so a
# renamed/absent config for an unused format can't break import).
QFORMAT_ATTR = {
    "int4_awq": "INT4_AWQ_CFG",
    "w4a8_awq": "W4A8_AWQ_BETA_CFG",
    "fp8": "FP8_DEFAULT_CFG",
    "int8_sq": "INT8_SMOOTHQUANT_CFG",
}

# Submodules to leave unquantized:
#  - multimodal towers / projectors / head (dead weight for a text bench)
#  - Gemma 4 Per-Layer-Embedding Linears (per_layer_input_gate / _projection /
#    _model_projection): the gemma4 pytorch loader can't load AWQ-quantized
#    versions of these (output-dim vs group_size mismatch). *per_layer* catches all.
EXCLUDE_PATTERNS = [
    "*audio_tower*", "*vision_tower*",
    "*embed_audio*", "*embed_vision*", "*multi_modal_projector*",
    "*per_layer*",
    "*lm_head*",
]


def load_model(model_dir: str):
    """Load with the right auto-class; multimodal models aren't AutoModelForCausalLM."""
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    except Exception:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--qformat", default="int4_awq", choices=list(QFORMAT_ATTR))
    ap.add_argument("--calib_size", type=int, default=128)
    ap.add_argument("--max_seq", type=int, default=512)
    ap.add_argument("--exclude_attn", action="store_true",
                    help="leave attention (q/k/v/o_proj) in bf16; quantize MLP only. "
                         "Needed on Gemma4+AWQ where the fused-QKV loader can't reconcile "
                         "group-scales across GQA dims.")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.model_dir)
    model.eval()

    # Text-only calibration corpus (cnn_dailymail is cached in the image).
    from datasets import load_dataset
    ds = load_dataset("cnn_dailymail", "3.0.0", split="train")
    texts = [ds[i]["article"] for i in range(args.calib_size)]

    def forward_loop(m):
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt", truncation=True,
                      max_length=args.max_seq).input_ids.to("cuda")
            with torch.no_grad():
                m(input_ids=ids)
            if (i + 1) % 32 == 0:
                print(f"  calib {i+1}/{len(texts)}", flush=True)

    base_cfg = getattr(mtq, QFORMAT_ATTR[args.qformat])
    cfg = {**base_cfg}
    cfg["quant_cfg"] = {**cfg["quant_cfg"]}
    patterns = list(EXCLUDE_PATTERNS)
    if args.exclude_attn:
        patterns += ["*q_proj*", "*k_proj*", "*v_proj*", "*o_proj*"]
    for pat in patterns:
        cfg["quant_cfg"][pat] = {"enable": False}

    print(f"[quantize_hf] quantizing language model ({args.qformat}); "
          f"excluding towers/projectors/head", flush=True)
    model = mtq.quantize(model, cfg, forward_loop)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=str(out))
    tok.save_pretrained(str(out))
    print(f"EXPORTED -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
