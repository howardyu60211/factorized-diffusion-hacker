"""
Loading DeepFloyd IF on an 8 GB laptop GPU (RTX 4060 Laptop).

Pitfalls we hit (see docs/pitfalls.md):
  * T5-XXL (4.7B params) does not fit next to the UNets in 8 GB. We run it ONCE
    on the CPU in bfloat16 (~9.5 GB RAM) and cache the embeddings on disk, so
    the GPU only ever holds the two UNets (~0.8 GB + ~0.9 GB fp16).
  * IF repos are gated: accept the licence on the HF page + `hf auth login`.
  * Only download what we need (allow_patterns) — the repos also ship .bin
    duplicates, an 8-bit T5 and a safety checker (~25 GB in total).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

STAGE1 = os.environ.get("IF_STAGE1", "DeepFloyd/IF-I-M-v1.0")
STAGE2 = os.environ.get("IF_STAGE2", "DeepFloyd/IF-II-M-v1.0")
CACHE = Path(__file__).resolve().parent.parent / "outputs" / "cache" / "embeds"


def download_weights():
    """Fetch only fp16 safetensors + configs (≈ 11 GB instead of ≈ 40 GB)."""
    from huggingface_hub import snapshot_download

    common = ["model_index.json", "*/config.json", "*/*_config.json", "*/special_tokens_map.json",
              "*/spiece.model", "*/tokenizer_config.json"]
    snapshot_download(STAGE1, allow_patterns=common + [
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/model.fp16-*.safetensors",
        "text_encoder/model.safetensors.index.fp16.json",
    ])
    snapshot_download(STAGE2, allow_patterns=common + ["unet/diffusion_pytorch_model.fp16.safetensors"])


# ------------------------------------------------------------------ text
def _key(prompt: str) -> Path:
    return CACHE / (hashlib.sha1(prompt.encode()).hexdigest()[:16] + ".pt")


@torch.no_grad()
def encode_prompts(prompts: list[str]) -> torch.Tensor:
    """(len(prompts), 77, 4096) T5 embeddings, cached on disk. '' = unconditional."""
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [p for p in dict.fromkeys(prompts) if not _key(p).exists()]
    if todo:
        from transformers import T5EncoderModel, T5Tokenizer

        print(f"[T5] encoding {len(todo)} new prompt(s) on CPU (bf16)…", flush=True)
        tok = T5Tokenizer.from_pretrained(STAGE1, subfolder="tokenizer")
        enc = T5EncoderModel.from_pretrained(STAGE1, subfolder="text_encoder", variant="fp16",
                                             torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
        for p in todo:
            ids = tok(p, padding="max_length", max_length=77, truncation=True, add_special_tokens=True,
                      return_tensors="pt")
            e = enc(ids.input_ids, attention_mask=ids.attention_mask).last_hidden_state
            torch.save(e.to(torch.float16).cpu(), _key(p))
            print(f"   cached: {p!r}", flush=True)
        del enc
    return torch.cat([torch.load(_key(p)) for p in prompts])


# ------------------------------------------------------------------ unets
def load_stage(stage: int, device="cuda"):
    from diffusers import DDPMScheduler, UNet2DConditionModel

    repo = STAGE1 if stage == 1 else STAGE2
    unet = UNet2DConditionModel.from_pretrained(repo, subfolder="unet", variant="fp16",
                                                torch_dtype=torch.float16).to(device).eval()
    sched = DDPMScheduler.from_pretrained(repo, subfolder="scheduler")
    extra = None
    if stage == 2:
        extra = DDPMScheduler.from_pretrained(repo, subfolder="image_noising_scheduler")
    return unet, sched, extra
