"""
Load Qwen2.5-VL-3B-Instruct from the read-only path.

Two load modes:
  * "bf16"  ~ 6-7 GiB VRAM, default when free VRAM > 9 GiB
  * "int4"  ~ 2-3 GiB VRAM, fallback when VRAM is tight

We never write into the model dir. `device_map="cuda:0"` keeps everything on
the single A4000.

Run as a script for a smoke-test (image+question, prints the answer).
"""
from __future__ import annotations

import argparse
import gc
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import torch
from PIL import Image

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import QWEN25_VL_3B_DIR  # noqa: E402

LoadMode = Literal["bf16", "int4", "fp16", "auto"]


@dataclass
class QwenBundle:
    model: object       # Qwen2_5_VLForConditionalGeneration
    processor: object   # Qwen2_5_VLProcessor
    mode: str
    device: str

    def free(self):
        del self.model
        del self.processor
        gc.collect()
        torch.cuda.empty_cache()


def _free_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    return free / 1024 / 1024


def _pick_mode(requested: LoadMode) -> LoadMode:
    if requested != "auto":
        return requested
    free = _free_vram_mib()
    if free > 9000:
        return "bf16"
    return "int4"


def load_qwen(
    mode: LoadMode = "auto",
    model_dir: Path = QWEN25_VL_3B_DIR,
    attn_implementation: str = "eager",  # eager → enables output_attentions cleanly
) -> QwenBundle:
    from transformers import (
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    actual = _pick_mode(mode)
    kwargs = {
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
    }
    if actual == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = "cuda:0"
    elif actual == "fp16":
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = "cuda:0"
    elif actual == "int4":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["quantization_config"] = bnb
        kwargs["device_map"] = "cuda:0"
    else:
        raise ValueError(f"unknown mode {actual!r}")

    print(f"[load_qwen] free VRAM ~{_free_vram_mib():.0f} MiB, mode={actual}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_dir), **kwargs
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)

    print(f"[load_qwen] loaded; free VRAM ~{_free_vram_mib():.0f} MiB")
    return QwenBundle(model=model, processor=processor, mode=actual, device="cuda:0")


def build_inputs(
    bundle: QwenBundle,
    image_path: Path,
    question: str,
    max_image_side: int = 768,
):
    """Return a dict of model-ready inputs on the right device."""
    image = Image.open(image_path).convert("RGB")
    if max_image_side and max(image.size) > max_image_side:
        scale = max_image_side / max(image.size)
        new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
        image = image.resize(new_size, Image.BICUBIC)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    text = bundle.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = bundle.processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    return {k: v.to(bundle.device) if hasattr(v, "to") else v for k, v in inputs.items()}, image


@torch.no_grad()
def generate_answer(
    bundle: QwenBundle,
    image_path: Path,
    question: str,
    max_new_tokens: int = 8,
    max_image_side: int = 768,
) -> str:
    inputs, _ = build_inputs(bundle, image_path, question, max_image_side=max_image_side)
    out = bundle.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
    )
    # strip the prompt tokens
    in_len = inputs["input_ids"].shape[1]
    gen = out[:, in_len:]
    text = bundle.processor.batch_decode(gen, skip_special_tokens=True)[0]
    return text.strip()


@contextmanager
def qwen_loaded(mode: LoadMode = "auto"):
    bundle = load_qwen(mode=mode)
    try:
        yield bundle
    finally:
        bundle.free()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="auto", choices=["auto", "bf16", "fp16", "int4"])
    p.add_argument("--smoke", action="store_true", help="run smoke test on first eval item")
    args = p.parse_args()

    bundle = load_qwen(mode=args.mode)
    print(f"model class: {type(bundle.model).__name__}")
    print(f"params (M): {sum(p.numel() for p in bundle.model.parameters()) / 1e6:.1f}")

    if args.smoke:
        from src.data_loader import load_spatial_eval
        items = load_spatial_eval(limit=3)
        for it in items:
            ans = generate_answer(bundle, it.image_path, it.question)
            mark = "OK " if it.gold.lower() in ans.lower() else "X  "
            print(f"  {mark} q={it.question} gold={it.gold} -> {ans!r}")
    bundle.free()
    print("done")
