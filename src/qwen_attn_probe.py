"""
Probe Qwen2.5-VL-3B's attention from a generated answer back onto the image
tokens.

Key facts about Qwen2.5-VL token layout (from its config.json):
    image_token_id  = 151655   # one id per visual patch token in the prompt
    vision_start_id = 151652
    vision_end_id   = 151653

After the model has generated its first answer token (e.g. " yes"), we want
the attention from that answer position back to the image_token slots, on
each layer + head. The result is a 2D map per (layer, head) over the image's
patch grid.

This module is GPU-only at runtime, but ALL pure-logic helpers (token-range
discovery, patch-grid reshaping, head/layer aggregation) are CPU-only and
unit-testable. Run as a script with `--gpu` for an end-to-end smoke test;
without `--gpu` it just imports & prints the API.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


# ----- pure-logic helpers (CPU, testable) -----------------------------------

QWEN25_IMAGE_TOKEN_ID = 151655


def find_image_token_span(input_ids_1d) -> Tuple[int, int]:
    """Given a 1-D LongTensor of input_ids, return (start, end_exclusive) of
    the contiguous run of image tokens. Asserts the run is contiguous.
    Works on torch.Tensor or list[int].
    """
    if hasattr(input_ids_1d, "tolist"):
        ids = input_ids_1d.tolist()
    else:
        ids = list(input_ids_1d)
    positions = [i for i, t in enumerate(ids) if t == QWEN25_IMAGE_TOKEN_ID]
    if not positions:
        raise ValueError("no image tokens found in input_ids")
    start, end = positions[0], positions[-1] + 1
    expected = list(range(start, end))
    if positions != expected:
        raise ValueError(
            f"image token run is not contiguous: first={start} last={end-1} "
            f"count={len(positions)} expected={end-start}"
        )
    return start, end


def patch_grid_for(num_image_tokens: int, image_hw: Tuple[int, int],
                   patch_pixel: int = 14, merge: int = 2) -> Tuple[int, int]:
    """Recover the (gh, gw) image token grid Qwen2.5-VL produced for an
    image of pixel size (h, w). The model patches at 14px and merges 2x2,
    so each visual token covers 28x28 pixels.

    We round to nearest 28 and divide; if the product matches num_image_tokens
    we accept; else we factor num_image_tokens against the aspect ratio.
    """
    h, w = image_hw
    eff = patch_pixel * merge
    gh_guess = max(1, round(h / eff))
    gw_guess = max(1, round(w / eff))
    if gh_guess * gw_guess == num_image_tokens:
        return gh_guess, gw_guess
    # fallback: search factor pairs whose ratio is closest to w/h
    target = w / max(h, 1)
    best = None
    for gh in range(1, num_image_tokens + 1):
        if num_image_tokens % gh == 0:
            gw = num_image_tokens // gh
            ratio = gw / gh
            err = abs(ratio - target)
            if best is None or err < best[0]:
                best = (err, gh, gw)
    if best is None:
        raise ValueError(f"cannot factor {num_image_tokens} into a grid for hw={image_hw}")
    return best[1], best[2]


@dataclass
class AttentionProbeResult:
    """All maps shaped (gh, gw); aggregated over heads."""
    per_layer_maps: list             # list[np.ndarray] of length n_layers
    last_layer_map: object           # np.ndarray (gh, gw)
    avg_last_k_layers_map: object    # np.ndarray (gh, gw)
    grid_hw: Tuple[int, int]
    image_token_span: Tuple[int, int]
    answer_token_pos: int            # position whose attention we read


# ----- GPU runtime ----------------------------------------------------------


def probe_attention(
    bundle,
    image_path: Path,
    question: str,
    answer_token_choice: str = "first_generated",  # or "last_prompt"
    last_k: int = 4,
    max_image_side: int = 768,
) -> AttentionProbeResult:
    """Run model with output_attentions=True, return per-layer/head maps.

    answer_token_choice:
      * "last_prompt"     — attention at the final prompt position (no generation)
      * "first_generated" — generate one token greedily, read its attention
    """
    import torch
    import numpy as np
    from src.load_qwen import build_inputs

    inputs, image = build_inputs(bundle, image_path, question, max_image_side=max_image_side)
    input_ids = inputs["input_ids"][0]
    img_start, img_end = find_image_token_span(input_ids)
    n_img = img_end - img_start
    gh, gw = patch_grid_for(n_img, (image.size[1], image.size[0]))

    if answer_token_choice == "last_prompt":
        with torch.no_grad():
            out = bundle.model(**inputs, output_attentions=True, use_cache=False)
        attentions = out.attentions  # tuple of (B, heads, T, T)
        ans_pos = inputs["input_ids"].shape[1] - 1
    elif answer_token_choice == "first_generated":
        with torch.no_grad():
            gen = bundle.model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                output_attentions=True,
                return_dict_in_generate=True,
            )
        # generate() with output_attentions returns gen.attentions = tuple[step]
        # of tuple[layer] of (B, heads, T_q, T_k). For step 0 (first generated)
        # T_q == 1.
        step0 = gen.attentions[0]  # tuple[layer]
        attentions = step0
        ans_pos = 0  # within step's queries
    else:
        raise ValueError(answer_token_choice)

    per_layer_maps = []
    for layer_attn in attentions:
        # shape (1, H, T_q, T_k) — for last_prompt T_q==prompt_len; for
        # first_generated T_q==1.
        a = layer_attn.float()
        if answer_token_choice == "last_prompt":
            row = a[0, :, ans_pos, img_start:img_end]   # (H, n_img)
        else:
            row = a[0, :, 0, img_start:img_end]          # (H, n_img)
        # head-mean
        row = row.mean(dim=0).cpu().numpy().reshape(gh, gw)
        per_layer_maps.append(row)

    last_layer_map = per_layer_maps[-1]
    if last_k > 0 and len(per_layer_maps) >= last_k:
        avg_last_k = np.mean(per_layer_maps[-last_k:], axis=0)
    else:
        avg_last_k = last_layer_map

    return AttentionProbeResult(
        per_layer_maps=per_layer_maps,
        last_layer_map=last_layer_map,
        avg_last_k_layers_map=avg_last_k,
        grid_hw=(gh, gw),
        image_token_span=(img_start, img_end),
        answer_token_pos=ans_pos,
    )


# ----- self-check -----------------------------------------------------------


def _self_check_pure_logic():
    # patch_grid_for: 24x32 image -> (gh, gw) where gh*gw = ?
    # synthetic test: num_image_tokens = 24*32 = 768 (after 28-px effective patch)
    gh, gw = patch_grid_for(num_image_tokens=24 * 32, image_hw=(672, 896))
    assert (gh, gw) == (24, 32), (gh, gw)
    # non-divisible fallback path
    gh, gw = patch_grid_for(num_image_tokens=600, image_hw=(672, 896))
    assert gh * gw == 600 and gw >= gh, (gh, gw)

    # find_image_token_span
    ids = [1, 2, 151655, 151655, 151655, 4, 5]
    s, e = find_image_token_span(ids)
    assert (s, e) == (2, 5), (s, e)
    try:
        find_image_token_span([1, 151655, 2, 151655])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-contiguous run")
    print("self-check OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="actually load Qwen + probe one item")
    ap.add_argument("--answer_token", default="first_generated",
                    choices=["first_generated", "last_prompt"])
    args = ap.parse_args()

    _self_check_pure_logic()
    if not args.gpu:
        print("GPU run skipped (no --gpu). Pure-logic self-check passed.")
        sys.exit(0)

    from src.data_loader import load_spatial_eval
    from src.load_qwen import load_qwen
    bundle = load_qwen(mode="bf16")
    item = load_spatial_eval(limit=1)[0]
    res = probe_attention(bundle, item.image_path, item.question,
                          answer_token_choice=args.answer_token)
    print(f"grid={res.grid_hw} img_span={res.image_token_span} layers={len(res.per_layer_maps)}")
    print(f"last_layer_map shape={res.last_layer_map.shape} sum={res.last_layer_map.sum():.4f}")
    bundle.free()
