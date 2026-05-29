"""
SpatialGraft injection: graft a frozen spatial teacher's layout into a frozen
MLLM at inference time. No weight updates.

Three injection mechanisms (the paper's mechanism ablation). The MATH of each is
implemented here as pure, CPU-testable functions; the part that must touch the
live model (registering hooks on Qwen2.5-VL's attention) is isolated in
`install_graft_hook`, which is GPU-time work and raises NotImplementedError
until wired against the real model.

  C1  attention-mix   : on chosen decoder layers, mix the model's attention over
                        visual-token keys with a teacher target distribution T:
                            a' = renorm( (1-alpha)*a + alpha*T )   on visual keys
                        (text-key attention left untouched; row re-normalised).
  C2  latent-opt      : ControlMLLM-style — optimise an additive latent on the
                        MLP output to raise attention energy on T. (stub)
  C3  token-graft     : prepend k "spatial tokens" carrying T (and depth order)
                        so the model can read relative position WITHOUT relying on
                        its (possibly broken) positional encoding. We build the
                        target token *features* here; the actual prepend is GPU work.

Why this is not the prior art (kept short; full notes in the paper draft):
  - The target T comes from a FROZEN image generator (or any SpatialTeacher),
    not a human box (cf. ControlMLLM) and not a trained fusion (cf. VEGA-3D).
  - C3 carries position explicitly, a hedge against the "spatial failure is a
    positional-encoding problem" diagnosis: even if the MLLM's PE is weak, a
    grafted token can state the relation directly.

Coordinate / grid conventions match src/qwen_attn_probe.py (visual tokens laid
out row-major over a (gh, gw) grid) and src/teachers/base.py.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


@dataclass
class GraftConfig:
    mechanism: str = "attention_mix"        # 'attention_mix' | 'latent_opt' | 'token_graft'
    target_layers: Tuple[int, ...] = (24, 28, 32)
    alpha: float = 0.3                      # mix weight (C1) / step scale (C2)
    sigma_blur: float = 1.0                 # smooth the target mask
    only_on_visual_keys: bool = True        # never touch text-text attention
    apply_to_heads: str = "all"             # 'all' | 'top_k_by_signal'
    annealing: bool = False                 # ramp alpha across layers
    mismatch_gate: bool = False             # only inject where model attn disagrees with T
    mismatch_thresh: float = 0.30           # cosine-sim below this => "mismatch"


# ----- target construction (pure CPU) ---------------------------------------


def _resize_blur(m: np.ndarray, hw: Tuple[int, int], sigma_blur: float) -> np.ndarray:
    from PIL import Image
    th, tw = hw
    pil = Image.fromarray((255 * np.clip(m, 0, 1)).astype(np.uint8))
    pil = pil.resize((tw, th), Image.BILINEAR)
    a = np.asarray(pil, dtype=np.float32) / 255.0
    if sigma_blur and sigma_blur > 0:
        try:
            from scipy.ndimage import gaussian_filter
            a = gaussian_filter(a, sigma=sigma_blur)
        except ImportError:
            pass
    return a


def build_target_mask_from_sd(
    sd_map_a,
    sd_map_b,
    visual_grid_hw,
    sigma_blur: float = 1.0,
):
    """Combine two teacher saliency maps into a normalised target distribution
    over the MLLM visual-token grid. Returns (flat_dist (n_vis,), target_2d).

    The union (max) lets the answer token attend to EITHER object. Pure CPU.
    """
    th, tw = visual_grid_hw
    ta = _resize_blur(np.asarray(sd_map_a, dtype=np.float32), (th, tw), sigma_blur)
    tb = _resize_blur(np.asarray(sd_map_b, dtype=np.float32), (th, tw), sigma_blur)
    target = np.maximum(ta, tb)
    flat = target.reshape(-1)
    s = flat.sum()
    if s > 0:
        flat = flat / s
    return flat, target


# ----- C1: attention mixing math (pure CPU, the core of the method) ---------


def mix_attention_row(
    attn_row: np.ndarray,        # (n_keys,) attention from one query over all keys, sums~1
    visual_span: Tuple[int, int],
    target_dist: np.ndarray,     # (n_visual,) sums~1, aligned to visual keys
    alpha: float,
    only_on_visual_keys: bool = True,
) -> np.ndarray:
    """Mix one attention row with the teacher target on visual keys, preserving
    the total probability mass on the visual block (so the text/visual balance
    the model chose is respected — we only RE-DISTRIBUTE attention *within* the
    visual block toward the teacher's target).

    Returns a new row that still sums to ~1.
    """
    start, end = visual_span
    n_vis = end - start
    if target_dist.shape[0] != n_vis:
        raise ValueError(f"target_dist len {target_dist.shape[0]} != visual span {n_vis}")
    row = attn_row.astype(np.float64).copy()
    vis = row[start:end]
    vis_mass = vis.sum()
    if vis_mass <= 0:
        return attn_row  # nothing to redistribute
    t = target_dist.astype(np.float64)
    tsum = t.sum()
    if tsum <= 0:
        return attn_row
    t = t / tsum
    # current visual distribution (conditional on being in the visual block)
    vis_cond = vis / vis_mass
    mixed_cond = (1.0 - alpha) * vis_cond + alpha * t
    # rescale back to the SAME visual mass, so text-key attention is untouched
    row[start:end] = mixed_cond * vis_mass
    if not only_on_visual_keys:
        # (optional) renormalise the whole row; default keeps text mass fixed
        s = row.sum()
        if s > 0:
            row = row / s
    return row.astype(attn_row.dtype)


def cosine_mismatch(attn_row_visual: np.ndarray, target_dist: np.ndarray) -> float:
    """1 - cosine similarity between the model's visual attention and the
    teacher target. High => model is looking somewhere else => good candidate
    for injection (used by the mismatch gate)."""
    a = attn_row_visual.astype(np.float64)
    b = target_dist.astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return 1.0
    cos = float(np.dot(a, b) / (na * nb))
    return 1.0 - max(min(cos, 1.0), -1.0)


def should_inject(attn_row: np.ndarray, visual_span: Tuple[int, int],
                  target_dist: np.ndarray, cfg: GraftConfig) -> bool:
    """Mismatch gate: inject only where the model's visual attention disagrees
    with the teacher target beyond cfg.mismatch_thresh. If gating is off, always
    inject."""
    if not cfg.mismatch_gate:
        return True
    s, e = visual_span
    vis = attn_row[s:e]
    return cosine_mismatch(vis, target_dist) >= cfg.mismatch_thresh


def layer_alpha(cfg: GraftConfig, layer_idx: int) -> float:
    """Per-layer alpha. With annealing, ramp linearly across target_layers so
    deeper layers get a stronger nudge; otherwise constant."""
    if not cfg.annealing or not cfg.target_layers:
        return cfg.alpha
    layers = sorted(cfg.target_layers)
    if layer_idx not in layers:
        return 0.0
    pos = layers.index(layer_idx)
    frac = (pos + 1) / len(layers)
    return cfg.alpha * frac

# ----- C3: token-graft feature builder (pure CPU) ---------------------------


def build_graft_tokens(
    target_2d: np.ndarray,            # (gh, gw) teacher saliency union
    depth_order: Optional[str] = None,  # 'a_front' | 'b_front' | None
    n_tokens: int = 2,
) -> dict:
    """Build the *content* of the spatial tokens to prepend (C3). We don't have
    the MLLM embedding here, so we emit a compact, model-agnostic descriptor that
    the GPU-side code turns into soft tokens:

      - centroids of the two strongest blobs (relative coords in [0,1]),
      - optional depth order.

    This is the hedge against broken positional encoding: the relation is stated
    explicitly rather than left for the MLLM's PE to infer.
    """
    gh, gw = target_2d.shape
    flat_sorted = np.argsort(target_2d.flatten())[::-1]
    peaks = []
    for idx in flat_sorted:
        y, x = divmod(int(idx), gw)
        if any(abs(y - py) + abs(x - px) <= 2 for py, px in peaks):
            continue
        peaks.append((y, x))
        if len(peaks) >= n_tokens:
            break
    descriptors = [{"cy": y / max(gh - 1, 1), "cx": x / max(gw - 1, 1)}
                   for (y, x) in peaks]
    return {
        "n_tokens": len(descriptors),
        "peaks_relcoord": descriptors,
        "depth_order": depth_order,
        "grid_hw": (gh, gw),
    }


# ----- GPU-side hook (stub until wired against Qwen2.5-VL) -------------------


def install_graft_hook(model, cfg: GraftConfig, target_dist, visual_token_span):
    """Register hooks on the chosen decoder layers so that, during the forward
    pass, attention over visual keys is mixed with target_dist (C1) — using
    `mix_attention_row` per (head,query) row, gated by `should_inject`.

    GPU-time work: needs the exact Qwen2.5-VL attention module + a way to
    intercept post-softmax probabilities (or rebuild them). Until wired, this
    raises so a CPU run fails loudly rather than silently no-op'ing.
    """
    raise NotImplementedError(
        "install_graft_hook needs the live Qwen2.5-VL attention module. The "
        "math is ready and tested (mix_attention_row / should_inject / "
        "layer_alpha); wire them into a forward hook once on GPU."
    )


# ----- self-check ------------------------------------------------------------


def _self_check():
    sa = np.zeros((24, 24), dtype=np.float32); sa[12, 4] = 1.0
    sb = np.zeros((24, 24), dtype=np.float32); sb[12, 19] = 1.0
    flat, target = build_target_mask_from_sd(sa, sb, visual_grid_hw=(16, 16))
    assert target.shape == (16, 16)
    assert abs(flat.sum() - 1.0) < 1e-5

    # C1: mixing moves visual attention toward target while preserving vis mass
    n_keys = 10
    span = (2, 8)               # 6 visual keys
    row = np.zeros(n_keys, dtype=np.float64)
    row[0:2] = 0.1              # text keys (mass 0.2)
    row[2:8] = 0.8 / 6          # visual keys uniform (mass 0.8)
    tgt = np.zeros(6); tgt[5] = 1.0   # teacher: attend to last visual key
    mixed = mix_attention_row(row, span, tgt, alpha=0.5)
    assert abs(mixed[0:2].sum() - 0.2) < 1e-9   # text mass preserved
    assert abs(mixed[2:8].sum() - 0.8) < 1e-9   # visual mass preserved
    assert mixed[7] > row[7]                     # mass shifted toward key 5
    assert abs(mixed.sum() - 1.0) < 1e-9

    assert cosine_mismatch(tgt, tgt) < 1e-9
    other = np.zeros(6); other[0] = 1.0
    assert abs(cosine_mismatch(other, tgt) - 1.0) < 1e-9

    cfg = GraftConfig(mismatch_gate=True, mismatch_thresh=0.3)
    aligned_row = np.zeros(n_keys); aligned_row[7] = 1.0
    assert should_inject(aligned_row, span, tgt, cfg) is False
    misaligned = np.zeros(n_keys); misaligned[2] = 1.0
    assert should_inject(misaligned, span, tgt, cfg) is True
    assert should_inject(misaligned, span, tgt, GraftConfig(mismatch_gate=False)) is True

    cfg2 = GraftConfig(alpha=0.4, annealing=True, target_layers=(10, 20, 30))
    assert layer_alpha(cfg2, 10) < layer_alpha(cfg2, 30)
    assert layer_alpha(cfg2, 99) == 0.0
    assert layer_alpha(GraftConfig(alpha=0.4, annealing=False), 10) == 0.4

    info = build_graft_tokens(target, depth_order="a_front", n_tokens=2)
    assert info["n_tokens"] == 2
    cxs = sorted(d["cx"] for d in info["peaks_relcoord"])
    assert cxs[0] < cxs[1]
    assert info["depth_order"] == "a_front"

    print("graft_spatial self-check OK (target + C1 mix + gate + anneal + C3)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    _self_check()
    if not args.gpu:
        print("GPU run skipped (no --gpu); install_graft_hook is a stub until wired.")
