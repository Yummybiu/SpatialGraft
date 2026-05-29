"""
Method A skeleton: ControlMLLM-style test-time attention guidance using
SD-derived spatial layout maps.

Recipe (still being designed; this is the runnable skeleton):

  1. Load Qwen2.5-VL-3B in bf16. Get its visual-token start/end span.
  2. For each item, ask SD to produce per-noun saliency maps for obj_a and
     obj_b (via src.sd_spatial_signal). FREE SD before continuing — A4000.
  3. Build a target attention mask M over the visual-token grid:
        M[obj_a positions] = 1
        M[obj_b positions] = 1
        normalize so rows sum to 1
     This represents where the *answer-token* SHOULD attend.
  4. Forward Qwen, but at the chosen layer(s), instead of using the model's
     own attention, replace it with a smooth interpolation:
        attn_new = (1 - alpha) * attn_orig + alpha * M
     where alpha is annealed from a small value (0.1) up to a tuned best.
     This is gradient-free; it's a forward-only substitution.
  5. Generate the answer; record probabilities of yes/no.
  6. Optional: apply only to layers where the original attention map
     correlates poorly with the SD map (mismatch detection).

Why this differs from the prior art (so we have a story):
  - ControlMLLM (2407.21534) does test-time attention guidance using
    user-provided regions / segmentation masks. We instead provide an
    ML-discovered region from a frozen image diffusion model. This means
    no human box, no extra grounding model — the spatial knowledge comes
    from a generator the field already has.
  - VEGA-3D (2603.19235) uses video diffusion features but TRAINS a token
    fuser. We are forward-only, no weight updates.
  - AdaptVis (2503.01773) re-decodes attention based on the model's own
    self-attention statistics. We inject EXTERNAL spatial knowledge.
  - DUSA (2501.00873), Diffusion-TTA (2311.16102): both modify weights.
    We don't.

This file is intentionally a skeleton at this stage; the actual hook
implementation depends on Qwen2.5-VL's attention forward signature and
will be filled in once we've verified the diffusion side passes Lock-1.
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


@dataclass
class GuideConfig:
    target_layers: Tuple[int, ...] = (24, 28, 32)   # last few decoder layers
    alpha: float = 0.3                              # mixing weight
    sigma_blur: float = 1.0                         # smooth target mask
    only_on_visual_keys: bool = True                # leave text-text attention alone
    apply_to_heads: str = "all"                     # 'all' | 'top_k_by_signal'
    annealing: bool = False                         # ramp alpha across layers


def build_target_mask_from_sd(
    sd_map_a,      # np.ndarray (gh, gw)
    sd_map_b,
    visual_grid_hw,
    sigma_blur: float = 1.0,
):
    """Combine the two saliency maps into a target attention mask over
    Qwen's visual-token grid (gh, gw), then flatten to (n_visual,) and
    normalize.

    This is pure CPU.
    """
    import numpy as np
    from PIL import Image
    th, tw = visual_grid_hw

    def to_target(m):
        pil = Image.fromarray((255 * np.clip(m, 0, 1)).astype(np.uint8))
        pil = pil.resize((tw, th), Image.BILINEAR)
        a = np.asarray(pil, dtype=np.float32) / 255.0
        if sigma_blur > 0:
            try:
                from scipy.ndimage import gaussian_filter
                a = gaussian_filter(a, sigma=sigma_blur)
            except ImportError:
                pass
        return a

    ta = to_target(sd_map_a)
    tb = to_target(sd_map_b)
    # union via max (so the answer can attend to either object)
    target = np.maximum(ta, tb)
    flat = target.reshape(-1)
    s = flat.sum()
    if s > 0:
        flat = flat / s
    return flat, target


def install_attention_guidance_hook(model, cfg: GuideConfig, target_dist,
                                    visual_token_span: Tuple[int, int]):
    """Register pre-forward hooks on the chosen decoder layers' attention
    modules so that — for keys inside visual_token_span — the attention
    distribution is mixed with target_dist.

    NOTE: This requires us to monkey-patch Qwen2_5_VL's attention forward.
    Filling in this hook is GPU-time work; we leave a NotImplementedError
    here so anyone trying to run it without GPU sees a clear error.
    """
    raise NotImplementedError(
        "Method A attention-guidance hook not yet implemented; this is the "
        "scaffold. Need to: (a) locate Qwen2.5-VL's attention module, "
        "(b) wrap its forward to mix attention probs with target_dist on "
        "visual-token keys."
    )


# ----- self-check ---------------------------------------------------------


def _self_check():
    import numpy as np
    sa = np.zeros((24, 24), dtype=np.float32); sa[12, 4] = 1.0
    sb = np.zeros((24, 24), dtype=np.float32); sb[12, 19] = 1.0
    flat, target = build_target_mask_from_sd(sa, sb, visual_grid_hw=(16, 16))
    assert target.shape == (16, 16), target.shape
    # sums to ~1
    assert abs(flat.sum() - 1.0) < 1e-5
    # mass concentrated on the two object regions
    coords = np.argsort(target.flatten())[-10:]
    print("self-check OK; flat sum =", flat.sum(), "top-10 indices =", coords.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    _self_check()
    if not args.gpu:
        print("GPU run skipped.")
