"""
Extract per-noun spatial saliency maps from a frozen Stable Diffusion model.

This is the diffusion side of pilot Lock-1 (does diffusion know spatial
layout better than the MLLM?). Two extraction routes are supported, both
forward-only and with no weight updates:

  * "cross_attention"  — stretch the image to SD's resolution, encode it
    through the VAE, run a *single* denoising step at a moderate timestep
    (e.g. t=200), and read the cross-attention from each U-Net layer onto
    the noun token. This is essentially the standard prompt-to-prompt /
    DAAM trick. We average across heads and U-Net layers to get one map
    per noun.

  * "dift"  — DIffusion FeaTures (Tang et al. 2023). Run the same single
    denoising step, but instead read the per-pixel feature volume out of
    a U-Net up-block. For "where is the cup?" we compute cosine similarity
    to a CLIP-text or DIFT-template embedding of the noun. Optional, more
    expensive, kept as a stretch goal for now.

This module is GPU-only at runtime. All pure-logic helpers (token-locating,
map normalisation, noun extraction) are CPU-only. Run as a script with
`--gpu` for an end-to-end smoke test once SD-2.1-base is in models/.

Important notes (must respect at runtime):
  * SD-2.1-base is ~2.5 GiB on disk. We will NEVER co-load it with Qwen on
    the A4000 — load Qwen, dump its outputs to disk, free Qwen, then load
    SD. (See [[hardware-constraints]], [[environment-and-constraints]].)
  * Single denoising step + 384x384 keeps SD around 3-4 GiB.
  * `from_pretrained(..., torch_dtype=fp16)` on a 16 GiB card is fine.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


# ----- pure-logic: prompt + token bookkeeping -------------------------------


def make_prompt(obj_a_cat: str, obj_b_cat: str) -> str:
    """A neutral prompt that mentions both objects without committing to a
    spatial relation. We do NOT inject "left/right" wording — that would
    contaminate the cross-attention with relation cues we're trying to test.
    """
    return f"a photo of a {obj_a_cat} and a {obj_b_cat}"


def find_noun_token_indices(
    tokenizer,
    prompt: str,
    noun_words: List[str],
) -> Dict[str, List[int]]:
    """Return {noun -> token positions in the *tokenized* prompt} so that
    cross-attention extractor can index into the right slots.

    We tokenise the prompt and individually each noun (without specials),
    then find each noun's first contiguous match. Falls back to substring
    char-level match on decoded tokens if the direct match misses (some
    BPE tokenizers split rare words).
    """
    enc = tokenizer(prompt, return_tensors=None, add_special_tokens=True)
    ids = enc["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids[0], list):
        ids = ids[0]

    pieces = [tokenizer.decode([t]) for t in ids]

    out: Dict[str, List[int]] = {}
    for w in noun_words:
        target = " " + w
        # naive: find first piece whose *strip* matches the noun
        positions = []
        for i, p in enumerate(pieces):
            if p.strip().lower() == w.lower():
                positions.append(i)
                break
        if not positions:
            # fallback: char-by-char accumulate
            joined = ""
            run = []
            for i, p in enumerate(pieces):
                if joined and not joined.endswith(" "):
                    joined += ""
                joined += p
                run.append(i)
                if w.lower() in joined.lower().split(" ")[-1:]:
                    positions = [run[-1]]
                    break
        out[w] = positions
    return out


def normalize_map(m, eps: float = 1e-8):
    """Min-max normalise a 2-D array to [0, 1]. CPU-safe (numpy)."""
    import numpy as np
    m = np.asarray(m, dtype=np.float32)
    lo = float(m.min())
    hi = float(m.max())
    if hi - lo < eps:
        return np.zeros_like(m)
    return (m - lo) / (hi - lo)


# ----- GPU runtime: SD attention extraction --------------------------------


@dataclass
class SDBundle:
    pipe: object       # StableDiffusionPipeline (frozen)
    device: str

    def free(self):
        import gc
        import torch
        del self.pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_sd(
    model_dir: Path,
    device: str = "cuda:0",
    dtype: str = "fp16",
) -> SDBundle:
    import torch
    from diffusers import StableDiffusionPipeline

    torch_dtype = torch.float16 if dtype == "fp16" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        str(model_dir),
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    # disable text guidance grad — we only do forward
    for m in [pipe.unet, pipe.vae, pipe.text_encoder]:
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
    return SDBundle(pipe=pipe, device=device)


class CrossAttnRecorder:
    """Forward-hook recorder for cross-attention probabilities in SD's U-Net.

    Records per-layer (B, heads, n_pixels, n_text_tokens) attention, averaged
    over heads later, reshaped to (h, w) for chosen text-token indices.

    SAFETY-CRITICAL DESIGN (de-risked against diffusers 0.30.3, 2026-05-29):
    We do NOT hand-roll the attention math (the old version skipped
    group_norm / norm_cross / spatial_norm / norm_q/k and used a wrong scale,
    silently corrupting maps). Instead the recording processor:
      1. delegates the ACTUAL forward to the module's original processor, so the
         U-Net output is unchanged and generation can never break; then
      2. recomputes ONLY the attention probabilities via diffusers' own
         `attn.get_attention_scores` (which honors scale / upcast / mask),
         replicating the exact q/k preprocessing diffusers uses
         (group_norm on hidden_states, norm_cross on encoder_hidden_states).
    Recording is side-effect-only; if it fails we skip that layer rather than
    poison the run.
    """
    def __init__(self):
        self.records: List = []  # list[(layer_id, attn_probs cpu tensor (B,heads,Q,K))]
        self.hooks = []

    def attach(self, unet):
        from diffusers.models.attention_processor import Attention
        recorder = self

        class RecordingProcessor:
            """Wraps the module's existing processor; records cross-attn probs."""
            def __init__(self, orig_processor, layer_id):
                self.orig = orig_processor
                self.layer_id = layer_id

            def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                         attention_mask=None, temb=None, *args, **kwargs):
                # 1) record probs for cross-attention only, never raising
                if encoder_hidden_states is not None:
                    try:
                        recorder._record(attn, hidden_states, encoder_hidden_states,
                                         attention_mask, temb, self.layer_id)
                    except Exception:  # noqa: BLE001 - recording must never break forward
                        pass
                # 2) delegate the real forward unchanged
                return self.orig(attn, hidden_states,
                                 encoder_hidden_states=encoder_hidden_states,
                                 attention_mask=attention_mask, temb=temb,
                                 *args, **kwargs)

        for name, module in unet.named_modules():
            # cross-attention blocks in SD UNet are named "...attn2"
            if isinstance(module, Attention) and "attn2" in name:
                orig = module.get_processor() if hasattr(module, "get_processor") else module.processor
                module.set_processor(RecordingProcessor(orig, name))
                # remember to restore
                self.hooks.append((module, orig))

    def _record(self, attn, hidden_states, encoder_hidden_states,
                attention_mask, temb, layer_id):
        """Recompute attention probs the way diffusers does, for recording only."""
        import torch  # noqa: F401
        # replicate diffusers preprocessing
        hs = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hs = attn.spatial_norm(hs, temb)
        if hs.ndim == 4:
            b, c, h, w = hs.shape
            hs = hs.view(b, c, h * w).transpose(1, 2)
        bsz = encoder_hidden_states.shape[0]
        seq_len = encoder_hidden_states.shape[1]
        mask = None
        if attention_mask is not None:
            mask = attn.prepare_attention_mask(attention_mask, seq_len, bsz)
        if getattr(attn, "group_norm", None) is not None:
            hs = attn.group_norm(hs.transpose(1, 2)).transpose(1, 2)
        q = attn.to_q(hs)
        ehs = encoder_hidden_states
        if getattr(attn, "norm_cross", None):
            ehs = attn.norm_encoder_hidden_states(encoder_hidden_states)
        k = attn.to_k(ehs)
        # diffusers' own helpers honor heads/scale/upcast and (B,heads,Q,K) shape
        q = attn.head_to_batch_dim(q)
        k = attn.head_to_batch_dim(k)
        probs = attn.get_attention_scores(q, k, mask)   # (B*heads, Q, K)
        # reshape (B*heads, Q, K) -> (B, heads, Q, K)
        bh, Q, K = probs.shape
        heads = attn.heads
        probs = probs.view(bh // heads, heads, Q, K)
        self.records.append((layer_id, probs.detach().float().cpu()))

    def detach(self):
        # restore original processors
        for module, orig in self.hooks:
            try:
                module.set_processor(orig)
            except Exception:  # noqa: BLE001
                pass
        self.hooks.clear()


@dataclass
class SDSpatialMaps:
    per_noun: Dict[str, "np.ndarray"]  # noun -> (h, w) saliency in [0,1]
    grid_hw: Tuple[int, int]
    timesteps: List[int]


def extract_saliency_for_pair(
    bundle: SDBundle,
    image,                          # PIL.Image
    obj_a_cat: str,
    obj_b_cat: str,
    sd_resolution: int = 384,
    timestep: int = 200,
    aggregate_grid_hw: Tuple[int, int] = (24, 24),
) -> SDSpatialMaps:
    """Single-step cross-attention extraction.

    Steps:
      1. resize image -> sd_resolution; VAE encode -> latent z0.
      2. add noise corresponding to `timestep` -> z_t.
      3. run U-Net once with the prompt; record cross-attn for noun tokens.
      4. up-sample / pool each layer's map to `aggregate_grid_hw` and average.
      5. min-max normalise per noun.
    """
    import torch
    import numpy as np
    pipe = bundle.pipe
    device = bundle.device

    prompt = make_prompt(obj_a_cat, obj_b_cat)
    noun_idx_map = find_noun_token_indices(pipe.tokenizer, prompt, [obj_a_cat, obj_b_cat])

    # prep image
    img = image.convert("RGB").resize((sd_resolution, sd_resolution))
    import numpy as np
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    pix = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=pipe.unet.dtype)

    with torch.no_grad():
        latents = pipe.vae.encode(pix).latent_dist.sample() * pipe.vae.config.scaling_factor

        noise = torch.randn_like(latents)
        ts = torch.tensor([timestep], device=device).long()
        zt = pipe.scheduler.add_noise(latents, noise, ts)

        text_inputs = pipe.tokenizer(prompt, padding="max_length",
                                     max_length=pipe.tokenizer.model_max_length,
                                     truncation=True, return_tensors="pt").to(device)
        text_emb = pipe.text_encoder(text_inputs.input_ids)[0]

        rec = CrossAttnRecorder()
        rec.attach(pipe.unet)
        try:
            _ = pipe.unet(zt, ts, encoder_hidden_states=text_emb).sample
        finally:
            rec.detach()

    # aggregate
    th, tw = aggregate_grid_hw
    out_maps: Dict[str, np.ndarray] = {}
    for noun, idxs in noun_idx_map.items():
        if not idxs:
            out_maps[noun] = np.zeros((th, tw), dtype=np.float32)
            continue
        accum = []
        for layer_id, probs in rec.records:
            # probs: (B, heads, q_len, k_len), q_len = h*w of that level
            B, H, Q, K = probs.shape
            if max(idxs) >= K:
                continue
            sub = probs[:, :, :, idxs].mean(dim=-1)  # (B, H, Q)
            sub = sub.mean(dim=1)                    # (B, Q)
            qside = int(round(Q ** 0.5))
            if qside * qside != Q:
                continue
            m = sub[0].reshape(qside, qside)
            # bilinear upsample to common grid
            m4 = m.unsqueeze(0).unsqueeze(0).float()
            m_up = torch.nn.functional.interpolate(m4, size=(th, tw),
                                                   mode="bilinear",
                                                   align_corners=False)
            accum.append(m_up.squeeze(0).squeeze(0).cpu().numpy())
        if not accum:
            out_maps[noun] = np.zeros((th, tw), dtype=np.float32)
        else:
            agg = np.mean(accum, axis=0)
            out_maps[noun] = normalize_map(agg)
    return SDSpatialMaps(per_noun=out_maps, grid_hw=(th, tw), timesteps=[int(timestep)])


# ----- self-check ----------------------------------------------------------


def _self_check_pure():
    # find_noun_token_indices basic round-trip via a stub tokenizer
    class StubTok:
        model_max_length = 77
        def __call__(self, txt, **kw):
            words = ["<s>"] + txt.split() + ["</s>"]
            return {"input_ids": list(range(len(words))), "_words": words}
        def decode(self, ids):
            # use a closure over the last call
            words = self._last
            return words[ids[0]] if ids else ""
        def encode(self, txt, **kw):
            return list(range(len(txt.split())))
    # We just exercise normalize_map and make_prompt instead — the real
    # tokenizer test happens with the actual SD tokenizer at GPU time.
    p = make_prompt("cup", "cake")
    assert p == "a photo of a cup and a cake", p
    import numpy as np
    arr = np.array([[1, 2], [3, 4]], dtype=np.float32)
    nm = normalize_map(arr)
    assert nm.min() == 0.0 and nm.max() == 1.0, nm
    flat = np.zeros((4, 4), dtype=np.float32)
    nm = normalize_map(flat)
    assert nm.sum() == 0.0, nm
    print("self-check OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    _self_check_pure()
    if not args.gpu:
        print("GPU run skipped (no --gpu).")
        sys.exit(0)
    from configs.paths import SD21_BASE_DIR
    if not SD21_BASE_DIR.exists():
        print(f"SD weights not yet at {SD21_BASE_DIR}; skip GPU run.")
        sys.exit(0)
    bundle = load_sd(SD21_BASE_DIR)
    from PIL import Image
    from src.data_loader import load_spatial_eval
    item = load_spatial_eval(limit=1)[0]
    img = Image.open(item.image_path).convert("RGB")
    maps = extract_saliency_for_pair(bundle, img, item.obj_a_cat, item.obj_b_cat)
    for k, v in maps.per_noun.items():
        print(f"  {k}: shape={v.shape}  argmax={tuple(map(int, divmod(int(v.argmax()), v.shape[1])))}")
    bundle.free()
