"""
Teaser visualization for pilot Lock-3.

Given an item from spatial_eval and (optionally) two saliency maps — one
from the MLLM attention, one from SD cross-attention — render a 1x4 panel:

   [image + bbox]   [MLLM attn over image]   [SD attn over image]   [verdict]

The verdict panel says:
   "MLLM said: <pred> (X)" / "SD said: <pred> (✓)"  / "gold: <gold>"

We accept saliency maps as numpy arrays of any (h, w) — they are bilinearly
upsampled to the image size and overlaid with a fixed alpha colormap.

Pure CPU. Safe to run any time.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import output_path  # noqa: E402
from src.data_loader import SpatialItem, load_spatial_eval  # noqa: E402
from src.score_with_diffusion import score_from_bbox_pair  # noqa: E402


def _resize_map(m: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    if m is None:
        return None
    if m.shape == target_hw:
        return m
    pil = Image.fromarray((255 * np.clip(m, 0, 1)).astype(np.uint8))
    pil = pil.resize((target_hw[1], target_hw[0]), Image.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0


def _draw_bbox(ax, bbox_xywh, color, label=None):
    import matplotlib.patches as patches
    x, y, w, h = bbox_xywh
    rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor=color,
                             facecolor="none")
    ax.add_patch(rect)
    if label:
        ax.text(x, max(y - 4, 0), label, color=color, fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8, pad=1, edgecolor="none"))


def render_panel(
    item: SpatialItem,
    mllm_attn: Optional[np.ndarray] = None,    # (h, w) in [0,1]
    sd_attn: Optional[np.ndarray] = None,
    mllm_pred: Optional[str] = None,
    sd_pred: Optional[str] = None,
    out_path: Optional[Path] = None,
    suptitle: Optional[str] = None,
):
    import matplotlib.pyplot as plt

    img = Image.open(item.image_path).convert("RGB")
    W, H = img.size

    panels = ["image", "verdict"]
    if mllm_attn is not None:
        panels.insert(1, "mllm")
    if sd_attn is not None:
        panels.insert(-1, "sd")
    n = len(panels)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    if n == 1:
        axes = [axes]
    fig.suptitle(suptitle or item.question, fontsize=11)

    for ax, kind in zip(axes, panels):
        if kind == "image":
            ax.imshow(img)
            _draw_bbox(ax, item.obj_a_bbox, "lime", f"A: {item.obj_a_cat}")
            _draw_bbox(ax, item.obj_b_bbox, "tomato", f"B: {item.obj_b_cat}")
            ax.set_title(f"image\n[{item.axis}]  asked: A {item.asked_relation} B?  gold: {item.gold}")
            ax.axis("off")
        elif kind == "mllm":
            ax.imshow(img, alpha=0.6)
            up = _resize_map(mllm_attn, (H, W))
            ax.imshow(up, cmap="jet", alpha=0.5)
            _draw_bbox(ax, item.obj_a_bbox, "lime")
            _draw_bbox(ax, item.obj_b_bbox, "tomato")
            ax.set_title(f"MLLM attention\npred: {mllm_pred}")
            ax.axis("off")
        elif kind == "sd":
            ax.imshow(img, alpha=0.6)
            up = _resize_map(sd_attn, (H, W))
            ax.imshow(up, cmap="jet", alpha=0.5)
            _draw_bbox(ax, item.obj_a_bbox, "lime")
            _draw_bbox(ax, item.obj_b_bbox, "tomato")
            ax.set_title(f"Diffusion attention\npred: {sd_pred}")
            ax.axis("off")
        elif kind == "verdict":
            ax.axis("off")
            txt_lines = [
                f"Question: {item.question}",
                f"Gold: {item.gold}",
                "",
                f"MLLM:  {mllm_pred}    " + ("OK" if mllm_pred == item.gold else "WRONG"),
                f"SD  :  {sd_pred}    " + ("OK" if sd_pred == item.gold else "WRONG"),
            ]
            ax.text(0.02, 0.95, "\n".join(txt_lines), va="top", fontsize=11,
                    family="monospace")

    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_dataset_overview(
    n_per_axis: int = 6,
    out_dir: Optional[Path] = None,
):
    """Smoke render that shows we can plot bbox+image overlays without any
    attention map — useful before SD/MLLM data exists."""
    if out_dir is None:
        out_dir = output_path("teaser", "_overview").parent
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_spatial_eval()
    horizontal = [x for x in items if x.axis == "horizontal"][:n_per_axis]
    vertical = [x for x in items if x.axis == "vertical"][:n_per_axis]
    for it in horizontal + vertical:
        # pretend MLLM is the bbox oracle (will always be right) for layout sanity
        bb = score_from_bbox_pair(it.obj_a_bbox, it.obj_b_bbox, it.asked_relation, it.axis)
        render_panel(
            it,
            mllm_pred=bb.pred,
            sd_pred="?",
            out_path=out_dir / f"{it.image_id}_{it.axis}_{it.asked_relation}.png",
            suptitle=f"[overview] {it.question}",
        )
    print(f"wrote overview pngs to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overview", action="store_true",
                    help="render bbox-only overview pngs (no attention maps)")
    ap.add_argument("--n_per_axis", type=int, default=4)
    args = ap.parse_args()
    if args.overview:
        render_dataset_overview(n_per_axis=args.n_per_axis)
    else:
        # default: render one teaser placeholder
        item = load_spatial_eval(limit=1)[0]
        out = output_path("teaser", "_placeholder.png")
        render_panel(item, mllm_pred="?", sd_pred="?", out_path=out)
        print(f"wrote placeholder -> {out}")
