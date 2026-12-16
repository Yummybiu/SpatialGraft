"""
Score a (yes/no) spatial-relation question from a per-pixel saliency map.

The diffusion side will produce, for each object name, a 2-D saliency map
H' x W' (e.g. SD cross-attention to the word "cup" / DIFT cosine to a
template). This module is the pure-CPU layer that turns *two* such maps —
one per object — into an answer to "is A to the left/right/above/below of B?".

Three scoring policies are implemented:

  * "centroid"  — argmax centroid of each map; compare on the asked axis.
  * "soft_centroid" — saliency-weighted centroid; same comparison.
  * "bbox_oracle"  — uses the COCO bbox center directly. This is an upper
                     bound: it isolates whether the *logic* is correct,
                     independent of how good the diffusion signal is.

Convention for image coords:
    x: 0..W-1, increases LEFT -> RIGHT
    y: 0..H-1, increases TOP  -> BOTTOM

Hence:
    "A left of B"   <=>  cx(A) <  cx(B)
    "A right of B"  <=>  cx(A) >  cx(B)
    "A above B"     <=>  cy(A) <  cy(B)
    "A below B"     <=>  cy(A) >  cy(B)

All functions here are CPU-only and unit-testable.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from src.data_loader import SpatialItem, load_spatial_eval  # noqa: E402

ScorePolicy = Literal["centroid", "soft_centroid", "bbox_oracle"]


# ----- centroid extractors --------------------------------------------------


def argmax_centroid(saliency: np.ndarray) -> Tuple[float, float]:
    """Pixel coords (cx, cy) of the saliency argmax."""
    if saliency.ndim != 2:
        raise ValueError(f"saliency must be 2-D, got {saliency.shape}")
    iy, ix = np.unravel_index(np.argmax(saliency), saliency.shape)
    return float(ix), float(iy)


def soft_centroid(
    saliency: np.ndarray,
    temperature: float = 1.0,
    floor: float = 0.0,
) -> Tuple[float, float]:
    """Saliency-weighted centroid in pixel coords.
       saliency >= 0 expected; we softmax by /temperature for stability and
       optionally clip below `floor` before normalising.
    """
    if saliency.ndim != 2:
        raise ValueError(f"saliency must be 2-D, got {saliency.shape}")
    s = saliency.astype(np.float64)
    if floor > 0:
        s = np.maximum(s - floor, 0)
    if temperature != 1.0 and temperature > 0:
        s = np.exp(s / temperature - (s / temperature).max())
    total = s.sum()
    if total <= 0:
        h, w = s.shape
        return (w - 1) / 2.0, (h - 1) / 2.0
    ys, xs = np.indices(s.shape)
    cx = float((xs * s).sum() / total)
    cy = float((ys * s).sum() / total)
    return cx, cy


# ----- bbox oracle ---------------------------------------------------------


def bbox_xywh_center(bbox_xywh: List[float]) -> Tuple[float, float]:
    x, y, w, h = bbox_xywh
    return x + w / 2.0, y + h / 2.0


# ----- relation logic ------------------------------------------------------


def compare_relation(
    cx_a: float, cy_a: float,
    cx_b: float, cy_b: float,
    asked: str,
) -> str:
    """Return 'yes' / 'no' for whether A is in the asked relation to B."""
    asked = asked.lower()
    if asked == "left":
        return "yes" if cx_a < cx_b else "no"
    if asked == "right":
        return "yes" if cx_a > cx_b else "no"
    if asked == "above":
        return "yes" if cy_a < cy_b else "no"
    if asked == "below":
        return "yes" if cy_a > cy_b else "no"
    raise ValueError(f"unknown relation: {asked}")


# ----- depth relations (the v2 scientific core) -----------------------------
#
# Depth convention: LARGER depth value == FARTHER from camera.
#   "A in front of B"  <=>  depth(A) < depth(B)
#   "A behind B"       <=>  depth(A) > depth(B)
# These are the relations a 2-D centroid / bbox CANNOT answer — which is the
# whole point of moving the science onto depth: a 2-D centroid/bbox cannot
# answer "in front of"/"behind".

DEPTH_RELATIONS = {"in front of", "front", "behind", "in front", "ahead of"}


def normalize_depth_relation(rel: str) -> str:
    """Map a free-text relation onto a canonical depth relation or '' if it is
    not a depth relation. Keeps the VSR relation strings working directly.
    """
    r = rel.strip().lower()
    if r in ("in front of", "in front", "front", "ahead of", "infront of"):
        return "in front of"
    if r in ("behind", "at the back of", "in back of"):
        return "behind"
    return ""


def compare_depth_relation(depth_a: float, depth_b: float, asked: str) -> str:
    """yes/no for a depth relation given the two objects' representative depths
    (larger = farther)."""
    canon = normalize_depth_relation(asked)
    if canon == "in front of":
        return "yes" if depth_a < depth_b else "no"
    if canon == "behind":
        return "yes" if depth_a > depth_b else "no"
    raise ValueError(f"not a depth relation: {asked!r}")


def region_depth(
    depth_map: np.ndarray,
    localization: np.ndarray,
    reducer: str = "median",
    weight_threshold: float = 0.5,
) -> float:
    """Representative depth of an object = reduction of the depth map over the
    object's localization footprint.

    - depth_map: (gh, gw), may contain NaN where depth is undefined.
    - localization: (gh, gw) saliency in [0,1] for this object.
    - reducer: 'median' (robust, default) | 'mean' | 'weighted_mean'.
    - weight_threshold: cells with saliency >= this define the footprint
      (for median/mean). For 'weighted_mean' the full saliency is used as weight.
    Returns NaN if no valid cell.
    """
    if depth_map.shape != localization.shape:
        raise ValueError(f"shape mismatch: depth {depth_map.shape} vs loc {localization.shape}")
    valid = np.isfinite(depth_map)
    if reducer == "weighted_mean":
        w = np.where(valid, localization, 0.0).astype(np.float64)
        d = np.where(valid, depth_map, 0.0).astype(np.float64)
        tot = w.sum()
        if tot <= 0:
            return float("nan")
        return float((w * d).sum() / tot)
    mask = valid & (localization >= weight_threshold)
    if not mask.any():
        # fall back to the single most-salient valid cell
        cand = np.where(valid, localization, -1.0)
        if cand.max() < 0:
            return float("nan")
        iy, ix = np.unravel_index(cand.argmax(), cand.shape)
        return float(depth_map[iy, ix])
    vals = depth_map[mask]
    if reducer == "median":
        return float(np.median(vals))
    if reducer == "mean":
        return float(np.mean(vals))
    raise ValueError(f"unknown reducer: {reducer}")


@dataclass
class DepthScoreOutput:
    pred: str
    depth_a: float
    depth_b: float
    margin: float           # |depth_a - depth_b|


def score_depth_from_maps(
    depth_map: np.ndarray,
    loc_a: np.ndarray,
    loc_b: np.ndarray,
    asked: str,
    reducer: str = "median",
    weight_threshold: float = 0.5,
) -> DepthScoreOutput:
    """Answer a depth relation (in front of / behind) from one depth map and
    two object localization maps. This is the depth analog of
    score_from_saliency_pair and is the core read-out of SpatialGraft-Depth.
    """
    da = region_depth(depth_map, loc_a, reducer=reducer, weight_threshold=weight_threshold)
    db = region_depth(depth_map, loc_b, reducer=reducer, weight_threshold=weight_threshold)
    if not (np.isfinite(da) and np.isfinite(db)):
        # undefined depth -> abstain as 'no' but flag via margin nan
        return DepthScoreOutput(pred="no", depth_a=da, depth_b=db, margin=float("nan"))
    pred = compare_depth_relation(da, db, asked)
    return DepthScoreOutput(pred=pred, depth_a=da, depth_b=db, margin=abs(da - db))


# ----- scorer entry points -------------------------------------------------


@dataclass
class ScoreOutput:
    pred: str             # 'yes' | 'no'
    cx_a: float
    cy_a: float
    cx_b: float
    cy_b: float
    margin: float         # |delta on the asked axis| in the same units


def score_from_saliency_pair(
    sal_a: np.ndarray,
    sal_b: np.ndarray,
    asked: str,
    axis: str,                 # 'horizontal' | 'vertical'
    policy: ScorePolicy = "soft_centroid",
    image_hw_for_scale: Optional[Tuple[int, int]] = None,
    sal_hw: Optional[Tuple[int, int]] = None,
) -> ScoreOutput:
    """If the saliency map is at a different resolution than the image, we
    still get the right answer because everything is comparative — both
    centroids live in the *same* coordinate system. `image_hw_for_scale` is
    only used to rescale the margin into image-pixels for reporting.
    """
    if policy == "bbox_oracle":
        raise ValueError("bbox_oracle requires score_from_bbox_pair")
    if policy == "centroid":
        ca = argmax_centroid(sal_a)
        cb = argmax_centroid(sal_b)
    elif policy == "soft_centroid":
        ca = soft_centroid(sal_a)
        cb = soft_centroid(sal_b)
    else:
        raise ValueError(f"unknown policy: {policy}")

    cx_a, cy_a = ca
    cx_b, cy_b = cb
    pred = compare_relation(cx_a, cy_a, cx_b, cy_b, asked)
    if axis == "horizontal":
        margin = abs(cx_a - cx_b)
    else:
        margin = abs(cy_a - cy_b)
    if image_hw_for_scale is not None and sal_hw is not None:
        H, W = image_hw_for_scale
        sH, sW = sal_hw
        if axis == "horizontal":
            margin = margin * (W / max(sW, 1))
        else:
            margin = margin * (H / max(sH, 1))
    return ScoreOutput(pred=pred, cx_a=cx_a, cy_a=cy_a, cx_b=cx_b, cy_b=cy_b, margin=float(margin))


def score_from_bbox_pair(
    bbox_a_xywh: List[float],
    bbox_b_xywh: List[float],
    asked: str,
    axis: str,
) -> ScoreOutput:
    cx_a, cy_a = bbox_xywh_center(bbox_a_xywh)
    cx_b, cy_b = bbox_xywh_center(bbox_b_xywh)
    pred = compare_relation(cx_a, cy_a, cx_b, cy_b, asked)
    margin = abs(cx_a - cx_b) if axis == "horizontal" else abs(cy_a - cy_b)
    return ScoreOutput(pred=pred, cx_a=cx_a, cy_a=cy_a, cx_b=cx_b, cy_b=cy_b, margin=float(margin))


# ----- evaluation over the full pilot set ----------------------------------


def evaluate_bbox_oracle(items: List[SpatialItem]) -> dict:
    """Sanity baseline: with ground-truth bbox centers, how often does the
    logic produce the gold answer? Should be 100% if the dataset is internally
    consistent (it should — we built it that way).
    """
    n = 0
    n_correct = 0
    n_yes_correct = 0
    n_no_correct = 0
    n_yes = 0
    n_no = 0
    for it in items:
        out = score_from_bbox_pair(it.obj_a_bbox, it.obj_b_bbox, it.asked_relation, it.axis)
        n += 1
        if out.pred == it.gold:
            n_correct += 1
            if it.gold == "yes":
                n_yes_correct += 1
            else:
                n_no_correct += 1
        if it.gold == "yes":
            n_yes += 1
        else:
            n_no += 1
    return {
        "policy": "bbox_oracle",
        "n": n,
        "acc": n_correct / max(n, 1),
        "yes_acc": n_yes_correct / max(n_yes, 1),
        "no_acc": n_no_correct / max(n_no, 1),
    }


# ----- self-check ----------------------------------------------------------


def _self_check():
    # synthetic saliency: A is a hot blob on the left, B on the right
    H, W = 16, 32
    sal_a = np.zeros((H, W), dtype=np.float32)
    sal_b = np.zeros((H, W), dtype=np.float32)
    sal_a[8, 5] = 1.0
    sal_b[8, 25] = 1.0
    out = score_from_saliency_pair(sal_a, sal_b, "left", "horizontal", policy="centroid")
    assert out.pred == "yes", out
    out = score_from_saliency_pair(sal_a, sal_b, "right", "horizontal", policy="centroid")
    assert out.pred == "no", out

    # vertical: A above B
    sal_a2 = np.zeros((H, W), dtype=np.float32); sal_a2[2, 10] = 1.0
    sal_b2 = np.zeros((H, W), dtype=np.float32); sal_b2[14, 10] = 1.0
    out = score_from_saliency_pair(sal_a2, sal_b2, "above", "vertical", policy="centroid")
    assert out.pred == "yes", out
    out = score_from_saliency_pair(sal_a2, sal_b2, "below", "vertical", policy="centroid")
    assert out.pred == "no", out

    # soft_centroid degrades gracefully
    out_soft = score_from_saliency_pair(sal_a, sal_b, "left", "horizontal", policy="soft_centroid")
    assert out_soft.pred == "yes", out_soft

    # --- depth scoring (v2 core) ---
    gh, gw = 16, 16
    loc_a = np.zeros((gh, gw), dtype=np.float32); loc_a[8, 4] = 1.0; loc_a[7:10, 3:6] = 0.9
    loc_b = np.zeros((gh, gw), dtype=np.float32); loc_b[8, 12] = 1.0; loc_b[7:10, 11:14] = 0.9
    depth = np.full((gh, gw), np.nan, dtype=np.float32)
    depth[loc_a >= 0.5] = 1.0   # A near
    depth[loc_b >= 0.5] = 3.0   # B far
    d_front = score_depth_from_maps(depth, loc_a, loc_b, "in front of")
    assert d_front.pred == "yes", d_front      # A(near) in front of B(far)
    d_behind = score_depth_from_maps(depth, loc_a, loc_b, "behind")
    assert d_behind.pred == "no", d_behind
    # swap roles: B behind A
    d_b_behind = score_depth_from_maps(depth, loc_b, loc_a, "behind")
    assert d_b_behind.pred == "yes", d_b_behind
    # undefined depth -> abstain 'no' with nan margin
    empty_depth = np.full((gh, gw), np.nan, dtype=np.float32)
    d_undef = score_depth_from_maps(empty_depth, loc_a, loc_b, "in front of")
    assert d_undef.pred == "no" and not np.isfinite(d_undef.margin), d_undef
    # relation normalisation
    assert normalize_depth_relation("in front of") == "in front of"
    assert normalize_depth_relation("at the back of") == "behind"
    assert normalize_depth_relation("left") == ""

    # bbox oracle on real items (must be 100% by construction)
    items = load_spatial_eval()
    summary = evaluate_bbox_oracle(items)
    assert summary["acc"] == 1.0, summary
    print("Geometry and depth checks passed. No model was run.")
    print(f"Label agreement on {summary['n']} questions: acc={summary['acc']:.4f}  "
          f"(yes={summary['yes_acc']:.4f}, no={summary['no_acc']:.4f})")


if __name__ == "__main__":
    _self_check()
