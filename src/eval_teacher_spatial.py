"""
Run any SpatialTeacher over a spatial-eval set and write predictions in the
SAME jsonl schema as eval_qwen_spatial.py, so analyze_2x2.py can join MLLM vs
teacher directly.

Pipeline per item:
  1. teacher.localize(image, [obj_a, obj_b]) -> localization maps (+ optional depth)
  2. score:
       - directional relation (left/right/above/below) -> score_from_saliency_pair
       - depth relation (in front of / behind)          -> score_depth_from_maps
  3. emit {image_id, question, gold, pred, axis, relation, teacher, ...}

The teacher is injected, so this works for:
  - OracleBBoxTeacher  (CPU, no weights)  -> upper bound + unit-testable
  - SDTeacher          (GPU)              -> the real SpatialGraft-SD signal
  - depth/detector teachers later         -> ablation rows

GPU only if the injected teacher needs it. With OracleBBoxTeacher this whole
script runs on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import output_path  # noqa: E402
from src.data_loader import load_spatial_eval, SpatialItem  # noqa: E402
from src.score_with_diffusion import (  # noqa: E402
    score_from_saliency_pair,
    score_depth_from_maps,
    normalize_depth_relation,
)
from src.teachers.base import SpatialTeacher  # noqa: E402


def _relation_of(item: SpatialItem) -> str:
    """Relation string for this item; prefer an explicit 'relation' if present
    (VSR-derived items), else the directional asked_relation."""
    return getattr(item, "relation", None) or item.asked_relation


def score_item_with_teacher(out, item: SpatialItem) -> dict:
    """Given a TeacherOutput `out` for this item, produce a prediction dict.
    Chooses depth vs directional scoring from the relation."""
    rel = _relation_of(item)
    loc = out.localization
    a, b = item.obj_a_cat, item.obj_b_cat
    map_a = loc.get(a)
    map_b = loc.get(b)

    is_depth = bool(normalize_depth_relation(rel))
    pred = "no"
    detail = {}
    if map_a is None or map_b is None:
        detail = {"note": "missing localization for an object"}
        pred = "no"
    elif is_depth:
        if out.has_depth():
            ds = score_depth_from_maps(out.depth, map_a, map_b, rel)
            pred = ds.pred
            detail = {"depth_a": ds.depth_a, "depth_b": ds.depth_b, "margin": ds.margin}
        else:
            detail = {"note": "depth relation but teacher has no depth -> abstain no"}
            pred = "no"
    else:
        ss = score_from_saliency_pair(map_a, map_b, item.asked_relation, item.axis)
        pred = ss.pred
        detail = {"cx_a": ss.cx_a, "cy_a": ss.cy_a, "cx_b": ss.cx_b,
                  "cy_b": ss.cy_b, "margin": ss.margin}

    return {
        "image_id": item.image_id,
        "file_name": item.file_name,
        "axis": item.axis,
        "asked_relation": item.asked_relation,
        "relation": rel,
        "question": item.question,
        "gold": item.gold,
        "pred": pred,
        "is_depth": is_depth,
        "detail": detail,
    }


def run(teacher: SpatialTeacher, items: List[SpatialItem], out_path: Path,
        log_every: int = 50) -> dict:
    n = 0
    correct = 0
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            try:
                tout = teacher.localize(it.image_path, [it.obj_a_cat, it.obj_b_cat])
                row = score_item_with_teacher(tout, it)
            except Exception as e:  # noqa: BLE001
                row = {
                    "image_id": it.image_id, "file_name": it.file_name,
                    "axis": it.axis, "asked_relation": it.asked_relation,
                    "relation": _relation_of(it), "question": it.question,
                    "gold": it.gold, "pred": "no", "error": str(e),
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if row.get("pred") == it.gold:
                correct += 1
            if log_every and n % log_every == 0:
                print(f"  [{n}/{len(items)}] acc={correct/n:.3f} "
                      f"({(time.time()-t0)/n:.2f}s/it)")
    return {"n": n, "acc": correct / max(n, 1), "out": str(out_path)}


def build_teacher(kind: str, grid_hw=(24, 24)) -> SpatialTeacher:
    if kind == "oracle":
        # Oracle needs per-item bbox registration; handled in the oracle run path.
        from src.teachers.base import OracleBBoxTeacher
        return OracleBBoxTeacher(grid_hw=grid_hw)
    if kind == "sd":
        from src.teachers.teacher_sd import SDTeacher
        return SDTeacher(grid_hw=grid_hw)
    raise ValueError(f"unknown teacher kind: {kind}")


def run_oracle(items: List[SpatialItem], out_path: Path, grid_hw=(24, 24)) -> dict:
    """Oracle teacher needs the GT bbox of each object registered per item;
    do that inline so the generic `run` stays teacher-agnostic."""
    from src.teachers.base import OracleBBoxTeacher
    from PIL import Image
    n = 0; correct = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            teacher = OracleBBoxTeacher(grid_hw=grid_hw)
            # image size from the file (CPU, fast); fall back to bbox extents
            try:
                with Image.open(it.image_path) as im:
                    W, H = im.size
            except Exception:  # noqa: BLE001
                W = max(it.obj_a_bbox[0] + it.obj_a_bbox[2],
                        it.obj_b_bbox[0] + it.obj_b_bbox[2], 1)
                H = max(it.obj_a_bbox[1] + it.obj_a_bbox[3],
                        it.obj_b_bbox[1] + it.obj_b_bbox[3], 1)
            teacher.register(it.obj_a_cat, it.obj_a_bbox, (W, H))
            teacher.register(it.obj_b_cat, it.obj_b_bbox, (W, H))
            tout = teacher.localize(None, [it.obj_a_cat, it.obj_b_cat])
            row = score_item_with_teacher(tout, it)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if row["pred"] == it.gold:
                correct += 1
    return {"n": n, "acc": correct / max(n, 1), "out": str(out_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score spatial questions and save one prediction per line.")
    ap.add_argument("--teacher", default="oracle", choices=["oracle", "sd"],
                    help="Use annotated boxes on CPU (oracle, default) or a diffusion model (sd).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Use the first N questions (default 0 for all).")
    ap.add_argument("--out", default=None,
                    help="Prediction file relative to outputs/ (default teacher_NAME/spatial_eval_pred.jsonl).")
    ap.add_argument("--grid", type=int, default=24,
                    help="Side length of the square localization grid (default 24).")
    args = ap.parse_args()

    items = load_spatial_eval(limit=args.limit if args.limit > 0 else None)
    out = output_path(args.out or f"teacher_{args.teacher}/spatial_eval_pred.jsonl")
    grid = (args.grid, args.grid)

    if args.teacher == "oracle":
        summary = run_oracle(items, out, grid_hw=grid)
    else:
        teacher = build_teacher(args.teacher, grid_hw=grid)
        summary = run(teacher, items, out)
        if hasattr(teacher, "free"):
            teacher.free()
    print(json.dumps(summary, indent=2))
