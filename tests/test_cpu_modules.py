"""CPU-only tests. Run with `python -m pytest tests/`.

We intentionally do NOT load any GPU model here. Tests cover:
  * configs/paths.py write-guard
  * src/data_loader.py   (1070-item shape, all images resolvable)
  * src/score_with_diffusion.py  (centroid/relation/oracle)
  * src/qwen_attn_probe.py  (token-span + grid factoring)
  * src/sd_spatial_signal.py  (prompt + normalisation)
  * src/analyze_2x2.py  (cells + McNemar)
  * src/method_a_attn_guide.py (target mask construction)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

from configs import paths as P
from src.data_loader import load_spatial_eval
from src.score_with_diffusion import (
    argmax_centroid,
    bbox_xywh_center,
    compare_relation,
    evaluate_bbox_oracle,
    score_from_bbox_pair,
    score_from_saliency_pair,
    soft_centroid,
)
from src.qwen_attn_probe import find_image_token_span, patch_grid_for
from src.sd_spatial_signal import make_prompt, normalize_map
from src.analyze_2x2 import mcnemar_p_value, image_clustered_bootstrap
from src.method_a_attn_guide import build_target_mask_from_sd
from src.score_with_diffusion import (
    compare_depth_relation,
    normalize_depth_relation,
    region_depth,
    score_depth_from_maps,
)
from src.teachers import OracleBBoxTeacher, SpatialTeacher
from src.build_vsr import relation_bucket, vsr_record_to_item, caption_to_question


# ----- paths --------------------------------------------------------------


def test_paths_writable_target_under_proj():
    P.assert_writable_target(P.OUTPUTS_DIR / "tmp.txt")


def test_paths_writable_target_refuses_readonly():
    with pytest.raises(PermissionError):
        P.assert_writable_target(P.QWEN25_VL_3B_DIR / "tmp.txt")


def test_paths_assets_exist():
    # spatial_eval.jsonl is committed and must always be present.
    assert P.PROJ_ROOT.exists()
    assert P.SPATIAL_EVAL_JSONL.exists()
    # External read-only assets (COCO, model weights) are NOT committed; only
    # check them when a read-only root is actually configured & present.
    if not P.READONLY_ROOT.exists():
        pytest.skip("READONLY_ROOT not configured (set SPATIALGRAFT_READONLY_ROOT)")
    assert P.COCO_VAL_ANNOTATIONS.exists()
    assert P.COCO_VAL_IMAGES.exists()


# ----- data ---------------------------------------------------------------


def test_dataset_shape():
    items = load_spatial_eval()
    assert len(items) == 1070
    yes = sum(1 for x in items if x.gold == "yes")
    no = sum(1 for x in items if x.gold == "no")
    assert yes == no == 535


def test_all_images_resolve():
    if not P.COCO_VAL_IMAGES.exists():
        pytest.skip("COCO val2017 not present (set SPATIALGRAFT_READONLY_ROOT)")
    items = load_spatial_eval()
    missing = [it for it in items if not it.image_path.exists()]
    assert not missing, missing[:3]


def test_dataset_internal_consistency_via_bbox_oracle():
    items = load_spatial_eval()
    s = evaluate_bbox_oracle(items)
    assert s["acc"] == 1.0


# ----- scorer -------------------------------------------------------------


def test_relation_logic():
    assert compare_relation(0, 0, 10, 0, "left") == "yes"
    assert compare_relation(0, 0, 10, 0, "right") == "no"
    assert compare_relation(5, 0, 5, 10, "above") == "yes"
    assert compare_relation(5, 10, 5, 5, "above") == "no"


def test_argmax_centroid():
    a = np.zeros((10, 20), dtype=np.float32)
    a[3, 17] = 1.0
    cx, cy = argmax_centroid(a)
    assert (cx, cy) == (17.0, 3.0)


def test_soft_centroid_handles_zero_map():
    a = np.zeros((10, 20), dtype=np.float32)
    cx, cy = soft_centroid(a)
    # falls back to image center
    assert abs(cx - 9.5) < 1e-6 and abs(cy - 4.5) < 1e-6


def test_score_from_saliency_pair_centroid():
    H, W = 16, 32
    a = np.zeros((H, W), dtype=np.float32); a[8, 5] = 1.0
    b = np.zeros((H, W), dtype=np.float32); b[8, 25] = 1.0
    assert score_from_saliency_pair(a, b, "left", "horizontal", "centroid").pred == "yes"
    assert score_from_saliency_pair(a, b, "right", "horizontal", "centroid").pred == "no"


def test_bbox_oracle_pair_correctness():
    out = score_from_bbox_pair([0, 0, 10, 10], [50, 0, 10, 10], "left", "horizontal")
    assert out.pred == "yes"
    out = score_from_bbox_pair([50, 0, 10, 10], [0, 0, 10, 10], "left", "horizontal")
    assert out.pred == "no"


# ----- qwen probe ----------------------------------------------------------


def test_find_image_token_span_contiguous():
    s, e = find_image_token_span([1, 2, 151655, 151655, 151655, 9])
    assert (s, e) == (2, 5)


def test_find_image_token_span_noncontiguous_errors():
    with pytest.raises(ValueError):
        find_image_token_span([1, 151655, 2, 151655])


def test_patch_grid_for_exact():
    gh, gw = patch_grid_for(num_image_tokens=24 * 32, image_hw=(672, 896))
    assert (gh, gw) == (24, 32)


def test_patch_grid_for_factor_fallback():
    gh, gw = patch_grid_for(num_image_tokens=600, image_hw=(672, 896))
    assert gh * gw == 600


# ----- sd spatial signal --------------------------------------------------


def test_make_prompt_neutral():
    p = make_prompt("cup", "cake")
    assert "left" not in p and "right" not in p
    assert p == "a photo of a cup and a cake"


def test_normalize_map_min_max():
    arr = np.array([[1, 2], [3, 4]], dtype=np.float32)
    nm = normalize_map(arr)
    assert nm.min() == 0.0 and nm.max() == 1.0


def test_normalize_map_constant():
    arr = np.zeros((4, 4), dtype=np.float32)
    nm = normalize_map(arr)
    assert nm.sum() == 0.0


# ----- 2x2 analysis -------------------------------------------------------


def test_mcnemar_p_known_cases():
    assert mcnemar_p_value(0, 0) == 1.0
    assert 0.0 < mcnemar_p_value(1, 9) < 0.05


# ----- method A target mask ------------------------------------------------


def test_target_mask_normalised_and_concentrated():
    sa = np.zeros((24, 24), dtype=np.float32); sa[12, 4] = 1.0
    sb = np.zeros((24, 24), dtype=np.float32); sb[12, 19] = 1.0
    flat, target = build_target_mask_from_sd(sa, sb, (16, 16), sigma_blur=0.0)
    assert abs(flat.sum() - 1.0) < 1e-5
    # the two strongest cells should be in two different columns (=different obj)
    top2 = np.argsort(target.flatten())[-2:]
    cols = top2 % 16
    assert cols[0] != cols[1]


# ----- depth scoring (v2 core) --------------------------------------------


def _two_object_depth_setup():
    gh, gw = 16, 16
    loc_a = np.zeros((gh, gw), dtype=np.float32); loc_a[7:10, 3:6] = 1.0
    loc_b = np.zeros((gh, gw), dtype=np.float32); loc_b[7:10, 11:14] = 1.0
    depth = np.full((gh, gw), np.nan, dtype=np.float32)
    depth[loc_a >= 0.5] = 1.0   # A near
    depth[loc_b >= 0.5] = 3.0   # B far
    return depth, loc_a, loc_b


def test_depth_relation_normalisation():
    assert normalize_depth_relation("in front of") == "in front of"
    assert normalize_depth_relation("at the back of") == "behind"
    assert normalize_depth_relation("BEHIND") == "behind"
    assert normalize_depth_relation("left") == ""


def test_compare_depth_relation():
    assert compare_depth_relation(1.0, 3.0, "in front of") == "yes"
    assert compare_depth_relation(3.0, 1.0, "in front of") == "no"
    assert compare_depth_relation(3.0, 1.0, "behind") == "yes"
    with pytest.raises(ValueError):
        compare_depth_relation(1.0, 2.0, "left")


def test_region_depth_median_and_nan():
    depth, loc_a, loc_b = _two_object_depth_setup()
    assert region_depth(depth, loc_a) == 1.0
    assert region_depth(depth, loc_b) == 3.0
    empty = np.full_like(depth, np.nan)
    assert np.isnan(region_depth(empty, loc_a))


def test_score_depth_from_maps():
    depth, loc_a, loc_b = _two_object_depth_setup()
    assert score_depth_from_maps(depth, loc_a, loc_b, "in front of").pred == "yes"
    assert score_depth_from_maps(depth, loc_a, loc_b, "behind").pred == "no"
    assert score_depth_from_maps(depth, loc_b, loc_a, "behind").pred == "yes"
    # undefined depth -> abstain 'no', nan margin
    out = score_depth_from_maps(np.full_like(depth, np.nan), loc_a, loc_b, "in front of")
    assert out.pred == "no" and np.isnan(out.margin)


# ----- clustered bootstrap -------------------------------------------------


def test_clustered_bootstrap_basic():
    # all-correct -> acc 1.0 with tight CI; resampling at image level
    rows = [{"image_id": i // 2, "mllm_correct": True} for i in range(20)]
    def acc(rs):
        return sum(1 for r in rs if r["mllm_correct"]) / len(rs) if rs else float("nan")
    pt, lo, hi = image_clustered_bootstrap(rows, acc, n_boot=200, seed=1)
    assert pt == 1.0 and lo == 1.0 and hi == 1.0


def test_clustered_bootstrap_handles_empty():
    pt, lo, hi = image_clustered_bootstrap([], lambda rs: 0.0, n_boot=10)
    assert np.isnan(pt)


# ----- teacher interface ---------------------------------------------------


def test_oracle_teacher_localization_ordering():
    t = OracleBBoxTeacher(grid_hw=(24, 24))
    t.register("cup", [0, 100, 80, 120], (640, 480))
    t.register("cake", [400, 100, 90, 120], (640, 480))
    out = t.localize(None, ["cup", "cake"])
    assert isinstance(t, SpatialTeacher)
    assert out.grid_hw == (24, 24)
    cup_cx = int(np.unravel_index(out.localization["cup"].argmax(), (24, 24))[1])
    cake_cx = int(np.unravel_index(out.localization["cake"].argmax(), (24, 24))[1])
    assert cup_cx < cake_cx
    assert not out.has_depth()


def test_oracle_teacher_depth_proxy():
    t = OracleBBoxTeacher(grid_hw=(16, 16), object_depths={"bear": 1.0, "person": 3.0})
    t.register("bear", [200, 200, 100, 100], (640, 480))
    t.register("person", [210, 190, 120, 200], (640, 480))
    out = t.localize(None, ["bear", "person"])
    assert out.has_depth()
    assert np.isfinite(out.depth).any()


def test_oracle_teacher_unknown_object_empty():
    t = OracleBBoxTeacher(grid_hw=(8, 8))
    out = t.localize(None, ["ghost"])
    assert out.localization["ghost"].sum() == 0.0


# ----- VSR importer (verified schema) --------------------------------------


def test_vsr_relation_bucket():
    assert relation_bucket("in front of") == "depth"
    assert relation_bucket("behind") == "depth"
    assert relation_bucket("left of") == "direction"
    assert relation_bucket("far away from") == "other"


def test_vsr_record_to_item():
    rec = {"image": "000000050403.jpg",
           "caption": "The teddy bear is in front of the person.",
           "label": 1, "relation": "in front of"}
    it = vsr_record_to_item(rec)
    assert it["bucket"] == "depth"
    assert it["gold"] == "yes"
    assert it["source"] == "vsr"
    assert it["file_name"] == "000000050403.jpg"
    rec2 = dict(rec); rec2["label"] = 0
    assert vsr_record_to_item(rec2)["gold"] == "no"


def test_vsr_caption_to_question_no_leak():
    q = caption_to_question("The cup is left of the cake.")
    assert q.endswith("Answer yes or no.")
    assert "true about the image" in q
