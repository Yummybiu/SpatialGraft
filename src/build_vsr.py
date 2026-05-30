"""
Import the VSR (Visual Spatial Reasoning) dataset into our spatial-eval schema.

VSR jsonl line (verified 2026-05-29 from the official repo):
  {"image": "000000050403.jpg",
   "image_link": "http://images.cocodataset.org/train2017/000000050403.jpg",
   "caption": "The teddy bear is in front of the person.",
   "label": 1,                  # 1 = True (gold yes), 0 = False (gold no)
   "relation": "in front of",
   "annotator_id": 31,
   "vote_true_validator_id": [...], "vote_false_validator_id": [...]}

VSR is a caption-VERIFICATION task: judge whether the caption truly describes
the image. That maps directly to our yes/no schema:
    question = 'Is this statement true about the image: "<caption>" Answer yes or no.'
    gold     = 'yes' if label == 1 else 'no'

CRITICAL COVERAGE NOTE: VSR images come from COCO train2017 AND val2017. If you
only hold COCO val2017 locally (the default COCO_VAL_IMAGES in configs/paths.py),
this importer keeps ONLY items whose image exists locally, and `--probe` reports
how many items per relation survive — so you can decide whether the val2017-only
subset is large enough (esp. for depth relations) before downloading anything.

We split the kept items into:
  * depth subset    : relations in DEPTH_RELATIONS_VSR (in front of / behind)
  * direction subset: left/right/above/below-style relations
  * other           : everything else (orientation, topological, proximity, ...)

Outputs (only when not --probe):
  data/vsr_depth.jsonl, data/vsr_direction.jsonl   (spatial_eval-compatible)

This module does no GPU work and opens no images for --probe (it only checks
filename existence), so it is safe to run any time once the jsonl is present.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import COCO_VAL_IMAGES, DATA_DIR, output_path  # noqa: E402
from src.vsr_parse import parse_caption  # noqa: E402

# VSR relation -> our category. Verified relation strings appear in the VSR
# paper's meta-categories; we map the ones we care about and bucket the rest.
DEPTH_RELATIONS_VSR = {"in front of", "behind"}
DIRECTION_RELATIONS_VSR = {
    "left of", "right of", "above", "below", "under", "over",
    "at the left side of", "at the right side of",
}


def relation_bucket(rel: str) -> str:
    r = rel.strip().lower()
    if r in DEPTH_RELATIONS_VSR:
        return "depth"
    if r in DIRECTION_RELATIONS_VSR:
        return "direction"
    return "other"


def caption_to_question(caption: str) -> str:
    cap = caption.strip()
    return f'Is this statement true about the image: "{cap}" Answer yes or no.'


def vsr_record_to_item(rec: dict) -> dict:
    """Convert a VSR jsonl record into a spatial_eval-compatible dict.
    Parses the caption into the two object nouns (obj_a/obj_b) the spatial
    teacher needs. VSR gives no bboxes, so bbox-oracle is N/A for VSR (its value
    is human gold on depth, not 2D geometry).
    """
    label = int(rec["label"])
    parsed = parse_caption(rec["caption"], rec["relation"])
    obj_a, obj_b = (parsed if parsed else (None, None))
    return {
        "image_id": Path(rec["image"]).stem,      # keep as zero-padded string id
        "file_name": rec["image"],
        "relation": rec["relation"],
        "obj_a": obj_a,
        "obj_b": obj_b,
        "parsed": parsed is not None,
        "bucket": relation_bucket(rec["relation"]),
        "caption": rec["caption"],
        "question": caption_to_question(rec["caption"]),
        "gold": "yes" if label == 1 else "no",
        "source": "vsr",
    }


def local_image_exists(file_name: str) -> bool:
    return (COCO_VAL_IMAGES / file_name).exists()


def iter_vsr_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def probe(jsonl_paths: List[Path]) -> dict:
    """Report coverage of local val2017 over VSR items, by relation + bucket.
    Opens no images; only checks filename existence."""
    total = 0
    local = 0
    rel_total = Counter()
    rel_local = Counter()
    bucket_local = Counter()
    bucket_local_yes = Counter()
    missing_example = None

    for p in jsonl_paths:
        for rec in iter_vsr_jsonl(p):
            total += 1
            rel = rec["relation"].strip().lower()
            rel_total[rel] += 1
            if local_image_exists(rec["image"]):
                local += 1
                rel_local[rel] += 1
                b = relation_bucket(rel)
                bucket_local[b] += 1
                if int(rec["label"]) == 1:
                    bucket_local_yes[b] += 1
            elif missing_example is None:
                missing_example = rec["image"]

    return {
        "total_items": total,
        "local_items": local,
        "coverage": local / max(total, 1),
        "bucket_local": dict(bucket_local),
        "bucket_local_yes": dict(bucket_local_yes),
        "depth_relations_local": {r: rel_local[r] for r in DEPTH_RELATIONS_VSR},
        "top_relations_local": dict(rel_local.most_common(15)),
        "missing_example": missing_example,
    }


def build(jsonl_paths: List[Path]) -> dict:
    kept = defaultdict(list)   # bucket -> list[item]
    n_total = 0
    n_local = 0
    for p in jsonl_paths:
        for rec in iter_vsr_jsonl(p):
            n_total += 1
            if not local_image_exists(rec["image"]):
                continue
            n_local += 1
            item = vsr_record_to_item(rec)
            kept[item["bucket"]].append(item)

    out_paths = {}
    for bucket, fname in [("depth", "vsr_depth.jsonl"),
                          ("direction", "vsr_direction.jsonl")]:
        out_p = output_path(fname) if False else (DATA_DIR / fname)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            for it in kept.get(bucket, []):
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        out_paths[bucket] = (str(out_p), len(kept.get(bucket, [])))

    return {
        "n_total": n_total,
        "n_local": n_local,
        "written": out_paths,
        "n_other_skipped": len(kept.get("other", [])),
    }


def _default_jsonl_paths() -> List[Path]:
    base = DATA_DIR / "vsr_raw"
    candidates = [
        base / "random" / "test.jsonl",
        base / "random" / "dev.jsonl",
        base / "random" / "train.jsonl",
        base / "zeroshot" / "test.jsonl",
        base / "all_vsr_validated_data.jsonl",
    ]
    return [p for p in candidates if p.exists()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="*", default=None,
                    help="VSR jsonl files; default = autodetect under data/vsr_raw/")
    ap.add_argument("--probe", action="store_true",
                    help="report local val2017 coverage; write nothing")
    ap.add_argument("--build", action="store_true",
                    help="write data/vsr_depth.jsonl + vsr_direction.jsonl")
    args = ap.parse_args()

    paths = [Path(p) for p in args.jsonl] if args.jsonl else _default_jsonl_paths()
    if not paths:
        print("No VSR jsonl found. Expected under data/vsr_raw/ "
              "(see docs/DATA.md). Nothing to do.")
        sys.exit(0)

    print(f"VSR jsonl files: {[str(p) for p in paths]}")
    if args.probe or not args.build:
        rep = probe(paths)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.build:
        rep = build(paths)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
