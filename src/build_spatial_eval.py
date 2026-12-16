"""
Build a small, controlled spatial-relation evaluation set from COCO instances.

For each image we look at pairs of objects (distinct categories) and emit
binary yes/no questions about their relative spatial position
(left/right/above/below), with gold answers derived from bbox centers.

Quality filters keep the set unambiguous:
  - both objects reasonably large (area >= MIN_AREA)
  - the relevant axis gap is clearly dominant (avoids ambiguous diagonal cases)
  - one instance per category per image (avoids "which dog?" ambiguity)

Read-only w.r.t. the COCO source dir. All output goes under THIS project.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


def load_instances(ann_path):
    with open(ann_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    img_id_to_file = {im["id"]: im["file_name"] for im in data["images"]}
    img_id_to_wh = {im["id"]: (im["width"], im["height"]) for im in data["images"]}
    anns_by_img = defaultdict(list)
    for a in data["annotations"]:
        if a.get("iscrowd", 0) == 1:
            continue
        anns_by_img[a["image_id"]].append(a)
    return cat_id_to_name, img_id_to_file, img_id_to_wh, anns_by_img


def center(bbox):
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def build_questions(
    ann_path,
    out_path,
    n_images=400,
    min_area=2000.0,
    gap_ratio=0.15,
    seed=0,
):
    random.seed(seed)
    cat_name, img_file, img_wh, anns_by_img = load_instances(ann_path)

    records = []
    img_ids = list(anns_by_img.keys())
    random.shuffle(img_ids)

    for img_id in img_ids:
        if len({r["image_id"] for r in records}) >= n_images:
            break
        anns = [a for a in anns_by_img[img_id] if a["area"] >= min_area]
        # keep categories that appear exactly once (unambiguous reference)
        cat_counts = defaultdict(int)
        for a in anns:
            cat_counts[a["category_id"]] += 1
        unique = [a for a in anns if cat_counts[a["category_id"]] == 1]
        if len(unique) < 2:
            continue

        W, H = img_wh[img_id]
        # try a few random pairs from this image
        random.shuffle(unique)
        emitted_for_img = 0
        for i in range(len(unique)):
            if emitted_for_img >= 2:
                break
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                (ax, ay), (bx, by) = center(a["bbox"]), center(b["bbox"])
                dx, dy = ax - bx, ay - by
                # decide a clear axis: horizontal if |dx| dominates and gap big enough
                horiz_clear = abs(dx) > abs(dy) and abs(dx) > gap_ratio * W
                vert_clear = abs(dy) > abs(dx) and abs(dy) > gap_ratio * H
                if not (horiz_clear or vert_clear):
                    continue
                na, nb = cat_name[a["category_id"]], cat_name[b["category_id"]]
                if na == nb:
                    continue

                if horiz_clear:
                    true_rel = "left" if dx < 0 else "right"
                    rels = ["left", "right"]
                else:
                    true_rel = "above" if dy < 0 else "below"
                    rels = ["above", "below"]

                # emit one TRUE and one FALSE question for balance, randomly ordered
                for asked_rel in rels:
                    gold = "yes" if asked_rel == true_rel else "no"
                    question = (
                        f"Is the {na} to the {asked_rel} of the {nb}? "
                        f"Answer yes or no."
                        if asked_rel in ("left", "right")
                        else f"Is the {na} {asked_rel} the {nb}? Answer yes or no."
                    )
                    records.append(
                        {
                            "image_id": img_id,
                            "file_name": img_file[img_id],
                            "obj_a": {"cat": na, "bbox": a["bbox"], "center": [ax, ay]},
                            "obj_b": {"cat": nb, "bbox": b["bbox"], "center": [bx, by]},
                            "axis": "horizontal" if horiz_clear else "vertical",
                            "asked_relation": asked_rel,
                            "true_relation": true_rel,
                            "question": question,
                            "gold": gold,
                        }
                    )
                emitted_for_img += 1
                break  # one pair per (i) is enough

    # balance yes/no globally
    yes = [r for r in records if r["gold"] == "yes"]
    no = [r for r in records if r["gold"] == "no"]
    k = min(len(yes), len(no))
    random.shuffle(yes)
    random.shuffle(no)
    balanced = yes[:k] + no[:k]
    random.shuffle(balanced)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_img = len({r["image_id"] for r in balanced})
    print(f"wrote {len(balanced)} questions over {n_img} images -> {out_path}")
    print(f"  yes={sum(1 for r in balanced if r['gold']=='yes')} "
          f"no={sum(1 for r in balanced if r['gold']=='no')}")
    by_axis = defaultdict(int)
    for r in balanced:
        by_axis[r["axis"]] += 1
    print(f"  by axis: {dict(by_axis)}")


if __name__ == "__main__":
    from configs.paths import COCO_VAL_ANNOTATIONS

    p = argparse.ArgumentParser(description="Build paired direction questions from COCO bounding boxes.")
    p.add_argument(
        "--coco_ann",
        default=str(COCO_VAL_ANNOTATIONS),
        help="COCO instances JSON. Defaults to the validation annotations under SPATIALGRAFT_READONLY_ROOT.",
    )
    p.add_argument("--out", default="data/spatial_eval.jsonl",
                    help="Write the question pairs to this JSONL file (default %(default)s).")
    p.add_argument("--n_images", type=int, default=400,
                    help="Stop after collecting questions for this many images (default 400).")
    p.add_argument("--min_area", type=float, default=2000.0,
                    help="Minimum COCO annotation area in square pixels (default 2000).")
    p.add_argument("--gap_ratio", type=float, default=0.15,
                    help="Require centers to differ by more than this fraction of image width or height (default 0.15).")
    p.add_argument("--seed", type=int, default=0,
                    help="Random seed for sampling (default 0).")
    args = p.parse_args()
    build_questions(
        args.coco_ann,
        args.out,
        n_images=args.n_images,
        min_area=args.min_area,
        gap_ratio=args.gap_ratio,
        seed=args.seed,
    )
