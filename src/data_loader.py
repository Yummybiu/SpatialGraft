"""
Data loader for the spatial-eval pilot set.

Reads `data/spatial_eval.jsonl` and resolves image paths into the read-only
COCO val2017 directory. Pure CPU, no torch dependency.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

# Make `configs/` importable when this file is run as a script.
_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import (  # noqa: E402
    COCO_VAL_IMAGES,
    SPATIAL_EVAL_JSONL,
    under_readonly,
)


@dataclass
class SpatialItem:
    image_id: int
    file_name: str
    image_path: Path
    obj_a_cat: str
    obj_b_cat: str
    obj_a_bbox: List[float]   # COCO xywh
    obj_b_bbox: List[float]   # COCO xywh
    obj_a_center: List[float]
    obj_b_center: List[float]
    axis: str                 # 'horizontal' | 'vertical'
    asked_relation: str       # 'left'|'right'|'above'|'below'
    true_relation: str        # ground-truth side, axis-consistent
    question: str
    gold: str                 # 'yes' | 'no'

    @property
    def axis_pair(self) -> tuple[str, str]:
        """Both sides on the asked axis, e.g. ('left','right')."""
        if self.axis == "horizontal":
            return ("left", "right")
        return ("above", "below")


def _to_item(rec: dict) -> SpatialItem:
    image_path = (COCO_VAL_IMAGES / rec["file_name"]).resolve()
    # Defense in depth: image must live under read-only COCO dir.
    assert under_readonly(image_path), f"image not under READONLY_ROOT: {image_path}"
    return SpatialItem(
        image_id=rec["image_id"],
        file_name=rec["file_name"],
        image_path=image_path,
        obj_a_cat=rec["obj_a"]["cat"],
        obj_b_cat=rec["obj_b"]["cat"],
        obj_a_bbox=rec["obj_a"]["bbox"],
        obj_b_bbox=rec["obj_b"]["bbox"],
        obj_a_center=rec["obj_a"]["center"],
        obj_b_center=rec["obj_b"]["center"],
        axis=rec["axis"],
        asked_relation=rec["asked_relation"],
        true_relation=rec["true_relation"],
        question=rec["question"],
        gold=rec["gold"],
    )


def load_spatial_eval(
    path: Path = SPATIAL_EVAL_JSONL,
    limit: Optional[int] = None,
) -> List[SpatialItem]:
    items: List[SpatialItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(_to_item(json.loads(line)))
            if limit is not None and len(items) >= limit:
                break
    return items


def iter_spatial_eval(path: Path = SPATIAL_EVAL_JSONL) -> Iterator[SpatialItem]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield _to_item(json.loads(line))


if __name__ == "__main__":
    items = load_spatial_eval()
    print(f"loaded {len(items)} items")
    print(f"  yes={sum(1 for x in items if x.gold == 'yes')}  "
          f"no={sum(1 for x in items if x.gold == 'no')}")
    print(f"  horizontal={sum(1 for x in items if x.axis == 'horizontal')}  "
          f"vertical={sum(1 for x in items if x.axis == 'vertical')}")
    n_imgs = len({x.image_id for x in items})
    print(f"  unique images: {n_imgs}")
    missing = [x for x in items if not x.image_path.exists()][:5]
    if missing:
        print(f"WARN: {len(missing)} items have missing image paths, e.g. {missing[0].image_path}")
    else:
        print("all image paths resolve OK")
    print("first item:", items[0])
