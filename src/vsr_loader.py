"""
Load VSR eval sets (data/vsr_depth.jsonl, data/vsr_direction.jsonl) into items
that eval_teacher_spatial.score_item_with_teacher can consume directly.

VSR items differ from the COCO spatial_eval items: they carry parsed
obj_a/obj_b nouns + a relation string + human gold, but NO bbox geometry
(so bbox-oracle is N/A for VSR — its value is human depth labels). This adapter
exposes the attribute names the scorer expects (.obj_a_cat, .obj_b_cat,
.relation, .asked_relation, .axis, .image_id, .file_name, .question, .gold),
resolving the image path into data/vsr_images (or local COCO val2017).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import COCO_VAL_IMAGES, DATA_DIR  # noqa: E402
from src.score_with_diffusion import normalize_depth_relation  # noqa: E402

VSR_IMAGES_DIR = DATA_DIR / "vsr_images"


@dataclass
class VSRItem:
    image_id: str
    file_name: str
    image_path: Path
    obj_a_cat: str
    obj_b_cat: str
    relation: str
    gold: str
    question: str
    bucket: str           # 'depth' | 'direction'

    # scorer-compat shims
    @property
    def asked_relation(self) -> str:
        return self.relation

    @property
    def axis(self) -> str:
        # depth relations have no 2D axis; direction items map onto h/v
        r = self.relation.lower()
        if normalize_depth_relation(r):
            return "depth"
        if r in ("above", "below", "over", "under", "beneath", "on", "on top of"):
            return "vertical"
        return "horizontal"


def _resolve_image(file_name: str) -> Path:
    """Prefer the downloaded VSR image; fall back to local COCO val2017."""
    p = VSR_IMAGES_DIR / file_name
    if p.exists():
        return p.resolve()
    return (COCO_VAL_IMAGES / file_name).resolve()


def load_vsr(bucket: str = "depth", require_image: bool = True,
             limit: Optional[int] = None) -> List[VSRItem]:
    """Load VSR items of a bucket ('depth' | 'direction').
    If require_image, skip items whose image isn't present anywhere locally."""
    path = DATA_DIR / f"vsr_{bucket}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python src/build_vsr.py --build"
        )
    items: List[VSRItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("parsed", False) or not r.get("obj_a") or not r.get("obj_b"):
                continue
            img = _resolve_image(r["file_name"])
            if require_image and not img.exists():
                continue
            items.append(VSRItem(
                image_id=str(r["image_id"]),
                file_name=r["file_name"],
                image_path=img,
                obj_a_cat=r["obj_a"],
                obj_b_cat=r["obj_b"],
                relation=r["relation"],
                gold=r["gold"],
                question=r["question"],
                bucket=r.get("bucket", bucket),
            ))
            if limit and len(items) >= limit:
                break
    return items


if __name__ == "__main__":
    for bucket in ("depth", "direction"):
        try:
            all_items = load_vsr(bucket, require_image=False)
            with_img = load_vsr(bucket, require_image=True)
            yes = sum(1 for x in with_img if x.gold == "yes")
            print(f"[{bucket}] parsed={len(all_items)}  image-present={len(with_img)}  "
                  f"(yes={yes}, no={len(with_img)-yes})")
            if with_img:
                x = with_img[0]
                print(f"   sample: {x.obj_a_cat!r} [{x.relation}] {x.obj_b_cat!r} "
                      f"gold={x.gold} axis={x.axis} img={x.image_path.name} exists={x.image_path.exists()}")
        except FileNotFoundError as e:
            print(f"[{bucket}] {e}")
