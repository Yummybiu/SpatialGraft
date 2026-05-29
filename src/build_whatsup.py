"""
Import the What'sUp dataset into our spatial-eval schema (Tier-2, 2D control).

What'sUp (Kamath et al., arXiv 2310.19785) isolates basic 2D prepositions
(left/right, on/under) on controlled photo sets where only the spatial relation
varies while object identity is fixed. It has NO depth relations — which is the
point: it's our clean 2D control, and its lack of depth underscores that our
depth win can only be demonstrated on VSR.

  *** FORMAT NOT YET VERIFIED AGAINST THE OFFICIAL RELEASE ***
The exact on-disk layout (json keys, image folder structure) is not confirmed
here. `whatsup_record_to_item` below encodes a BEST GUESS of the schema from the
paper description. When you copy the data into data/whatsup/ (see docs/DATA.md),
FIRST run `--probe` to dump the real keys, then adjust the mapping. Do NOT trust
this importer's field names until --probe confirms.

Subsets (per the paper): "Controlled Images A" (on/under/left/right of a single
object pair) and "Controlled Images B", plus COCO/GQA spatial splits. We target
the controlled subsets first (cleanest).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

_PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from configs.paths import DATA_DIR  # noqa: E402

WHATSUP_DIR = DATA_DIR / "whatsup"

# 2D relations expected in What'sUp; depth deliberately absent.
WHATSUP_RELATIONS = {"left of", "right of", "on", "under", "above", "below"}


def probe_layout(root: Path) -> dict:
    """Walk data/whatsup/ and report what's actually there: top-level files,
    any json/jsonl, and a sample of keys from the first json found. This is the
    HONEST first step — see the real schema before mapping it.
    """
    if not root.exists():
        return {"exists": False, "hint": f"copy What'sUp into {root} (see docs/DATA.md)"}
    report: dict = {"exists": True, "top_level": [], "json_files": [], "sample_keys": None}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and p.suffix.lower() in (".json", ".jsonl"):
            report["json_files"].append(str(rel))
        if len(rel.parts) == 1:
            report["top_level"].append(str(rel))
    # peek the first json's structure
    for jf in report["json_files"]:
        fp = root / jf
        try:
            with open(fp, "r", encoding="utf-8") as f:
                head = f.read(4000)
            try:
                obj = json.loads(head)
                if isinstance(obj, list) and obj:
                    report["sample_keys"] = sorted(obj[0].keys()) if isinstance(obj[0], dict) else "list-of-nondict"
                elif isinstance(obj, dict):
                    report["sample_keys"] = sorted(obj.keys())
            except json.JSONDecodeError:
                # maybe jsonl
                first = head.splitlines()[0] if head.splitlines() else ""
                try:
                    report["sample_keys"] = sorted(json.loads(first).keys())
                except Exception:
                    report["sample_keys"] = "unparseable-head"
            report["sampled_from"] = jf
            break
        except Exception as e:  # noqa: BLE001
            report["peek_error"] = f"{jf}: {e}"
    return report


def whatsup_record_to_item(rec: dict) -> dict:
    """BEST-GUESS mapping — VERIFY with --probe before trusting field names.
    Assumes a record carries an image path/name, a relation, and either a
    boolean correctness or a correct-caption vs distractor structure.
    """
    # These keys are guesses; adjust after probe.
    file_name = rec.get("image") or rec.get("image_path") or rec.get("filename") or ""
    relation = (rec.get("relation") or rec.get("rel") or "").strip().lower()
    caption = rec.get("caption") or rec.get("sentence") or ""
    # If the dataset stores a correct/incorrect flag:
    label = rec.get("label", rec.get("answer"))
    gold = None
    if isinstance(label, (int, bool)):
        gold = "yes" if int(label) == 1 else "no"
    elif isinstance(label, str) and label.lower() in ("yes", "no", "true", "false"):
        gold = "yes" if label.lower() in ("yes", "true") else "no"
    return {
        "file_name": Path(file_name).name if file_name else "",
        "relation": relation,
        "caption": caption,
        "question": (f'Is this statement true about the image: "{caption}" Answer yes or no.'
                     if caption else ""),
        "gold": gold,
        "source": "whatsup",
        "_raw_keys": sorted(rec.keys()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="inspect data/whatsup/ layout + sample keys (do this first)")
    ap.add_argument("--root", default=str(WHATSUP_DIR))
    args = ap.parse_args()

    root = Path(args.root)
    rep = probe_layout(root)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep.get("exists") and rep.get("sample_keys") and isinstance(rep["sample_keys"], list):
        print("\nNEXT: update whatsup_record_to_item() to match the real keys above, "
              "then add a build() like build_vsr.build().")
