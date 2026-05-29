"""
Project-wide path & constants.

Hard rules enforced here:
  - READONLY_ROOT holds external, read-only assets (COCO, model weights). It may
    be a directory shared with other projects, so any helper that writes will
    REFUSE if the target resolves under READONLY_ROOT.
  - All project outputs go under PROJ_ROOT.

Both roots are configurable via environment variables so the repo is portable:
  - SPATIALGRAFT_DATA_ROOT     -> PROJ_ROOT     (this repo; writeable)
  - SPATIALGRAFT_READONLY_ROOT -> READONLY_ROOT (external assets; read-only)
If unset, PROJ_ROOT defaults to the repo root (two levels up from this file).
"""

from __future__ import annotations

import os
from pathlib import Path

# ----- absolute roots --------------------------------------------------------

_DEFAULT_PROJ_ROOT = Path(__file__).resolve().parents[1]

PROJ_ROOT: Path = Path(
    os.environ.get("SPATIALGRAFT_DATA_ROOT", str(_DEFAULT_PROJ_ROOT))
).resolve()

# External read-only assets. Default to a sibling "assets" dir under the repo;
# override via SPATIALGRAFT_READONLY_ROOT to point at your local COCO/weights.
READONLY_ROOT: Path = Path(
    os.environ.get("SPATIALGRAFT_READONLY_ROOT", str(PROJ_ROOT / "assets_readonly"))
).resolve()

# ----- read-only assets (under READONLY_ROOT) -------------------------------

QWEN25_VL_3B_DIR: Path = (READONLY_ROOT / "Qwen").resolve()
LLAVA_15_7B_DIR: Path = (READONLY_ROOT / "llava-hfllava-1.5-7b-hf").resolve()

COCO_ROOT: Path = (READONLY_ROOT / "coco").resolve()
COCO_VAL_ANNOTATIONS: Path = (
    COCO_ROOT / "annotations" / "instances_val2017.json"
).resolve()
COCO_VAL_IMAGES: Path = (COCO_ROOT / "val2017").resolve()

MMSTAR_ROOT: Path = (READONLY_ROOT / "mmstar").resolve()

# ----- writeable project subdirs (under PROJ_ROOT) ---------------------------

DATA_DIR: Path = PROJ_ROOT / "data"
MODELS_DIR: Path = PROJ_ROOT / "models"
OUTPUTS_DIR: Path = PROJ_ROOT / "outputs"
SRC_DIR: Path = PROJ_ROOT / "src"
CONFIGS_DIR: Path = PROJ_ROOT / "configs"

SPATIAL_EVAL_JSONL: Path = DATA_DIR / "spatial_eval.jsonl"

# Diffusion model checkpoint (e.g. stable-diffusion-2-1-base). Place it under
# models/ or point at it directly.
SD21_BASE_DIR: Path = MODELS_DIR / "stable-diffusion-2-1-base"


def under_readonly(p: Path | str) -> bool:
    """True if path resolves under READONLY_ROOT."""
    p = Path(p).resolve()
    try:
        p.relative_to(READONLY_ROOT)
        return True
    except ValueError:
        return False


def assert_writable_target(p: Path | str) -> Path:
    """Refuse to write anywhere under READONLY_ROOT. Use before every write."""
    p = Path(p).resolve()
    if under_readonly(p):
        raise PermissionError(
            f"Refusing to write under READONLY_ROOT: {p}\n"
            f"READONLY_ROOT={READONLY_ROOT} holds external read-only assets. "
            f"All project outputs must go under PROJ_ROOT={PROJ_ROOT}."
        )
    return p


# ----- experiment naming -----------------------------------------------------

# When you save predictions/attention/etc., pass a `tag` so multiple runs
# don't collide. Convention: <model>_<eval>_<knob>_<seed>.
def output_path(*parts: str) -> Path:
    """Construct & guard a path under outputs/. Creates parent dirs."""
    out = OUTPUTS_DIR.joinpath(*parts)
    assert_writable_target(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


if __name__ == "__main__":
    # Quick sanity print + readability check.
    print("PROJ_ROOT     :", PROJ_ROOT, PROJ_ROOT.exists())
    print("READONLY_ROOT :", READONLY_ROOT, READONLY_ROOT.exists())
    print("QWEN dir      :", QWEN25_VL_3B_DIR, QWEN25_VL_3B_DIR.exists())
    print("LLAVA dir     :", LLAVA_15_7B_DIR, LLAVA_15_7B_DIR.exists())
    print("COCO ann      :", COCO_VAL_ANNOTATIONS, COCO_VAL_ANNOTATIONS.exists())
    print("COCO img dir  :", COCO_VAL_IMAGES, COCO_VAL_IMAGES.exists())
    print("MMSTAR        :", MMSTAR_ROOT, MMSTAR_ROOT.exists())
    print("spatial eval  :", SPATIAL_EVAL_JSONL, SPATIAL_EVAL_JSONL.exists())
    print("SD2.1 dir     :", SD21_BASE_DIR, SD21_BASE_DIR.exists())
    # safety self-test
    try:
        assert_writable_target(QWEN25_VL_3B_DIR / "test.txt")
        print("SAFETY FAILED: should have refused")
    except PermissionError as e:
        print("safety OK:", str(e).splitlines()[0])
