"""
SpatialGraft teacher interface.

A "spatial teacher" is any FROZEN model that, given an image and the names of
the objects in a spatial question, produces:
  - a per-object LOCALIZATION map (where each named object is), and
  - optionally a DEPTH map (relative depth per pixel/cell).

The whole SpatialGraft framework is: take a teacher's spatial competence and
graft it into a frozen MLLM at inference time. Different teachers (Stable
Diffusion cross-attention, Marigold/DIFT depth, a detector) all implement this
same interface, which is exactly what lets the paper's teacher-ablation table
exist (the framework is teacher-agnostic).

This module is the ABSTRACT interface + a dependency-free reference teacher
(`OracleBBoxTeacher`) that turns ground-truth COCO bboxes into localization
maps and a synthetic depth proxy. The oracle teacher needs no GPU and no model
weights, so it lets us build & unit-test the entire downstream pipeline
(scoring, grafting target construction, 2x2 analysis) before any real teacher
exists. Real teachers (teacher_sd.py, teacher_depth.py, teacher_detector.py)
land later and are GPU-gated.

Coordinate convention (shared with score_with_diffusion.py):
    x increases LEFT->RIGHT, y increases TOP->BOTTOM.
Depth convention:
    LARGER depth value == FARTHER from camera. So "A in front of B" <=> depth(A) < depth(B).
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))


@dataclass
class TeacherOutput:
    """All maps are 2-D arrays in a common grid (gh, gw). Localization maps are
    non-negative saliency in [0,1] after normalisation. Depth map (if present)
    is relative, larger = farther.
    """
    localization: Dict[str, np.ndarray]      # object-name -> (gh, gw) saliency
    grid_hw: Tuple[int, int]
    depth: Optional[np.ndarray] = None       # (gh, gw) relative depth or None
    meta: dict = field(default_factory=dict)

    def has_depth(self) -> bool:
        return self.depth is not None


class SpatialTeacher(ABC):
    """Frozen spatial expert. Stateless w.r.t. the MLLM."""

    #: human-readable id used in result tables / ablations
    name: str = "abstract"

    #: whether this teacher can produce a depth map
    provides_depth: bool = False

    @abstractmethod
    def localize(
        self,
        image,                       # PIL.Image or path-like; oracle ignores it
        object_names: List[str],
        **kwargs,
    ) -> TeacherOutput:
        """Return localization (and optional depth) for the named objects."""
        raise NotImplementedError

    def __repr__(self):
        return f"<SpatialTeacher name={self.name!r} depth={self.provides_depth}>"


# ----- reference teacher: ground-truth bbox oracle (no GPU, no weights) ------


def _gaussian_blob(gh: int, gw: int, cx: float, cy: float,
                   sx: float, sy: float) -> np.ndarray:
    """A normalised 2-D Gaussian blob centered at (cx, cy) in grid coords."""
    ys, xs = np.indices((gh, gw)).astype(np.float64)
    sx = max(sx, 0.5)
    sy = max(sy, 0.5)
    g = np.exp(-(((xs - cx) ** 2) / (2 * sx * sx) + ((ys - cy) ** 2) / (2 * sy * sy)))
    m = g.max()
    return (g / m).astype(np.float32) if m > 0 else g.astype(np.float32)


@dataclass
class _OracleObject:
    bbox_xywh: List[float]      # COCO pixel coords
    image_wh: Tuple[int, int]   # (W, H) pixels


class OracleBBoxTeacher(SpatialTeacher):
    """Turns ground-truth bboxes into localization maps. A perfect-localization
    upper bound: isolates the downstream logic from real-teacher noise.

    Optionally fabricates a depth proxy from a per-object depth dict (so we can
    unit-test depth scoring deterministically). If no depth dict is given,
    `provides_depth` is False.
    """

    name = "oracle_bbox"

    def __init__(self, grid_hw: Tuple[int, int] = (24, 24),
                 object_depths: Optional[Dict[str, float]] = None):
        self.grid_hw = grid_hw
        self.object_depths = object_depths
        self.provides_depth = object_depths is not None
        # registry of object -> (bbox, image_wh), populated per item by caller
        self._registry: Dict[str, _OracleObject] = {}

    def register(self, name: str, bbox_xywh: List[float], image_wh: Tuple[int, int]):
        self._registry[name] = _OracleObject(bbox_xywh=bbox_xywh, image_wh=image_wh)

    def localize(self, image, object_names: List[str], **kwargs) -> TeacherOutput:
        gh, gw = self.grid_hw
        loc: Dict[str, np.ndarray] = {}
        depth_map = None
        if self.provides_depth:
            depth_map = np.full((gh, gw), np.nan, dtype=np.float32)

        for nm in object_names:
            if nm not in self._registry:
                # unknown object -> empty map (mirrors a real teacher missing a noun)
                loc[nm] = np.zeros((gh, gw), dtype=np.float32)
                continue
            obj = self._registry[nm]
            W, H = obj.image_wh
            x, y, w, h = obj.bbox_xywh
            cx = (x + w / 2.0) / W * (gw - 1)
            cy = (y + h / 2.0) / H * (gh - 1)
            sx = max(w / W * gw / 4.0, 0.8)
            sy = max(h / H * gh / 4.0, 0.8)
            blob = _gaussian_blob(gh, gw, cx, cy, sx, sy)
            loc[nm] = blob
            if self.provides_depth and nm in self.object_depths:
                # paint this object's depth into its blob footprint
                mask = blob > 0.5
                depth_map[mask] = self.object_depths[nm]

        return TeacherOutput(localization=loc, grid_hw=(gh, gw),
                             depth=depth_map, meta={"teacher": self.name})


# ----- self-check ------------------------------------------------------------


def _self_check():
    t = OracleBBoxTeacher(grid_hw=(24, 24))
    t.register("cup", [0, 100, 80, 120], (640, 480))      # left side
    t.register("cake", [400, 100, 90, 120], (640, 480))   # right side
    out = t.localize(None, ["cup", "cake"])
    assert out.grid_hw == (24, 24)
    assert set(out.localization) == {"cup", "cake"}
    # cup blob should peak left of cake blob
    cup_cx = np.unravel_index(out.localization["cup"].argmax(), (24, 24))[1]
    cake_cx = np.unravel_index(out.localization["cake"].argmax(), (24, 24))[1]
    assert cup_cx < cake_cx, (cup_cx, cake_cx)
    assert not out.has_depth()

    # with depth
    td = OracleBBoxTeacher(grid_hw=(16, 16),
                           object_depths={"bear": 1.0, "person": 3.0})
    td.register("bear", [200, 200, 100, 100], (640, 480))
    td.register("person", [210, 190, 120, 200], (640, 480))
    out2 = td.localize(None, ["bear", "person"])
    assert out2.has_depth()
    # depth map has some non-nan cells
    assert np.isfinite(out2.depth).any()
    # unknown object -> empty map
    out3 = t.localize(None, ["unicorn"])
    assert out3.localization["unicorn"].sum() == 0.0
    print("teachers self-check OK")


if __name__ == "__main__":
    _self_check()
