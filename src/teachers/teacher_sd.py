"""
SpatialGraft teacher backed by a frozen Stable Diffusion model.

SpatialGraft-SD: one frozen image generator provides BOTH
  - per-noun LOCALIZATION (from cross-attention to the noun token), and
  - relative DEPTH (a Marigold-style single-backbone depth readout),
which is the "unity" story (D1, locked): no detector + depth-model + segmenter
stack, all training-free, single consumer GPU.

This module is GPU-only at RUN time but CPU-IMPORTABLE: the heavy model is
lazily loaded on first `localize(...)`, and all imports of torch/diffusers are
deferred inside methods. So `from src.teachers.teacher_sd import SDTeacher`
works on a machine with no GPU / no weights (for wiring, typing, tests), and
only touches the GPU when you actually call it.

Localization reuses src/sd_spatial_signal.py (already written + CPU-self-checked
for its pure-logic parts). Depth is a separate readout; until the exact
Marigold/DIFT depth head is wired, `provides_depth` reflects whether a depth
backend was successfully attached, and `localize` degrades to localization-only
rather than fabricating depth.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from src.teachers.base import SpatialTeacher, TeacherOutput  # noqa: E402


class SDTeacher(SpatialTeacher):
    """Stable-Diffusion spatial teacher. Lazy GPU load.

    Args:
      model_dir: diffusers SD checkpoint dir. Defaults to configs.paths.SD21_BASE_DIR.
      grid_hw: common grid all maps are resampled to (matches MLLM visual grid).
      timestep: single-step denoising t for cross-attn extraction.
      sd_resolution: square resolution fed to the VAE.
      depth_backend: 'none' | 'marigold' | 'dift'  (depth readout; 'none' until wired).
      device: cuda device string.
    """

    name = "sd"

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        grid_hw: Tuple[int, int] = (24, 24),
        timestep: int = 200,
        sd_resolution: int = 384,
        depth_backend: str = "none",
        device: str = "cuda:0",
        dtype: str = "fp16",
    ):
        if model_dir is None:
            from configs.paths import SD21_BASE_DIR
            model_dir = SD21_BASE_DIR
        self.model_dir = Path(model_dir)
        self.grid_hw = grid_hw
        self.timestep = timestep
        self.sd_resolution = sd_resolution
        self.depth_backend = depth_backend
        self.device = device
        self.dtype = dtype
        self._bundle = None          # lazy SD pipe (from sd_spatial_signal.load_sd)
        self._depth = None           # lazy depth backend
        # provides_depth becomes true only after a depth backend actually loads
        self.provides_depth = False

    # ----- lazy loading (GPU) -----

    def _ensure_loaded(self):
        if self._bundle is not None:
            return
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"SD weights not found at {self.model_dir}. See docs/DATA.md."
            )
        from src.sd_spatial_signal import load_sd
        self._bundle = load_sd(self.model_dir, device=self.device, dtype=self.dtype)
        if self.depth_backend != "none":
            self._attach_depth_backend()

    def _attach_depth_backend(self):
        """Attach a depth readout. Marigold/DIFT wiring is GPU-time work; until
        implemented we keep provides_depth False (honest: no fabricated depth)."""
        # Placeholder for the locked D1 plan (Marigold-from-SD or DIFT probe).
        # Intentionally not faked — see docs/method_redesign_v2.md D1.
        self._depth = None
        self.provides_depth = False

    # ----- interface -----

    def localize(self, image, object_names: List[str], **kwargs) -> TeacherOutput:
        """Return per-noun localization maps (+ depth if a backend is attached).
        `image` is a PIL.Image (or path). Requires exactly the nouns present in
        the spatial question; for a two-object relation pass [obj_a, obj_b].
        """
        if len(object_names) < 2:
            raise ValueError("SDTeacher.localize expects >=2 object names")
        self._ensure_loaded()

        from PIL import Image as _Image
        if not hasattr(image, "convert"):
            image = _Image.open(image)

        from src.sd_spatial_signal import extract_saliency_for_pair
        # extractor currently handles a pair; use the first two nouns (the
        # spatial relation is always between two objects in our eval sets).
        obj_a, obj_b = object_names[0], object_names[1]
        maps = extract_saliency_for_pair(
            self._bundle, image, obj_a, obj_b,
            sd_resolution=self.sd_resolution,
            timestep=self.timestep,
            aggregate_grid_hw=self.grid_hw,
        )
        localization = dict(maps.per_noun)

        depth_map = None
        if self.provides_depth and self._depth is not None:
            depth_map = self._read_depth(image)

        return TeacherOutput(
            localization=localization,
            grid_hw=self.grid_hw,
            depth=depth_map,
            meta={"teacher": self.name, "timestep": self.timestep,
                  "depth_backend": self.depth_backend},
        )

    def _read_depth(self, image) -> np.ndarray:
        raise NotImplementedError("depth backend not wired yet (D1: Marigold/DIFT)")

    def free(self):
        if self._bundle is not None:
            self._bundle.free()
            self._bundle = None
        self._depth = None


# ----- self-check (CPU; no model load) --------------------------------------


def _self_check():
    # Construct without touching GPU / weights.
    t = SDTeacher(model_dir=Path("/nonexistent/sd"), grid_hw=(16, 16))
    assert isinstance(t, SpatialTeacher)
    assert t.name == "sd"
    assert t.provides_depth is False
    # localize must lazily fail clearly when weights are missing (not import-time).
    try:
        t.localize(object_names=["cup", "cake"], image="/nonexistent.jpg")
        raise AssertionError("expected FileNotFoundError for missing weights")
    except FileNotFoundError:
        pass
    except ValueError:
        raise AssertionError("should not ValueError with 2 names")
    # too-few names is a ValueError before any load
    try:
        t.localize(object_names=["cup"], image="x")
        raise AssertionError("expected ValueError for <2 names")
    except ValueError:
        pass
    print("teacher_sd self-check OK (CPU-importable, lazy GPU, honest no-depth)")


if __name__ == "__main__":
    _self_check()
