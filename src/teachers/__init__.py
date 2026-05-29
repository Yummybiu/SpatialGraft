"""SpatialGraft teacher implementations.

Stable, dependency-free teachers live here now:
  - OracleBBoxTeacher: ground-truth bbox -> localization (+ optional depth proxy)

GPU-gated real teachers land later (kept out of __init__ imports so this
package stays importable on CPU with no heavy deps):
  - teacher_sd.py        (Stable Diffusion cross-attention + Marigold/DIFT depth)
  - teacher_depth.py     (Depth Anything, ablation upper bound)
  - teacher_detector.py  (GroundingDINO/OWLv2, ablation)
"""
from .base import SpatialTeacher, TeacherOutput, OracleBBoxTeacher

__all__ = ["SpatialTeacher", "TeacherOutput", "OracleBBoxTeacher"]
