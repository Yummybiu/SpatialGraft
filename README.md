# SpatialGraft

**Training-free, inference-time grafting of a frozen spatial expert's
competence into a frozen multimodal LLM (MLLM)** — no weight updates, no human
boxes, single consumer GPU. First instantiated with Stable Diffusion as the
expert (**SpatialGraft-SD**) to correct MLLM depth/occlusion and directional
spatial-reasoning errors (in-front/behind, left/right, on/under).

The framework is teacher-agnostic: any frozen spatial expert (image-diffusion
cross-attention, a depth model, a detector) can be grafted through the same
interface, which is what makes the method a framework rather than a single
trick.

> Status: research code under active development. The CPU pipeline (dataset
> construction, scoring logic, analysis, tests) runs today; the GPU stages
> (MLLM baseline, diffusion signal extraction, attention grafting) are wired and
> gated behind `--gpu`, pending model weights.

## Quickstart (CPU only — no model weights required)

```bash
# 1. Build the controlled spatial-relation eval set from COCO instances.
python src/build_spatial_eval.py
#    -> data/spatial_eval.jsonl  (1070 items, yes=no balanced, 400 images)

# 2. Sanity: scoring logic + dataset internal consistency.
python src/score_with_diffusion.py
#    -> bbox-oracle 100% (isolates scoring logic from teacher quality)

# 3. Run the CPU test suite.
python -m pytest tests/ -q

# 4. Render bbox + verdict overview panels.
python src/visualize_teaser.py --overview --n_per_axis 3
#    -> outputs/teaser/*.png
```

## GPU stages (need a local MLLM + a diffusion model)

```bash
# MLLM baseline on the spatial set.
python src/eval_qwen_spatial.py --mode bf16 \
    --out qwen25vl_3b/spatial_eval_pred.jsonl

# Diffusion spatial-signal extraction (needs SD weights, see configs/paths.py).
python src/sd_spatial_signal.py --gpu

# MLLM x diffusion contingency analysis (image-clustered bootstrap CIs).
python src/analyze_2x2.py \
    --mllm outputs/qwen25vl_3b/spatial_eval_pred.jsonl \
    --sd   outputs/sd/spatial_eval_pred.jsonl \
    --tag  qwen3b_sd
```

## Repo layout

```
SpatialGraft/
├── configs/
│   └── paths.py              # path config + write-guard (override via env vars)
├── data/
│   └── spatial_eval.jsonl    # controlled COCO-derived spatial set (generated)
├── docs/
│   └── DATA.md               # how to obtain external datasets / weights
├── src/
│   ├── analyze_2x2.py        # MLLM x teacher contingency + clustered bootstrap
│   ├── build_spatial_eval.py # build the COCO-derived spatial set
│   ├── build_vsr.py          # import VSR into the eval schema (+ coverage probe)
│   ├── build_whatsup.py      # import What'sUp (2D control) — probe-first
│   ├── data_loader.py        # typed loader for the eval schema
│   ├── eval_qwen_spatial.py  # MLLM eval harness
│   ├── eval_teacher_spatial.py # run any SpatialTeacher over an eval set
│   ├── load_qwen.py          # Qwen2.5-VL loader (bf16 / int4)
│   ├── qwen_attn_probe.py    # text->visual attention extraction
│   ├── score_with_diffusion.py # CPU scorer (centroid / depth / bbox-oracle)
│   ├── sd_spatial_signal.py  # diffusion cross-attention + depth extractor
│   ├── graft_spatial.py      # injection: C1 attention-mix / C3 token-graft (+ hook stub)
│   └── teachers/             # SpatialTeacher interface, OracleBBox + SD teachers
└── tests/
    └── test_cpu_modules.py   # CPU-only test suite
```

## Configuring paths

External datasets and model weights live **outside** the repo. Point the code
at them via environment variables (or edit `configs/paths.py`):

```bash
export SPATIALGRAFT_READONLY_ROOT=/path/to/readonly/assets   # COCO, model weights
export SPATIALGRAFT_DATA_ROOT=/path/to/SpatialGraft           # this repo (writeable)
```

`configs/paths.py` refuses to write anywhere under the read-only root, so your
source datasets can never be modified by accident. See `docs/DATA.md` for what
to download (COCO val2017, VSR jsonl, a Stable Diffusion checkpoint).

## Environment

```text
python         3.10
torch          2.5.1 (cu121)
transformers   4.49.0
diffusers      0.30.3
accelerate     1.0.1
bitsandbytes   0.49.2
qwen-vl-utils
```

```bash
conda create -n spatialdiff python=3.10
conda activate spatialdiff
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.49.0" "diffusers==0.30.3" "accelerate==1.0.1" \
            "qwen-vl-utils" "bitsandbytes"
```

> Note (Windows + conda): if you create this env by cloning another env, the
> copied `pip.exe` may still target the parent env — always install with
> `<env>/python.exe -m pip ...`.

## Hard rules (every contributor must follow)

1. **External datasets/weights live OUTSIDE the repo and are read-only.** Point
   the project at your local COCO / model weights via `configs/paths.py` (or the
   `SPATIALGRAFT_DATA_ROOT` / `SPATIALGRAFT_READONLY_ROOT` env vars). The code
   never writes outside the project tree; `configs/paths.py` enforces this with
   `assert_writable_target()` — use `output_path(...)` for anything you write.
2. **Single consumer GPU, often shared.** Default to bf16 + a 3B MLLM; gate
   every GPU import behind `--gpu` so modules stay CPU-importable. Free each
   model between stages (load MLLM → dump → free → load diffusion → dump → free
   → CPU analysis) so the teacher and MLLM never co-reside in VRAM.
3. **On Windows + conda, don't use `pip.exe` in a cloned env.** It writes to the
   parent env. Use `<env>/python.exe -m pip` always.
4. **External-agent / second-hand citations are not citable.** Verify every
   arXiv ID and abstract via
   `curl https://export.arxiv.org/api/query?id_list=...` before relying on it.

## License

[MIT](LICENSE).
