# Data & weights

The repository contains a derived question set only. The original datasets and model weights are external. Download
them yourself and point the code at them via `configs/paths.py` or the env vars
`SPATIALGRAFT_READONLY_ROOT` (read-only assets) and `SPATIALGRAFT_DATA_ROOT`
(this repo).

## COCO val2017 (required for the built-in spatial set)

- Images: `http://images.cocodataset.org/zips/val2017.zip`
- Annotations: `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`
- Expected layout under `READONLY_ROOT`:
  ```
  coco/
  ├── annotations/instances_val2017.json
  └── val2017/000000000139.jpg ...
  ```
- Then: `python src/build_spatial_eval.py` regenerates `data/spatial_eval.jsonl`.

## VSR — Visual Spatial Reasoning (primary spatial benchmark)

- Repo: `cambridgeltl/visual-spatial-reasoning`
- HuggingFace: `cambridgeltl/vsr_random`, `cambridgeltl/vsr_zeroshot`
- Put the jsonl splits under the repo at:
  ```
  data/vsr_raw/random/{train,dev,test}.jsonl
  data/vsr_raw/zeroshot/{train,dev,test}.jsonl
  ```
- VSR jsonl line format:
  ```json
  {"image": "000000050403.jpg",
   "image_link": "http://images.cocodataset.org/train2017/000000050403.jpg",
   "caption": "The teddy bear is in front of the person.",
   "label": 1, "relation": "in front of"}
  ```
  `label` 1 = True (gold "yes"), 0 = False (gold "no").
- VSR images span COCO **train2017 and val2017**. If you only have val2017,
  run the coverage probe first (opens no images):
  ```
  python src/build_vsr.py --probe
  ```
  It reports how many items per relation are covered locally. If depth-relation
  coverage is sufficient, build the subsets:
  ```
  python src/build_vsr.py --build
  # -> data/vsr_depth.jsonl, data/vsr_direction.jsonl
  ```
  Otherwise also fetch the VSR image bundle (linked from the VSR repo) or the
  needed COCO train2017 images.

## What'sUp (2D control benchmark)

- Repo: the "What's Up with Vision-Language Models?" release (arXiv 2310.19785).
- Put it under `data/whatsup/`, then inspect the on-disk layout:
  ```
  python src/build_whatsup.py --probe
  ```
  and adjust `whatsup_record_to_item()` to the reported keys.

## Stable Diffusion checkpoint (for the diffusion teacher)

- e.g. `stabilityai/stable-diffusion-2-1-base` (~2.5 GB).
- Place the diffusers model folder at `models/stable-diffusion-2-1-base/`
  (or update `SD21_BASE_DIR` in `configs/paths.py`).
- Layout: `model_index.json`, `unet/`, `vae/`, `text_encoder/`, `tokenizer/`,
  `scheduler/`.

## MLLM weights

- Qwen2.5-VL-3B-Instruct (default) under `READONLY_ROOT/Qwen/`, or
  LLaVA-1.5-7B. See `configs/paths.py` for the expected directory names.


## Attribution for spatial_eval.jsonl

Source: [COCO Consortium, 2017 validation instance annotations](https://cocodataset.org/#download), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [terms](https://cocodataset.org/dataset/termsofuse.htm). Changes include object-pair selection, bounding-box centers and generated directional questions with balanced binary labels. Source image files are not included.
