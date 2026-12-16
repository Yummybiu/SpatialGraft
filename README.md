# SpatialGraft

[![tests](https://github.com/Yummybiu/SpatialGraft/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/SpatialGraft/actions/workflows/tests.yml) · [Dataset](docs/DATA.md) · [Scoring code](src/score_with_diffusion.py) · [Tests](tests/)

**Can a vision-language model tell which object is on the left?** SpatialGraft builds paired spatial questions from object annotations and checks the answers against bounding-box geometry. It also contains experimental code for comparing a vision-language model with a frozen spatial expert.

## Try one example

The first record places a cup at x = 40.39 and a cake at x = 158.03, measured at the centers of their boxes. “Is the cup to the right of the cake?” should return **no**. The same rule generates and checks the labels below.

| Axis | Yes | No | Total |
|---|---:|---:|---:|
| Left / right | 306 | 306 | 612 |
| Above / below | 229 | 229 | 458 |
| **Total** | **535** | **535** | **1,070** |

The [paired questions](data/spatial_eval.jsonl) cover 400 images from COCO val2017. Comparing labels to box centers produces 1,070 agreements by construction. This checks the dataset and scorer only. Model accuracy and the effect of attention injection remain unverified.

## Run locally

Use Python 3.10 or later. The geometry check runs on CPU without image files or model weights.

```bash
git clone https://github.com/Yummybiu/SpatialGraft.git
cd SpatialGraft
python -m pip install numpy pillow pytest
python src/score_with_diffusion.py
python -m pytest -q -rs tests
```

Tests that require the COCO images, the optional VSR split or the Diffusers attention module skip when these resources are absent.

## Explore the implementation

| Step | Files |
|---|---|
| Build pairs from annotations | [COCO builder](src/build_spatial_eval.py) · [VSR parser](src/vsr_parse.py) |
| Convert model signals into spatial relations | [Scoring rules](src/score_with_diffusion.py) · [Spatial teachers](src/teachers/) |
| Compare two sets of predictions | [Paired outcomes and image-clustered bootstrap](src/analyze_2x2.py) |
| Explore attention interventions | [Attention mixing and token construction](src/graft_spatial.py) · [Unit tests](tests/test_cpu_modules.py) |

To rebuild the pairs, follow the [data setup instructions](docs/DATA.md), set `SPATIALGRAFT_READONLY_ROOT` to the external asset directory and run `python src/build_spatial_eval.py`. Experimental GPU modules require separate checkpoints.

## Code and data

The code is released under [MIT](LICENSE). The evaluation file is adapted from COCO Consortium’s 2017 validation annotations, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The builder selects object pairs, calculates centers and creates new yes/no questions. See [COCO terms](https://cocodataset.org/dataset/termsofuse.htm). Images and model weights are excluded.
