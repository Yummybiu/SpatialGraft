# SpatialGraft

[![tests](https://github.com/Yummybiu/SpatialGraft/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/SpatialGraft/actions/workflows/tests.yml)

SpatialGraft is a set of experiments on spatial reasoning in vision-language models. The [evaluation set](data/spatial_eval.jsonl) has 535 pairs of yes/no questions about objects in 400 COCO images. Each pair keeps the image and objects fixed and reverses the direction.

For example, in image `117425` the center of the cup is at x = 40.385 and the center of the cake is at x = 158.03.

```text
Is the cup to the right of the cake?  no
Is the cup to the left of the cake?   yes
```

There are 306 left/right pairs and 229 above/below pairs.

## Check the annotations

The box coordinates are in the JSONL file, so this runs on CPU without downloading COCO images or model weights. Use Python 3.10 or newer.

```bash
git clone https://github.com/Yummybiu/SpatialGraft.git
cd SpatialGraft
python -m pip install numpy pillow pytest
python src/score_with_diffusion.py
```

```text
self-check OK (incl. depth scoring)
bbox-oracle on 1070 items: acc=1.0000  (yes=1.0000, no=1.0000)
```

The [scorer](src/score_with_diffusion.py) recomputes each answer from the same box centers the [dataset builder](src/build_spatial_eval.py) used. All 1,070 labels should match. This command never runs a vision-language model.

## Working with models

See [data and checkpoints](docs/DATA.md) for the directory layout. To regenerate the questions, set `SPATIALGRAFT_READONLY_ROOT` to the directory containing `coco/` and run `python src/build_spatial_eval.py`.

The [spatial teachers](src/teachers/) provide signals for the experimental [attention interventions](src/graft_spatial.py). These experiments require separate checkpoints. To compare two prediction files, [analyze_2x2.py](src/analyze_2x2.py) tracks which answers changed and bootstraps by image so that questions about the same scene stay together.

Run `python -m pytest -q -rs tests` for the test suite. The skip summary lists any missing COCO files, VSR data or optional Diffusers dependencies.

## License and attribution

The [MIT license](LICENSE) covers the code. The questions are derived from the COCO Consortium’s [2017 validation annotations](https://cocodataset.org/#download) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The builder selects object pairs, computes box centers and generates directional questions and labels. See the [COCO terms](https://cocodataset.org/dataset/termsofuse.htm). Images and model weights are not included.
