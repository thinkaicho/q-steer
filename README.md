# Q-Steer · AAAI 2027

Official implementation of **Q-Steer: Query-Side Target-Evidence-Guided Embedding Reorientation for Vision-Language Test-Time Adaptation**  

Q-Steer adjusts each image embedding at test time while keeping both encoders and the text classifier fixed. It builds visual prototypes from confident predictions and uses an image-conditioned prompt posterior to steer each query toward the relevant text anchors.

<p align="center">
  <img src="images/q-steer.png" width="660" alt="Q-Steer combines prototype-to-anchor displacements for each query and applies either a Euclidean or a tangent update on the CLIP unit sphere.">
</p>

## Main results

Mean top-1 accuracy (%) across 11 datasets with ViT-B/16 and 16 generic prompts (G16), from Table 3.

| Method | Batch | Online |
|---|---:|---:|
| CLIP zero-shot | 65.1 | 65.2 |
| Q-Steer (Tangent) | 70.2 | **71.4** |
| Q-Steer (Euclidean) | **70.3** | **71.4** |
| Q-Steer on ORION (Tangent) | **70.3** | **71.4** |
| Q-Steer on ORION (Euclidean) | **70.3** | 71.3 |

## Installation

Install Git and Conda, then run all commands from the repository root. The commands below use Python 3.10 and CUDA 11.8.

```bash
conda create -n qsteer python=3.10 -y
conda activate qsteer
python -m pip install --upgrade pip "setuptools>=77,<81" "packaging>=24.2" wheel
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation -r requirements.txt
```

Follow [StatA’s dataset guide](https://github.com/MaxZanella/StatA/blob/main/DATASETS.md) and keep the fixed test splits.

## Batch adaptation

Cache the FGVC-Aircraft features once, then evaluate zero-shot CLIP and both Q-Steer updates on 1,000 independent tasks. Each task draws 1–4 classes and uses up to 64 images.

```bash
export DATA_ROOT=/path/to/datasets
python -m qsteer prepare --data-root "$DATA_ROOT" --datasets fgvc --families G16 --workers 0
python -m qsteer evaluate --datasets fgvc --protocol batch --scenarios b64_vlow --resume
```

## Online adaptation

Reuse the same features for 100 low-correlation streams (γ = 0.1). Memory persists across batches of 128 images and resets at the start of each stream.

```bash
python -m qsteer evaluate --datasets fgvc --protocol online --scenarios low --resume
```

## Evaluation across 11 datasets

Run all seven batch and four online scenarios with G16. Sampling follows [StatA](https://github.com/MaxZanella/StatA).

```bash
python -m qsteer prepare --data-root "$DATA_ROOT" --datasets all --families G16 --workers 0
python -m qsteer evaluate --datasets all --families G16 --protocol both --resume
python -m qsteer summarize
```

Read the averages in `results/protocol_means.csv` where `complete=True`. For the prompt comparison in Table 4, use `--families all` in both `prepare` and `evaluate`.

<details>
<summary><strong>Q-Steer on ORION</strong></summary>

Train one text encoder per dataset using three generic prompts. Keep that checkpoint fixed across evaluation prompt families.

```bash
python -m qsteer train-orion --data-root "$DATA_ROOT" --datasets all --resume
python -m qsteer prepare --data-root "$DATA_ROOT" --datasets all --families G16 --encoder orion --workers 0
python -m qsteer evaluate --datasets all --families G16 --encoder orion --protocol both --resume
python -m qsteer summarize
```

</details>

## Citation

```bibtex
@inproceedings{cho2027qsteer,
  title     = {{Q-Steer}: Query-Side Target-Evidence-Guided Embedding Reorientation for Vision-Language Test-Time Adaptation},
  author    = {Cho, Jungchan and Jung, Ilchae},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

We thank the authors of [CLIP](https://github.com/openai/CLIP), [StatA](https://github.com/MaxZanella/StatA), [CoOp](https://github.com/KaiyangZhou/CoOp), and [ORION](https://github.com/omchakrabarty/ORION).

[AGPL-3.0](LICENSE) · [Attribution](NOTICE)
