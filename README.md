# sensoraug: can a robot undo its camera's blur and darkness without labels?

[![CI](https://github.com/HessamKaveh/simclr-contrastive-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/HessamKaveh/simclr-contrastive-learning/actions/workflows/ci.yml) ![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24465874.svg)](https://doi.org/10.5281/zenodo.24465874)

A robot camera blurs when the arm moves, goes dark in a corner of the lab and compresses its stream to save
bandwidth. Vision models are usually trained and benchmarked on clean photos. `sensoraug` is a small package to
**put those failures into training**, **measure how much a model loses to them**, and, for frozen foundation
encoders such as DINOv2 and CLIP, **learn a fix from unlabelled images** taken by the robot's own camera.

![per corruption](results/foundation/per_corruption.png)
*Accuracy at the heaviest severity with 10 labelled images per class. Grey: frozen encoder and a linear head.
Red: the same head, unchanged, behind a sensor adapter trained without labels. \* = corruptions never used in
training.*

## Quickstart

```bash
pip install "sensoraug[torch] @ git+https://github.com/HessamKaveh/simclr-contrastive-learning"
sensoraug show photo.jpg -o grid.jpg           # every corruption at severity 1-3 on your own image
```

```python
from sensoraug import SensorAugment, stress_test, corrupt

# 1. training-time augmentation, a drop-in torchvision transform (PIL or uint8 arrays, any size)
tf = T.Compose([T.RandomResizedCrop(224), SensorAugment(p=0.5), T.ToTensor()])

# 2. how much does my model lose? predict: (n, H, W, 3) uint8 -> class ids
print(stress_test(predict, images, labels))      # clean, 7 corruptions x 3 severities, group means

# 3. one corruption
dark = corrupt(image, "low_light", severity=3)
```

**A label-free fix for a frozen encoder.** Collect about 1,000 unlabelled frames from the robot's camera, then:

```python
import numpy as np, torch
from sensoraug import SensorAdapter, load_encoder, random_sensor

enc = load_encoder("dinov2_vits14")             # or "clip_vitb16"
z = enc(frames)                                  # frames: (n, H, W, 3) uint8
zc = torch.stack([enc(np.stack([random_sensor(f, p=1.0) for f in frames])) for _ in range(2)], 1)
adapter = SensorAdapter(enc.dim).fit(z, zc)      # ~1 min on a laptop GPU
my_head(adapter(enc(new_frames)))                # the head you already have, not retrained
```

The adapter is a residual MLP trained to map the embedding of a degraded image back to the embedding of the clean
one, and to leave clean embeddings alone. Because its output lives in the encoder's own embedding space, linear
heads, nearest-neighbour memories (such as [`teachable`](https://github.com/HessamKaveh/few-shot-open-set)) and
anything else built on clean embeddings keep working.

| corruption | camera (used for training) | held out (never used) |
|---|---|---|
| motion blur, sensor noise, low light (gain, gamma, read noise), JPEG | ✓ | |
| defocus blur, contrast loss, pixelation | | ✓ |

Strengths are defined at 32 px and scale with the image width, so severity 3 does the same damage to a CIFAR
thumbnail and to a 640 px frame (example grid: [`results/foundation/examples.jpg`](results/foundation/examples.jpg)).

---

## Key findings

**Part 2 (new): frozen foundation encoders.** DINOv2-S/14 and CLIP ViT-B/16, frozen, with a linear head trained on
1 %, 10 % or 100 % of the labels. Imagenette (10 ImageNet classes, 160 px, 9,469 / 3,925 images) and CIFAR-10
(32 px). Test sets clean and under 7 corruptions × 3 severities. 1 % = 9 (Imagenette) or 50 (CIFAR) images per
class, averaged over 3 label draws.

| # | Question | Finding |
|---|----------|---------|
| 1 | **Is a foundation encoder robust to a bad camera?** | No. DINOv2 with 1 % of the labels classifies 96.1 % of clean Imagenette images, but **33.0 %** under heavy motion blur and 57.0 % in low light. CLIP is similar (28.1 % motion blur, 46.1 % heavy JPEG). Averaged over the camera corruptions: 77.7 % (DINOv2) and 74.4 % (CLIP). |
| 2 | **Can unlabelled images fix it?** | Mostly. A sensor adapter trained on the unlabelled training images lifts camera-corruption accuracy to **89.3 %** (DINOv2) and **87.9 %** (CLIP), and held-out corruptions from 83.0 to **91.1 %** and 80.1 to 89.1 %. Clean accuracy does not drop (96.1 → 96.7 %). Heavy motion blur goes from 33.0 to 70.9 %. |
| 3 | **Is that better than training the head with sensor augmentation?** | With few labels, yes. With 1 % of the labels, the labelled alternative reaches 83.0 % (vs 89.3 %); with 10 %, 90.5 % (vs 91.5 %). With all labels it is slightly better on the camera corruptions (93.5 vs 92.4 %), not on held-out ones (94.3 vs 94.6 %). |
| 4 | **Does the existing head need retraining?** | No. Retraining the head on adapted embeddings does not help: it changes accuracy by between +0.3 and -1.6 points. |
| 5 | **How many unlabelled images?** | About 1,000 give most of the gain (DINOv2, Imagenette: 87.9 % vs 89.3 % with all 9,469). With 100 the adapter overfits and costs clean accuracy (CIFAR: 94.6 → 80.1 %). |
| 6 | **Can I use an adapter trained on someone else's images?** | No. An adapter trained on CIFAR gives nothing on Imagenette (77.7 → 77.6 %), and the reverse makes things worse (47.3 → 46.0 %, clean 94.6 → 92.3 %). It has to be trained on images from the camera it will serve. (Resolution and content both differ between the two datasets; this test cannot separate them.) |
| 7 | **Does it help few-shot recognition?** | Yes. Nearest-prototype classification with 5 images per class, under camera corruptions: 84.1 → 88.9 % (DINOv2, Imagenette), 69.0 → 82.6 % (CLIP, Imagenette), 41.4 → 56.8 % (DINOv2, CIFAR). |
| 8 | **Does a foundation model make part 1's small sensor-aware model obsolete?** | Not at 32 px. On CIFAR, frozen DINOv2 with 1 % labels gets **47.3 %** on camera corruptions; with the adapter 63.3 %. Part 1's ResNet-18 pre-trained with SimCLR-sensor gets **67.6 %**. DINOv2 is still far better on clean images (94.8 vs 73.1 %) and on held-out corruptions (68.6 vs 60.4 %). |

**Bottom line:** a frozen foundation encoder is not robust to a robot camera, and the cheapest fix is about a
thousand unlabelled frames from that camera. The adapter needs no labels, keeps every existing head working, and
recovers most of what sensor-aware training with labels would. It does not transfer between cameras or datasets.

![adapter](results/foundation/adapter.png)
*Rows: encoder and dataset. Columns: clean, camera corruptions, held-out corruptions (mean over 3 severities).*

<details>
<summary>Part 2 numbers (accuracy %, mean over the 3 severities)</summary>

| encoder, data | method | 1 % labels: clean / camera / held out | 10 % | 100 % |
|---|---|---|---|---|
| DINOv2-S, Imagenette | frozen + head | 96.1 / 77.7 / 83.0 | 98.5 / 84.0 / 88.2 | 99.2 / 86.2 / 91.0 |
| | head with sensor aug | 96.3 / 83.0 / 86.9 | 98.1 / 90.5 / 91.3 | 99.1 / **93.5** / 94.3 |
| | adapter + same head | **96.7 / 89.3 / 91.1** | **98.4 / 91.5 / 93.6** | 99.1 / 92.4 / **94.6** |
| CLIP B/16, Imagenette | frozen + head | 98.2 / 74.4 / 80.1 | 99.1 / 78.5 / 84.7 | 99.5 / 81.6 / 87.5 |
| | head with sensor aug | 97.9 / 79.9 / 83.9 | 98.9 / 88.4 / 88.9 | 99.5 / **91.9** / 90.9 |
| | adapter + same head | **98.8 / 87.9 / 89.1** | **99.3 / 89.6 / 90.6** | 99.6 / 90.4 / **91.4** |
| DINOv2-S, CIFAR-10 | frozen + head | 94.6 / 47.3 / 62.6 | 96.8 / 49.9 / 65.9 | 97.6 / 52.3 / 67.3 |
| | head with sensor aug | 92.0 / 56.2 / 65.0 | 96.3 / 64.7 / 70.4 | 97.2 / **67.7** / **72.0** |
| | adapter + same head | **94.8 / 63.3 / 68.6** | 96.8 / 64.7 / 70.1 | 97.4 / 65.5 / 70.5 |
| CLIP B/16, CIFAR-10 | frozen + head | 92.8 / 42.3 / 54.3 | 94.6 / 45.5 / 57.6 | 95.7 / 47.0 / 58.2 |
| | head with sensor aug | 91.6 / 52.8 / 57.3 | 94.4 / **60.5** / 63.6 | 95.2 / **63.7** / **65.4** |
| | adapter + same head | **93.3 / 57.3 / 61.9** | 94.7 / 58.7 / 63.6 | 95.4 / 59.5 / 64.1 |

Corruptions are applied at the native resolution, before the encoder's resize to 224 px. Each training image also
has 2 corrupted copies (one random camera corruption at random strength each): the adapter uses those of all
training images, without labels; "head with sensor aug" uses those of the labelled images. Heads are multinomial
logistic regression on standardised embeddings, as in part 1. All numbers, including per corruption and severity:
[`results/foundation/foundation.json`](results/foundation/foundation.json).

![unlabelled](results/foundation/unlabelled.png)
</details>

**Part 1: self-supervised pre-training on CIFAR-10.** SimCLR vs supervised training of a ResNet-18 from scratch,
with 1-100 % of the labels, clean and under the same corruptions:

CIFAR-10 test set (10,000 images), clean and under 7 corruptions × 3 severities. The 4 "camera" corruptions are used
in sensor-aware training. The 3 held-out ones never are. 1 % label results average 3 random label subsets. CIs from
a bootstrap over test images are ±0.8 points or less.

| # | Question | Finding |
|---|----------|---------|
| 1 | **How much does SimCLR save in labels?** | About 10×. A linear classifier on the frozen SimCLR encoder with **1 % of the labels** (500 images) reaches **77.6 %**, vs **41.1 %** for the same ResNet-18 trained from scratch on those labels, and 79.8 % from scratch with 10 % of the labels. With all labels, supervised training wins (94.4 vs 86.8 %). |
| 2 | **Is a standard SimCLR encoder robust to a bad camera?** | No. On the 4 camera corruptions it is about as fragile as a supervised model: **46 %** (linear, 100 % labels) vs 42 %. In low light both drop to chance (11 %). The one exception is contrast (78 % vs 32 %), because SimCLR's colour-jitter augmentation already contains contrast changes. Robustness comes from the augmentations, not from self-supervision as such. |
| 3 | **Does adding camera corruptions to SimCLR help?** | A lot, and with no labels involved. With 1 % labels, SimCLR-sensor reaches **67.6 %** on camera corruptions (vs 40.6 % for SimCLR) and 60.4 % on held-out ones (vs 50.8 %), at a cost of 4.5 points on clean images. It matches supervised + sensor augmentation trained with **10 × more labels** (68.4 % / 59.2 %). |
| 4 | **Does the robustness transfer to corruptions never seen?** | Partly, and unevenly. Defocus blur benefits strongly, because it resembles motion blur (46.7 → 68.3 %). Pixelation does not (15 → 33 %), and contrast **gets worse** (68.9 → 54.0 %; the cause was not isolated here). "Held-out robustness" is mostly robustness to *similar* corruptions. |
| 5 | **Does fine-tuning keep the invariances learned in pre-training?** | No. Fine-tuning standard SimCLR on 10 % of the labels raises clean accuracy (83.4 → **87.8 %**), but erases its contrast robustness (75.3 → 34.6 %) and lowers held-out accuracy (55.3 → 47.4 %). For SimCLR-sensor, fine-tuning keeps the robustness to camera corruptions, because the labelled training also used them. |
| 6 | **With all labels available, is self-supervision still worth it?** | Not on CIFAR-10. Supervised + sensor augmentation with 100 % of the labels is the most accurate and most robust model overall (93.2 % clean, 83.1 % camera, 74.9 % held-out). The case for SimCLR-sensor is the low-label regime, ≤ 10 % labels, where it is the best option on every axis except clean accuracy. |

**Part 1 bottom line:** self-supervision buys label efficiency, while robustness has to be designed into the augmentations.
For a robot with few labelled images, putting its own camera's failure modes into the self-supervised augmentations is
a near-free way to get both.


---

## Part 1 in detail

Does self-supervised pre-training make a robot's vision robust, or just label-efficient? One architecture, one
dataset, one evaluation; and the idea of putting the camera's corruptions into the SimCLR augmentations
("SimCLR-sensor").

![label efficiency](results/figures/label_efficiency.png)

### 1.1 Setup

**Corruptions** (`src/corrupt.py`), each at 3 severities:

![examples](results/figures/examples.png)
*Severity 3. \* = never used in any training.*

| group | corruption | severity 1 / 2 / 3 |
|---|---|---|
| camera (seen by "sensor" models) | motion blur | kernel 3 / 5 / 7 px, random angle |
| | Gaussian noise | σ = 0.04 / 0.08 / 0.14 |
| | low light | gain 0.5 / 0.3 / 0.18, gamma 1.5 / 2 / 2.5, plus read noise |
| | JPEG | quality 20 / 10 / 5 |
| held out | defocus blur | disk radius 1 / 1.5 / 2 px |
| | contrast | ×0.4 / 0.25 / 0.15 |
| | pixelate | 16 / 12 / 8 px, then upsampled |

The test images are corrupted once, with a per-image seed, so every model sees exactly the same corrupted images.
"Sensor" training applies one random camera corruption at random strength to 50 % of training images (SimCLR: to
each view independently).

**Models.** All are a ResNet-18 adapted to 32 × 32 inputs (3 × 3 stem, no max-pool).

| name | pre-training (no labels, 50,000 images) | training with labels |
|---|---|---|
| supervised | – | from scratch, SGD, 300 / 100 / 60 epochs at 1 / 10 / 100 % labels |
| supervised + sensor aug | – | the same, plus sensor augmentation |
| SimCLR, linear | SimCLR, 100 epochs, batch 256, τ = 0.2 | frozen encoder + logistic regression |
| SimCLR, fine-tuned | same | whole network, lr 0.05 |
| SimCLR-sensor, linear / fine-tuned | SimCLR + camera corruptions in the augmentations | the same, with sensor augmentation when fine-tuned |

Label subsets are class-balanced: 1 % = 50 images per class. The last epoch is evaluated, so there is no model
selection on the test set. SimCLR at 100 epochs gives 86.8 % linear accuracy, in line with published ResNet-18 /
CIFAR-10 results at this budget.

### 1.2 Results

Accuracy (%) on clean test images and averaged over the 4 camera and 3 held-out corruptions at all 3 severities:

| model | labels | clean | camera | held-out |
|---|---|---|---|---|
| supervised | 1 % | 41.1 | 30.0 | 28.0 |
| supervised + sensor aug | 1 % | 42.1 | 39.3 | 33.0 |
| SimCLR, linear | 1 % | **77.6** | 40.6 | 50.8 |
| SimCLR, fine-tuned | 1 % | 77.2 | 39.0 | 37.5 |
| SimCLR-sensor, linear | 1 % | 73.1 | **67.6** | **60.4** |
| SimCLR-sensor, fine-tuned | 1 % | 72.7 | 66.3 | 58.6 |
| supervised | 10 % | 79.8 | 47.1 | 41.0 |
| supervised + sensor aug | 10 % | 76.9 | 68.4 | 59.2 |
| SimCLR, linear | 10 % | 83.4 | 44.8 | 55.3 |
| SimCLR, fine-tuned | 10 % | **87.8** | 44.7 | 47.4 |
| SimCLR-sensor, linear | 10 % | 80.3 | 73.2 | 66.3 |
| SimCLR-sensor, fine-tuned | 10 % | 83.1 | **75.5** | **66.6** |
| supervised | 100 % | **94.4** | 42.2 | 47.6 |
| supervised + sensor aug | 100 % | 93.2 | **83.1** | **74.9** |
| SimCLR, linear | 100 % | 86.8 | 46.4 | 57.9 |
| SimCLR-sensor, linear | 100 % | 83.7 | 76.6 | 68.7 |

#### Per corruption (10 % labels, severity 3)

![corruptions](results/figures/corruptions.png)

| model (10 % labels) | clean | motion blur | noise | low light | JPEG | defocus* | contrast* | pixelate* |
|---|---|---|---|---|---|---|---|---|
| supervised | 79.8 | 34.4 | 32.6 | 11.5 | 39.3 | 41.3 | 17.7 | 24.3 |
| supervised + sensor aug | 76.9 | 64.7 | 71.6 | 54.2 | 54.6 | 69.8 | 29.6 | 45.5 |
| SimCLR, linear | 83.4 | 32.6 | 23.2 | 11.4 | 29.3 | 50.8 | **75.3** | 15.3 |
| SimCLR, fine-tuned | **87.8** | 29.0 | 21.2 | 10.7 | 34.3 | 39.7 | 34.6 | 18.6 |
| SimCLR-sensor, linear | 80.3 | 71.7 | 74.9 | 60.2 | 61.1 | 74.8 | 61.2 | 34.9 |
| SimCLR-sensor, fine-tuned | 83.1 | **74.9** | **77.3** | **63.0** | **62.8** | **77.7** | 39.7 | **49.7** |

\* never seen in training. Severity 3 is deliberately harsh: low light at severity 3 leaves an almost black image.


## Limitations

**Part 2**

* Synthetic corruptions. The adapter is trained on the same family of corruptions as the "camera" test set, so
  those numbers are optimistic by construction. The held-out corruptions are the fairer test: they improve too,
  but defocus blur resembles motion blur, and pixelation on CIFAR barely improves (10.8 → 16.2 % at severity 3).
  Real camera degradations (rolling shutter, flicker, spatially varying blur) are not tested.
* Imagenette is 10 easy, well-separated ImageNet classes, and DINOv2 and CLIP have probably seen similar images in
  pre-training. On harder label sets the absolute numbers will be lower.
* The encoders stay frozen. Fine-tuning DINOv2 or CLIP with sensor augmentation could do better than the adapter,
  but needs labels and more GPU memory than the 4 GB used here.
* The adapter is applied to every image, as it cannot tell whether an image is degraded. Trained on too few images
  (≈ 100) it costs clean accuracy.
* One adapter training run per setting. The 1 % results average 3 label draws; there is no repeat over adapter
  seeds and no confidence interval.

**Part 1**


* CIFAR-10 at 32 × 32 px. Real camera images are larger and the corruptions are spatially varying, so the absolute
  numbers will not transfer. The comparisons between training recipes should.
* Synthetic corruptions. The "camera" set was designed by the same person who designed the sensor augmentation, so
  results on it are optimistic by construction. The held-out set is the honest test, and it shows the gains are
  uneven.
* One pre-training run per SimCLR variant and one seed at 10 / 100 % labels. Bootstrap CIs cover test-set
  sampling, not training randomness.
* SimCLR was trained for 100 epochs (published numbers use 500 to 1,000). Longer pre-training would raise the
  linear-probe numbers but is unlikely to change the robustness picture, which is driven by the augmentations.


## Reproduce

```bash
pip install -e ".[torch]"
pip install -r requirements.txt

# part 2 (CIFAR-10 170 MB + Imagenette-160 95 MB; about 1.5 h on an RTX 500 Ada laptop GPU)
wget -P ~/datasets https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
wget -P ~/datasets/imagenette https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
python src/foundation_study.py prep
for d in imagenette cifar; do for e in dinov2_vits14 clip_vitb16; do
  python src/foundation_study.py embed --dataset $d --encoder $e; done; done
python src/foundation_study.py analyze             # -> results/foundation/

# part 1 (CIFAR-10 as npz in $CIFAR_DIR, written by the prep step above)
python src/train.py simclr --sensor 0 --epochs 100                 # ~50 min on an RTX 500 Ada (4 GB)
python src/train.py simclr --sensor 1 --epochs 100
for s in 0 1; do
  for f in 0.01 0.1 1.0; do python src/train.py supervised --frac $f --sensor $s; done
  python src/train.py finetune --frac 0.1  --init simclr_$([ $s = 1 ] && echo sensor || echo std) --sensor $s
  python src/train.py finetune --frac 0.01 --init simclr_$([ $s = 1 ] && echo sensor || echo std) --sensor $s
done   # plus --seed 1 / 2 for the 1 % runs
python src/evaluate.py                                             # linear probes, all test conditions, figures
```

```
sensoraug/corruptions.py   7 corruptions, any image size (identical to part 1 at 32 px)
sensoraug/transforms.py    SensorAugment, a torchvision-compatible transform
sensoraug/stress.py        stress_test(predict, images, labels) -> accuracy table
sensoraug/adapter.py       SensorAdapter, the label-free embedding fix
sensoraug/encoders.py      DINOv2, CLIP and part 1's SimCLR encoders (weights from the v2.0.0 release)
sensoraug/cli.py           sensoraug show / apply / list
src/foundation_study.py    part 2
src/train.py, evaluate.py  part 1 (src/corrupt.py now re-exports sensoraug.corruptions)
```

Part 1's SimCLR encoders are attached to the
[v2.0.0 release](https://github.com/HessamKaveh/simclr-contrastive-learning/releases/tag/v2.0.0)
(`load_encoder("simclr_sensor")` downloads them). The first version of this repository (plain SimCLR and a linear
probe) is in the git history, with its weights in the `v1.0` release.

## References

* Chen, Kornblith, Norouzi, Hinton. *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR). ICML 2020.
* Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
* Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
* Hendrycks, Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR 2019.
* Hendrycks, Mazeika, Kadavath, Song. *Using Self-Supervised Learning Can Improve Model Robustness and Uncertainty.* NeurIPS 2019.
* Geirhos et al. *Generalisation in Humans and Deep Neural Networks.* NeurIPS 2018.
* Howard. *Imagenette.* https://github.com/fastai/imagenette, 2019.
* Krizhevsky. *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10). 2009.

The example image in `results/foundation/examples.jpg` is scikit-image's `coffee` test image (public domain).

## Citation

If you use this code, please cite it (metadata in [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{kaveh2026_sensoraug,
  author  = {Kaveh, Hessam},
  title   = {sensoraug: camera corruptions for training and stress-testing robot vision models},
  year    = {2026},
  version = {2.0.0},
  doi     = {10.5281/zenodo.24465874},
  url     = {https://github.com/HessamKaveh/simclr-contrastive-learning},
  license = {MIT}
}
```

---

**Author:** Hessam Kaveh, Research Fellow, Italian Institute of Technology (IIT)

License: MIT
