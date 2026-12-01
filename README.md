# Face Anti-Spoofing Detection

**Team:** Aidana, Diana, Temirlan  
**Current stage:** Binary baselines trained and evaluated  
**Last updated:** 1 December 2026  
**Release:** v1.0 · [Website demo](https://deeplearningcourseproject-production.up.railway.app/)

## Repository structure

```
src/lcc_fas/        LCC-FASD package: data, models, losses, metrics, training engine, plots, CLI
configs/            YAML experiment configs (lcc_fasd.yaml = reported run, smoke.yaml = quick check)
scripts/            data downloader/unpacker, synthetic sample data, results-table builder
notebooks/          Colab notebook used for the original LCC-FASD training runs
tests/              unit tests for metrics, losses, models, data loading + end-to-end smoke test
results/lcc_fasd/   final metrics table and plots of the released models
website/            Streamlit demo; website/models/ holds the final ONNX models + metadata
report/             IEEE-format final report (LaTeX) and its figures
core.py, train.py, evaluate.py, compare.py, app.py   CelebA-Spoof baselines (ResNet18, ViT-B/16)
```

## LCC-FASD pipeline (five architectures)

Binary real/spoof classification on the official LCC-FASD splits with Custom CNN,
ResNet18, EfficientNet-B0, MobileNetV3-Large and DeiT-Tiny. Full images are resized to
224×224 (no face cropping). Labels: `0 = real`, `1 = spoof`.

### 1. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
make setup            # = pip install -r requirements-dev.txt
make test             # unit tests (CPU, ~10 s)
```

For GPU training install the CUDA build of `torch`/`torchvision` from
[pytorch.org](https://pytorch.org/get-started/) first.

### 2. Data

LCC-FASD (Timoshenko et al., 2019) is **not** stored in this repository. Get `LCC_FASD.zip`
from the dataset authors, then unpack and check it:

```bash
make data ZIP=/path/to/LCC_FASD.zip       # or: make data URL=https://<direct link>
```

This extracts to `data/LCC_FASD/` and prints the number of real/spoof images per split
(expected: 8,299 train, 2,948 development, 7,580 evaluation; the evaluation split has 314
real and 7,266 spoof images).

No dataset? `make smoke` creates a tiny **synthetic** dataset with the same folder layout
(random textures, not faces) and runs the full train → evaluate → plot pipeline on the CPU
in about a minute. It only checks that the code works.

### 3. Train and evaluate (one command each)

```bash
make train       # trains all 5 models, selects threshold on development, evaluates on test
make evaluate    # re-evaluates saved checkpoints without training
make compare     # rebuilds results/lcc_fasd/{metrics.csv,metrics.md,plots/,logs/}
```

Equivalent CLI: `PYTHONPATH=src python -m lcc_fas train --config configs/lcc_fasd.yaml
[--models resnet18 --epochs 3]`. Checkpoints and per-epoch logs go to `runs/lcc_fasd/<model>/`
(`best.pt`, `history.csv`, `test_predictions.csv`, `test_metrics.json`, `threshold.json`).
Interrupted runs resume from `latest.pt`; finished runs are skipped.

**Settings** (`configs/lcc_fasd.yaml`): class-weighted focal loss (γ = 2, spoof weight
n_real/n_spoof), AdamW (lr 2·10⁻⁴, weight decay 10⁻⁴), batch 32, up to 15 epochs, early
stopping after 5 epochs without validation-AUC improvement, augmentation with horizontal flips
and colour jitter. The threshold maximises TPR − FPR (= minimum ACER) on the development split
and is then fixed for the test split.

**Reproducibility:** seed 42 for Python, NumPy, PyTorch and the DataLoader shuffling generator
and workers; cuDNN benchmarking is disabled and deterministic kernels are requested. GPU
training with mixed precision can still differ slightly between GPU types and library
versions.

### 4. Results and released models

Test results on LCC-FASD (7,580 images). Regenerate this table from the released model cards
with `make results` (no dataset or GPU needed).

| Model | AUC ↑ | APCER % ↓ | BPCER % ↓ | ACER % ↓ | Threshold | Best epoch | ONNX size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 0.9005 | 18.58 | 13.69 | 16.14 | 0.443 | 8 | 1.3 MB |
| ResNet18 | 0.9661 | **2.08** | 14.97 | 8.52 | 0.225 | 3 | 44.7 MB |
| EfficientNet-B0 | 0.9817 | 3.36 | 10.51 | 6.93 | 0.417 | 4 | 16.0 MB |
| **MobileNetV3-Large** | **0.9932** | 2.39 | **8.92** | **5.66** | 0.487 | 8 | 16.8 MB |
| DeiT-Tiny | 0.9694 | 4.69 | 15.92 | 10.31 | 0.531 | 9 | 22.2 MB |

- **Final models:** `website/models/lcc_<model>.onnx` with `lcc_<model>.json` (threshold,
  preprocessing, SHA-256, test metrics, ONNX-vs-PyTorch parity check). PyTorch `best.pt`
  checkpoints are attached to the GitHub release **v1.0**.
- **Saved outputs:** `results/lcc_fasd/` — `released_metrics.{csv,md}`, comparison plots
  (`plots/lcc_error_rates.png`, `plots/lcc_roc.png`) and prediction examples. After
  `make train`/`make compare`, per-model plots and training logs are written to
  `results/lcc_fasd/plots/` and `results/lcc_fasd/logs/`.
- **ONNX export:** `make export-onnx` (requires `pip install -r website/requirements-export.txt`).

### Code quality

`make lint` (ruff linter + formatter check), `make format`, `make test` (pytest).

## Task list

- [x] Set up the project code and record dependency requirements.
- [x] Download the available CelebA-Spoof archive parts and inspect the extracted images and folder labels.
- [x] Check image integrity and prepare identity-separated train, validation, and test splits.
- [ ] Implement and compare two versions: with and without face detection and cropping.
- [x] Train binary genuine/spoof baselines using ResNet18 and ViT-B/16.
- [x] Evaluate both models and record quality metrics and parameter counts.
- [ ] Complete resource measurements: inference time, checkpoint size, RAM, and GPU memory.
- [ ] Recover attack-type annotations and train a multiclass model that distinguishes genuine faces and available attack categories.
- [ ] Suggest additional datasets or architectures for further experiments.
- [ ] Complete and validate the Streamlit website with image upload and webcam capture.
- [ ] Prepare printed photographs and phone/tablet screen attacks for the live demo.

## Project overview

Face verification systems can encounter attacks such as printed photographs or faces displayed on a screen. We want to train a model that distinguishes a genuine face presentation from a spoofing attempt and demonstrate it through a Streamlit website.

During the presentation, we will show a real face to the webcam, then try printed photographs and faces displayed on a phone or tablet. The website will show the prediction, model score, and processing time. We will also test image uploads.

Our main question is: **How well can a model trained on a public dataset detect attacks captured using our own camera, lighting, and devices?**

The current binary baselines use full images. Face cropping, multiclass prediction, and live-camera evaluation are next steps. This project focuses on physical presentation attacks; detecting digitally generated deepfakes would require separate data and evaluation.

## Classes and attack types

The trained models predict two classes: **genuine** and **spoof**. They do not currently identify the type of attack.

| Category to investigate | Example | Planned use |
| --- | --- | --- |
| Genuine / bona fide | A real person in front of the camera | Training, evaluation, and live demo |
| Print attack | A face printed on paper and shown to the webcam | Main attack for the live demo |
| Display attack: still image | A face photograph shown on a phone, tablet, or monitor | Main attack for the live demo |
| Display attack: video replay | A prerecorded face video played on a screen | Additional demo if feasible |
| Other annotated attacks | Masks or other attack categories supported by the recovered annotations | Optional training and evaluation |

These are our planned evaluation groups. CelebA-Spoof provides detailed spoof-type annotations, but the current manifests only use the `live` and `spoof` folder labels. The field `attack = -1` means **unknown subtype**.

For multiclass training, we need to match the recovered images with their original attack annotations and inspect class counts. The final mapping could include genuine, print, display, and other supported categories. Still-image displays and video replays must remain grouped if the annotations do not distinguish them. The website will only show predicted subtypes after a multiclass model has been trained and evaluated.

## Face Anti-Spoofing Project Report
[ Presentation](https://canva.link/51ajxm1rksf7nk8) [Website](https://deeplearningcourseproject-production.up.railway.app/)

### Website demo

> **Screenshot placeholder:** Add a screenshot of the working Streamlit application here, showing an input image, prediction, spoof score, and processing time.

<!-- When the screenshot is available, add it to assets/website-demo.png and uncomment:
![Streamlit face anti-spoofing demo](assets/website-demo.png)
-->

## Results

### Dataset used

Because some archive parts were missing, only part of CelebA-Spoof was recovered. 

| Split | Images | People | Genuine | Spoof |
| --- | ---: | ---: | ---: | ---: |
| Training | 20,198 | 210 | 4,298 | 15,900 |
| Validation | 3,903 | 45 | 935 | 2,968 |
| Test | 5,200 | 46 | 1,072 | 4,128 |
| **Total** | **29,301** | **301** | **6,305** | **22,996** |

### Model pipeline

| Setting | Baseline configuration |
| --- | --- |
| Architectures | ResNet18 and ViT-B/16 |
| Initialization | ImageNet-pretrained weights |
| Input | Full RGB image, 224 × 224 |
| Output labels | Genuine = 0; spoof = 1 |
| Training duration | 10 epochs per model |
| Intended comparison settings | BCE loss, AdamW, batch size 16, learning rate 0.0001, seed 42 |
| Training augmentation | Horizontal flips and moderate brightness/contrast changes |
| Checkpoint selection | Lowest validation ACER |
| Decision threshold | Selected on validation for each checkpoint; fixed during test evaluation |

### Evaluation

<img width="200" height="200" alt="ResNet18_Training" src="https://github.com/user-attachments/assets/337fdbf1-aeea-4a09-a3c3-2495b0549370" />

| Model | AUC ↑ | EER ↓ | APCER ↓ | BPCER ↓ | ACER ↓ | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ResNet18** | **0.99815** | **1.44%** | **0.94%** | **2.24%** | **1.59%** | **11.18 M** |
| ViT-B/16 | 0.99421 | 3.66% | 4.14% | 2.33% | 3.24% | 85.80 M |

- **APCER:** percentage of attacks incorrectly accepted as genuine.
- **BPCER:** percentage of genuine samples incorrectly rejected as attacks.
- **ACER:** average of APCER and BPCER.
- **EER:** approximate equal-error rate across thresholds, not necessarily at the deployed threshold.
- **AUC:** ranking performance across thresholds, reported here on a 0–1 scale.

### confusion matrix

| Outcome | ResNet18 | ViT-B/16 |
| --- | ---: | ---: |
| Genuine correctly accepted | 1,048 | 1,047 |
| Genuine incorrectly rejected | 24 | 25 |
| Attacks incorrectly accepted | 39 | 171 |
| Attacks correctly rejected | 4,089 | 3,957 |

### Training time and resource measurements

| Measurement | ResNet18 | ViT-B/16 |
| --- | ---: | ---: |
| Sum of 10 training-loop durations | 80 min 47 s | 99 min 49 s |
| Mean training-loop duration per epoch | 8 min 05 s | 9 min 59 s |
| Parameter count | 11.18 M | 85.80 M |
| Checkpoint file size | Not measured | Not measured |
| Inference latency | Not measured | Not measured |
| Peak process RAM | Not measured | Not measured |
| Peak GPU memory | Not measured | Not measured |

## How to run the CelebA-Spoof baselines

Run the following commands from the project directory. Use the same CSV manifests for both architectures.

### 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare the recovered subset

```bash
python prepare.py \
  --root extracted/CelebA_Spoof/Data/test \
  --out data/manifests
```

### 3. Train the two baselines

```bash
python train.py --model resnet18 --loss bce --epochs 10 --batch-size 16 --lr 0.0001 --seed 42 --out runs/resnet18_bce

python train.py --model vit_b_16 --loss bce --epochs 10 --batch-size 16 --lr 0.0001 --seed 42 --out runs/vit_b_16_bce
```

### 4. Evaluate and compare

```bash
python evaluate.py --checkpoint runs/resnet18_bce/best.pt --out runs/eval_resnet18

python evaluate.py --checkpoint runs/vit_b_16_bce/best.pt --out runs/eval_vit

python compare.py runs/eval_resnet18 runs/eval_vit
```


## Resources

| Resource | Link | Use in this project |
| --- | --- | --- |
| CelebA-Spoof | [Official repository and dataset download links](https://github.com/ZhangYuanhan-AI/CelebA-Spoof) | Dataset, annotations, and usage terms |
