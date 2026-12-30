# Adversarial Training Demo

[![tests](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/lint.yml)

**Live demo:** https://huggingface.co/spaces/congduytran12/ml-demos (Adversarial attacks tab; free shared hardware: the menu starts on the small model trained for this project, a RobustBench model downloads its weights when you first pick it, and strong attacks are slow).

An interactive Gradio-based demonstration comparing standard neural networks against adversarially-trained robust models under attack. This project uses [RobustBench](https://github.com/RobustBench/robustbench) to showcase how adversarial training improves model resilience against adversarial attacks.

## Overview

This demo implements multiple adversarial attack methods including **FGSM** and **AutoAttack** to generate adversarial examples. Users can compare a standard model against various state-of-the-art robust models:

- **Standard model**: RobustBench's standard WideResNet-28-10, trained on clean images only
- **Robust Models**: Multiple adversarially-trained models from the RobustBench leaderboard:
  - Bartoldson2024 WRN-94-16
  - Amini2024 MeanSparse WRN-94-16
  - Bartoldson2024 WRN-82-8
- **Your own model (optional)**: a PreAct ResNet-18 trained here with fast adversarial training, added to the menu when its weights file exists (see [Train your own robust model](#train-your-own-robust-model))

The application allows users to upload images, select attack methods, adjust attack strength, and visualize how different models respond to adversarial perturbations.

## Features

- Interactive web interface built with Gradio
- Multiple attack methods: FGSM, APGD-CE, APGD-DLR, FAB, Square, and targeted variants
- Multiple robust model choices from RobustBench leaderboard
- Side-by-side comparison of standard vs. robust model predictions
- Visualization of adversarial noise (amplified for visibility), with the original 32×32 image shown next to the attacked one
- Strength curve: FGSM at eight strengths against each model on its own, plotting how sure it stays of its original answer
- Support for custom image uploads (auto-resized to 32x32 for CIFAR-10), or one click on a CIFAR-10 test image (see [Example images](#example-images))
- A warning under the attack menu, before you run, when the chosen attack is slow on a CPU
- `train_fast_at.py` trains a robust PreAct ResNet-18 in minutes on one GPU (FGSM from a random start, with a check for catastrophic overfitting), and `evaluate.py` measures it with AutoAttack next to the others
- Docker Hub deployment for easy access

## Installation

### Prerequisites

- Python 3.10+
- CUDA-compatible GPU (optional, but recommended for faster inference)
- Docker (optional, for containerized deployment)

### Setup

#### Option 1: Local Installation

1. Clone the repository:
```bash
git clone https://github.com/congduytran12/Adversarial-Training-Demo.git
cd Adversarial-Training-Demo
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

#### Option 2: Docker Installation (Recommended)

**Quick Start - Pull from Docker Hub:**
```bash
docker pull congduytran12/adversarial-training-demo
docker run -p 7860:7860 congduytran12/adversarial-training-demo
```
The published image is an earlier build with the model weights baked in (about 8.5 GB for amd64). To get the current version of the app, build locally as below.

**Or Build Locally:**

1. Clone the repository:
```bash
git clone https://github.com/congduytran12/Adversarial-Training-Demo.git
cd Adversarial-Training-Demo
```

2. Build the Docker image:
```bash
docker build -t adversarial-training-demo .
```

3. Run the container:
```bash
docker run -p 7860:7860 -v adv-models:/app/models adversarial-training-demo
```
The image does not contain model weights. RobustBench downloads each model the first time it is selected (the WRN-94-16 models are large), and the `adv-models` volume keeps them between runs.

The application will be available at `http://localhost:7860`

## Usage

### Running the Demo

**Option 1: Python Script**
```bash
python app.py
```

**Option 2: Docker**
```bash
docker run -p 7860:7860 -v adv-models:/app/models adversarial-training-demo
```

Set `GRADIO_SHARE=1` to also get a temporary public `gradio.live` link (off by default), and `MODEL_DIR` to change where weights are stored (default `./models`).

The Gradio interface will launch in your browser (typically at `http://localhost:7860`).

### Using the Interface

1. **Upload an Image**: Upload an image from CIFAR-10 categories (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck), or click one of the sample images under the upload box (it only fills the box; nothing runs until you press *Run Attack*)
2. **Select Robust Model**: Choose from multiple state-of-the-art robust models. The menu starts on *Own FGSM-RS PreActResNet-18* when that model appears in it (a small model trained for this project, see *Own models* below); choose a RobustBench model for the strongest test. If the one you chose cannot be downloaded (Google Drive sometimes refuses a popular file for up to a day), the demo uses *Own FGSM-RS PreActResNet-18* instead, when that model appears in the menu, and says why above the result
3. **Select Attack Method**: Choose between FGSM (fast) or AutoAttack variants (stronger but slower). On a CPU a warning appears under the menu as soon as you pick a slow one
4. **Choose the model to attack**: by default *each model on its own* is attacked directly (white-box on both), so the standard and the robust model are compared like for like, and the page shows one attacked image and one noise pattern for each of them. Choose *selected robust model* to attack only that model (*white-box*, the strongest test of it), or the *standard* model to attack that one and then show the image to the robust model (a transfer attack, a weak test for the robust model)
5. **Adjust Attack Strength**: Use the epsilon slider, counted in 1/255 steps (0 to 26, default 8: the usual CIFAR-10 budget 8/255 ≈ 0.031), to control perturbation intensity
6. **Run Attack**: Click the button to generate the adversarial example
7. **Compare Results**: View the original (the 32×32 image the models actually see) next to the attacked image(s) and the noise, and the predictions from both standard and robust models

## How It Works

### Attack Methods

**FGSM (Fast Gradient Sign Method)**
A single-step attack that generates adversarial examples by:
1. Computing the gradient of the loss with respect to the input image
2. Taking the sign of the gradient
3. Adding a small perturbation: `x_adv = x + ε * sign(∇_x J(θ, x, y))`

**AutoAttack Methods**
- **APGD-CE/DLR**: Strong iterative gradient-based attacks
- **FAB**: Fast Adaptive Boundary attack for minimal perturbations
- **Square**: Black-box attack using random search
- **APGD-T/FAB-T**: Targeted versions of the above attacks

Where:
- `x` is the original image
- `ε` (epsilon) controls the perturbation magnitude
- `J` is the loss function

### Models

**Standard Model**: WideResNet-28-10 trained on CIFAR-10 clean images (RobustBench `Standard`)
- High accuracy on clean data
- Vulnerable to adversarial perturbations

**Robust Models** (RobustBench leaderboard):
- **Bartoldson2024 WRN-94-16**: Wide ResNet with 94 layers, state-of-the-art defense
- **Amini2024 MeanSparse**: Sparse neural network approach
- **Bartoldson2024 WRN-82-8**: Lighter wide ResNet variant

**Own models** (optional, from [`train_fast_at.py`](#train-your-own-robust-model)): *Own FGSM-RS PreActResNet-18* and *Own PGD-AT PreActResNet-18*. They appear in the menu when `models/fgsm_rs_preact_resnet18.pt` or `models/pgd_preact_resnet18.pt` exists. They are small (11 million weights) and trained on CIFAR-10 alone, so expect less robustness than the RobustBench models above. When the menu has one, it starts on it (on the FGSM-RS one if both are there), because it loads at once and does not depend on Google Drive; without one, it starts on Bartoldson2024 WRN-94-16.

These models are much harder to fool than the standard model, but they are not immune: robust accuracy on CIFAR-10 at eps = 8/255 is far below clean accuracy (see the RobustBench leaderboard for each model's numbers).

## CIFAR-10 Classes

The models classify images into 10 categories:
- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Example images

The `examples/` folder holds eight CIFAR-10 test images (airplane, automobile, cat, dog, frog, horse, ship, truck) that the page offers under the upload box. They are 32×32 PNG files named `<class number>_<class name>.png`, copied from the CIFAR-10 sample images that ship with [Foolbox](https://github.com/bethgelab/foolbox) (MIT license). Foolbox bundles only 20 of them, so bird and deer are missing. Every PNG in the folder is offered, so you can add your own 32×32 pictures (give them any name that is not `<class number>_<class name>.png`; `--check` below leaves them alone).

`tools/make_examples.py` writes the first test image of each class from the official data. It needs internet: the first run downloads CIFAR-10 (about 170 MB) into `./data`.

```bash
python tools/make_examples.py          # adds the classes that have no file yet (bird, deer)
python tools/make_examples.py --check  # compares the official files with the official test set; your own pictures are skipped
python tools/make_examples.py --force  # rewrites every file from the official data
```

CIFAR-10: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.

## Configuration

Key parameters:

- `DEVICE`: Auto-detects CUDA/CPU
- `MODEL_DIR`: where the weights are looked for and downloaded (default `./models`)
- `OWN_MODEL_URL` (optional): an `https://` address of `fgsm_rs_preact_resnet18.pt` (a redirect has to lead to `https://` too); the demo fetches it into `MODEL_DIR` the first time the model is used if the file is not there (at most 300 MB and 10 minutes), and offers the model in the menu, which then starts on it. `OWN_MODEL_SHA256` (optional) is the SHA-256 of that file: a download with another hash is refused, and so is a file that is already in `MODEL_DIR` with another hash. A download is kept only after it has passed that check and loads as a checkpoint, so a wrong address leaves nothing behind. Both variables describe `fgsm_rs_preact_resnet18.pt` only; `pgd_preact_resnet18.pt` is read from `MODEL_DIR` as it is. When a weights file in `MODEL_DIR` is replaced (for example after training again), the running demo loads the new one the next time it is used. Only the tensors in the file are read, never code.
- `epsilon`: Attack strength in 1/255 steps (0 - 26, default 8 ≈ 0.031)
- Noise amplification: 50x for visualization
- Image size: 32×32 (CIFAR-10 standard)
- Attack methods: FGSM, APGD-CE, APGD-DLR, FAB, Square, APGD-T, FAB-T

## Project Structure

```
Adversarial-Training-Demo/
├── app.py              # Main Gradio application
├── fast_at.py          # PreAct ResNet-18, the fast-training attack and PGD check, reading and writing weights (shared)
├── train_fast_at.py    # Train your own robust model (FGSM from a random start, or PGD) -> models/*.pt and a log
├── evaluate.py         # Clean and robust accuracy of all models (options, resumable) -> evaluation_result.csv / .md
├── examples/           # Eight CIFAR-10 test images offered as one-click examples
├── tools/              # make_examples.py: add the missing example images, or check them against CIFAR-10
├── notebooks/          # evaluate_colab.ipynb: run the evaluation on a Colab GPU; train_fast_at_colab.ipynb: train and evaluate your own model
├── tests/              # Tests with tiny stand-in models (no weights needed)
├── requirements.txt    # Dependencies
├── Dockerfile          # Docker configuration
├── models/             # Model weights, downloaded on first use (git-ignored)
└── README.md           # This file
```

## Evaluation

### Published numbers (RobustBench leaderboard)

Accuracy (%) on the full CIFAR-10 test set (10,000 images), Linf eps = 8/255, standard AutoAttack. These are the figures the RobustBench team lists for each model (from its `model_info` files), not something measured by this repo.

| Model | Architecture | Clean | AutoAttack |
|---|---|---|---|
| Standard | WideResNet-28-10 | 94.78 | 0.00 |
| Bartoldson2024 WRN-94-16 | WideResNet-94-16 | 93.68 | 73.71 |
| Amini2024 MeanSparse WRN-94-16 | MeanSparse WideResNet-94-16 | 93.60 | 75.28 (73.10 with BPDA) |
| Bartoldson2024 WRN-82-8 | WideResNet-82-8 | 93.11 | 71.59 |

Two things to keep in mind: the Bartoldson models were trained with 300M extra synthetic images, and MeanSparse adds a mean-centered sparsification step on top of the Bartoldson WRN-94-16. That step blunts the gradients that the attacks follow, which is why the leaderboard footnote gives the lower number (73.10%) once an attack that works around it (APGD with BPDA) is used. The plain gradient attacks in this demo are therefore expected to overstate MeanSparse's robustness.

### Measuring it yourself

```bash
python evaluate.py                    # first 1000 test images, eps = 8/255, every model and attack
python evaluate.py --n 200 --models "Standard,Bartoldson2024 WRN-82-8" --attacks FGSM,APGD-CE
python evaluate.py --batch-size 8     # if the GPU runs out of memory (the WRN-94-16 models are big)
```

It reports clean accuracy and accuracy under each attack, plus **Worst case**: the share of images that no attack fools. Each result is saved in `evaluation_runs/` as soon as it is finished, so a stopped run continues where it stopped. Tables are written to `evaluation_result.csv` and `evaluation_result.md`. It downloads the weights and CIFAR-10, and needs a GPU: the WRN-94-16 models with all seven attacks take many hours on a consumer card, so start with `--n 100` and a few attacks.

No local GPU? `notebooks/evaluate_colab.ipynb` runs the same script on a Colab GPU and keeps the results and downloaded weights in Google Drive, so a stopped session continues where it stopped.

### Measured results (Colab, 200 images)

Run with `notebooks/evaluate_colab.ipynb` on a Colab T4 GPU: the **first 200** CIFAR-10 test images, Linf eps = 8/255, white-box, with **three attacks only** (FGSM, APGD-CE, APGD-DLR). Accuracy (%):

| Model | Clean | FGSM | APGD-CE | APGD-DLR | Worst case |
|---|---|---|---|---|---|
| Standard | 94.50 | 31.50 | 0.00 | 0.00 | 0.00 |
| Bartoldson2024 WRN-82-8 | 94.50 | 79.00 | 75.00 | 74.00 | 73.50 |
| Bartoldson2024 WRN-94-16 | 94.00 | 80.50 | 76.50 | 76.50 | 75.50 |
| Amini2024 MeanSparse WRN-94-16 | 94.00 | 82.00 | 77.00 | 77.50 | 77.00 |

How to read it: with only 200 images a 95% interval is about +/-6 points, so the order of the three robust models is not settled. The "Worst case" column covers only these three attacks, so it is an upper bound on true robustness: the published AutoAttack numbers above (full test set, stronger attacks) are lower. MeanSparse is expected to look better here than under an attack that works around it (see the note above). Use `--n 1000` and all seven attacks for a firmer comparison.

## Train your own robust model

`train_fast_at.py` trains a PreAct ResNet-18 on CIFAR-10 with **fast adversarial training** ([Wong, Rice and Kolter, 2020](https://arxiv.org/abs/2001.03994)): every training batch is attacked with one FGSM step of size 1.25 x eps taken from a random point inside the eps-ball, instead of the 7-10 steps of PGD adversarial training, so it costs about as much as two ordinary training passes. It needs a GPU (on a CPU one epoch takes hours); `notebooks/train_fast_at_colab.ipynb` runs the training and the evaluation on a free Colab T4 and keeps everything in Drive.

```bash
python train_fast_at.py                                      # 15 epochs, eps = 8/255 -> models/fgsm_rs_preact_resnet18.pt
python train_fast_at.py --epochs 1 --max-train-images 5000   # a quick check that everything runs
python train_fast_at.py --method pgd                         # PGD adversarial training for comparison -> models/pgd_preact_resnet18.pt (about 4x slower)
python evaluate.py --n 1000 --models "Standard,Own FGSM-RS PreActResNet-18" --attacks FGSM,APGD-CE,APGD-T,FAB-T,Square
```

What it does, and the choices that matter:

- **Settings** follow the paper's CIFAR-10 setup: eps = 8/255, step 10/255, batch 128, SGD with momentum 0.9 and weight decay 5e-4, peak learning rate 0.2. The cyclic learning rate rises to its peak at 40% of the epochs and falls to 0 (`--peak`). Mixed precision is used on a GPU only (the loss is scaled for the attack's gradient as well; if that gradient overflows, it is taken again in full precision, so no step is silently skipped). Data augmentation is a random crop (zero padding 4) and a horizontal flip, done on the GPU. `--width` can be 1 to 256 (64 is PreAct ResNet-18), and `--max-train-images` has to be at least one batch.
- **Catastrophic overfitting.** With this step size FGSM training works at eps = 8/255, but only just: [Andriushchenko and Flammarion (2020)](https://arxiv.org/abs/2007.02617) find that 1.25 x eps extends the working range of FGSM training only up to about eps = 9/255, and the paper itself describes the failure as robust accuracy falling to about 0 within a few epochs. So 1,000 images are taken out of the training set (the model trains on the other 49,000) and after every epoch the model is attacked with PGD-10 on them. The checkpoint with the best such accuracy is the one kept, and training stops if that accuracy falls below half of its best value (once the best is at least 15%).
- **No test-set leakage.** The test set is used once, after the checkpoint is chosen, for a quick PGD-20 / clean check printed at the end. The table that counts comes from `evaluate.py` with the AutoAttack attacks, on the first N test images, white-box, Linf.
- **One run per `--out`.** `--out` names the checkpoint, and its log is the same name with `_log.json`. Two runs with the same `--out` replace each other's files, so give each run its own. Both files are written in one step (a stopped run never leaves half a file), and every run has a `run_id` that is written into its log and into the metadata of its checkpoint: a log and a checkpoint with different ids do not belong together.
- **Not covered:** TRADES, learning-rate warm restarts, extra data, and resuming a stopped training run.
- **Using the model.** Put the `.pt` file into `models/` next to `app.py` (or host it, for example as a release asset, and set `OWN_MODEL_URL`, optionally with `OWN_MODEL_SHA256`). The demo then offers it in the robust-model menu, which starts on it, and `evaluate.py` includes it in the table. `evaluate.py` reads the file from `--model-dir` only (`OWN_MODEL_URL` is for the demo), so copy it there first. Its results are filed under the start of the SHA-256 of the weights (in the file names inside `--out`, after an `@`): after training again, `evaluate.py` measures the new weights instead of reusing the old results, which stay in the folder. The file is about 45 MB, so it is git-ignored; the Docker image does not contain it either (mount `models/` or use `OWN_MODEL_URL`). The weights of the first training run (below) are on Hugging Face with a model card: set `OWN_MODEL_URL` to
  `https://huggingface.co/congduytran12/fgsm-rs-preact-resnet18-cifar10/resolve/main/fgsm_rs_preact_resnet18.pt` and `OWN_MODEL_SHA256` to
  `63598e63a56b413ae404f813729ead14676203be753e173b8786aef59d6ffac6`.

For scale: the paper reports roughly 46% accuracy under its strongest PGD (50 steps, 10 restarts) at eps = 8/255, with about 84% clean accuracy, for this setting. A run here will not match that exactly (other hardware, seed and library versions, and AutoAttack is a stronger test than PGD), and the RobustBench models above are far more robust: they are much larger and were trained with 300M extra synthetic images. The result of one run of this repo follows.

### Result of the first training run

One run of `notebooks/train_fast_at_colab.ipynb` on a Colab T4 GPU with its default settings: FGSM from a random start, 15 epochs, eps = 8/255, seed 0, 49,000 training images (1,000 are kept out to watch the PGD accuracy). An epoch took about 38 seconds, so the training took under 10 minutes. The held-out PGD-10 accuracy rose from 23.9% after the first epoch to 47.1% after the last, with two small dips (epochs 9 and 12) and no sign of catastrophic overfitting, so the last epoch was the best one and training was not stopped. The test set was used once, for the quick check at the end of training: 79.14% clean accuracy on all 10,000 test images and 46.20% under PGD-20 (1 restart) on the first 1,000.

The table that counts is the output of the last command above (`evaluate.py`): accuracy (%) on the first 1,000 CIFAR-10 test images, Linf eps = 8/255, white-box, under FGSM and the four attacks that make up standard AutoAttack.

| Model | Clean | FGSM | APGD-CE | APGD-T | FAB-T | Square | Worst case |
|---|---|---|---|---|---|---|---|
| Standard | 94.80 | 30.50 | 0.00 | 0.00 | 0.00 | 0.30 | 0.00 |
| Own FGSM-RS PreActResNet-18 | 79.50 | 52.10 | 45.30 | 42.80 | 43.20 | 50.90 | 42.80 |

How to read it:

- **Robustness.** The standard model keeps none of the images correct under the APGD attacks, while the own model keeps 42.80% correct under all five attacks. The price is clean accuracy: 79.50% against 94.80% on these images.
- **The strongest attack decides.** "Worst case" is the same as the APGD-T column, so every image that any attack fools is also fooled by APGD-T, and 42.80% is the accuracy under the four attacks of standard AutoAttack alone. As for any attack-based number, it is an upper bound on the true robustness.
- **No sign of hidden gradients.** The gradient-free Square attack (50.90%) and the single-step FGSM (52.10%) leave more images correct than the iterated gradient attacks (42.80% to 45.30%). If it were the other way round, the model would probably be hiding its gradients instead of being robust.
- **Not the paper's test.** The roughly 46% above is for PGD with 50 steps and 10 restarts; the 46.20% in this run is PGD-20 with one restart, a weaker attack, so the two are not comparable. The AutoAttack figure (42.80%) is the one to quote. Clean accuracy is about 5 points below the paper's roughly 84%; the reason was not looked into.
- **How firm it is.** One run, one seed, 1,000 images: a 95% interval is about +/-3 points for the figures in the 40s and 50s (+/-2.5 near 80%), so small differences, for example between APGD-T and FAB-T, should not be read into. The gap between the two models is far outside that range.

The weights of this run are not in the repository (the file is git-ignored) but on Hugging Face, with a model card: [congduytran12/fgsm-rs-preact-resnet18-cifar10](https://huggingface.co/congduytran12/fgsm-rs-preact-resnet18-cifar10) (44,753,457 bytes, SHA-256 `63598e63a56b413ae404f813729ead14676203be753e173b8786aef59d6ffac6`). To see the model in the demo, set `OWN_MODEL_URL` and `OWN_MODEL_SHA256` as described under "Using the model" above, or train it again (about 10 minutes on a Colab T4) and put the file into `models/`.

<details>
<summary>Per-epoch log (15 epochs)</summary>

"Held-out" means the 1,000 training images that were kept out of the training; "adversarial acc." is the accuracy on the FGSM-RS images the model is trained on during the epoch.

| Epoch | Train loss | Adversarial acc. (%) | Held-out clean (%) | Held-out PGD-10 (%) | Seconds |
|---|---|---|---|---|---|
| 1 | 2.141 | 19.2 | 39.2 | 23.9 | 37.3 |
| 2 | 1.927 | 27.2 | 43.1 | 28.1 | 36.5 |
| 3 | 1.819 | 31.1 | 50.1 | 30.3 | 38.3 |
| 4 | 1.726 | 34.4 | 55.9 | 30.6 | 39.3 |
| 5 | 1.658 | 36.7 | 57.5 | 33.3 | 38.4 |
| 6 | 1.622 | 38.2 | 57.8 | 34.6 | 38.8 |
| 7 | 1.578 | 39.9 | 59.6 | 34.9 | 38.7 |
| 8 | 1.529 | 41.9 | 65.5 | 37.6 | 38.6 |
| 9 | 1.489 | 43.2 | 65.2 | 37.3 | 38.6 |
| 10 | 1.446 | 45.0 | 67.3 | 37.9 | 38.6 |
| 11 | 1.395 | 46.5 | 69.9 | 40.3 | 38.7 |
| 12 | 1.345 | 48.3 | 69.8 | 39.6 | 38.7 |
| 13 | 1.279 | 50.7 | 74.2 | 42.7 | 38.6 |
| 14 | 1.201 | 53.4 | 77.6 | 44.6 | 38.7 |
| 15 | 1.108 | 56.9 | 79.7 | 47.1 | 38.7 |

</details>

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use small stand-in networks and tiny random data on a CPU, so they check the attack code, the training loop, the output format and the UI wiring, not the pre-trained models and not what a real training run reaches. The GPU and mixed-precision path is only exercised by a real run (see the notebook); the step that takes a gradient again after an overflow is tested with a stand-in that imitates the overflow.

## Technical Details

### Dependencies

- `gradio`: Web interface
- `torch`: Deep learning framework
- `torchvision`: Image transformations
- `robustbench`: Pre-trained robust models
- `autoattack`: Advanced adversarial attack library

### Attack Parameters

- **Epsilon Range**: 0 - 26 in 1/255 steps (up to about 0.10)
- **Default Epsilon**: 8/255 ≈ 0.031 (the usual CIFAR-10 L-inf budget)
- **Step Size**: 1/255 (one pixel level)
- **Threat Model**: Linf (infinity norm)
- **Target Dataset**: CIFAR-10
- **Attack Speed**: FGSM is near-instant; AutoAttack variants take longer (seconds on GPU, more on CPU and for the large models)

## Docker Hub

The application is available on Docker Hub:
```bash
docker pull congduytran12/adversarial-training-demo
```

[View on Docker Hub](https://hub.docker.com/r/congduytran12/adversarial-training-demo)

## References

- [RobustBench: A standardized adversarial robustness benchmark](https://robustbench.github.io/)
- [AutoAttack: Reliable adversarial robustness evaluation](https://github.com/fra31/auto-attack)
- [Carmon et al., 2019 - Unlabeled Data Improves Adversarial Robustness](https://arxiv.org/abs/1905.13736)
- [Goodfellow et al., 2014 - Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)
- [Wong, Rice and Kolter, 2020 - Fast is better than free: Revisiting adversarial training](https://arxiv.org/abs/2001.03994)
- [Andriushchenko and Flammarion, 2020 - Understanding and Improving Fast Adversarial Training](https://arxiv.org/abs/2007.02617)

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## Acknowledgments

- RobustBench team for the robust model repository
- Gradio for the interactive interface framework
- PyTorch community for the deep learning tools

---

**Note**: Every run compares against the Standard model, so the first run downloads it, and each RobustBench model is downloaded when you first select it. The Standard and WRN-82-8 models are a few hundred MB; the two WRN-94-16 models are over 1 GB each, so the first run on one of them can take a while. The models trained here are read from `MODEL_DIR` (or fetched once from `OWN_MODEL_URL`, about 45 MB).
