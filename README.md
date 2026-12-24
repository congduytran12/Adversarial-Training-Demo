# Adversarial Training Demo

[![tests](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Adversarial-Training-Demo/actions/workflows/lint.yml)

**Live demo:** https://huggingface.co/spaces/congduytran12/ml-demos (Adversarial attacks tab; free shared hardware: the first run downloads the model weights, and strong attacks are slow).

An interactive Gradio-based demonstration comparing standard neural networks against adversarially-trained robust models under attack. This project uses [RobustBench](https://github.com/RobustBench/robustbench) to showcase how adversarial training improves model resilience against adversarial attacks.

## Overview

This demo implements multiple adversarial attack methods including **FGSM** and **AutoAttack** to generate adversarial examples. Users can compare a standard model against various state-of-the-art robust models:

- **Standard model**: RobustBench's standard WideResNet-28-10, trained on clean images only
- **Robust Models**: Multiple adversarially-trained models from the RobustBench leaderboard:
  - Bartoldson2024 WRN-94-16
  - Amini2024 MeanSparse WRN-94-16
  - Bartoldson2024 WRN-82-8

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
2. **Select Robust Model**: Choose from multiple state-of-the-art robust models
3. **Select Attack Method**: Choose between FGSM (fast) or AutoAttack variants (stronger but slower). On a CPU a warning appears under the menu as soon as you pick a slow one
4. **Choose the model to attack**: by default the attack is computed on the selected robust model itself (*white-box*), which is the meaningful robustness test. Choose the *standard* model to attack that one instead and then show the image to the robust model (a transfer attack, a weak test for the robust model)
5. **Adjust Attack Strength**: Use the epsilon slider, counted in 1/255 steps (0 to 26, default 8: the usual CIFAR-10 budget 8/255 ≈ 0.031), to control perturbation intensity
6. **Run Attack**: Click the button to generate the adversarial example
7. **Compare Results**: View the original (the 32×32 image the models actually see) next to the attacked image and the noise, and the predictions from both standard and robust models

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
- `epsilon`: Attack strength in 1/255 steps (0 - 26, default 8 ≈ 0.031)
- Noise amplification: 50x for visualization
- Image size: 32×32 (CIFAR-10 standard)
- Attack methods: FGSM, APGD-CE, APGD-DLR, FAB, Square, APGD-T, FAB-T

## Project Structure

```
Adversarial-Training-Demo/
├── app.py              # Main Gradio application
├── evaluate.py         # Clean and robust accuracy of all models (options, resumable) -> evaluation_result.csv / .md
├── examples/           # Eight CIFAR-10 test images offered as one-click examples
├── tools/              # make_examples.py: add the missing example images, or check them against CIFAR-10
├── notebooks/          # evaluate_colab.ipynb: run the evaluation on a Colab GPU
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

How to read it: with only 200 images the error is about +/-3 points, so the order of the three robust models is not settled. The "Worst case" column covers only these three attacks, so it is an upper bound on true robustness: the published AutoAttack numbers above (full test set, stronger attacks) are lower. MeanSparse is expected to look better here than under an attack that works around it (see the note above). Use `--n 1000` and all seven attacks for a firmer comparison.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use small stand-in networks, so they check the attack code, the output format and the UI wiring, not the pre-trained models.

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

**Note**: The first run downloads the pre-trained models when you first select them. The Standard and WRN-82-8 models are a few hundred MB; the two WRN-94-16 models are over 1 GB each, so the first run can take a while.
