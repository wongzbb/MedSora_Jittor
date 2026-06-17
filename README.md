# MedSora Jittor

This repository is the Jittor implementation of the original PyTorch project
[MedSora](https://github.com/wongzbb/MedSora): **Optical Flow Representation
Alignment Mamba Diffusion Model for Medical Video Generation**.

The code keeps the main MedSora diffusion interface and model layout while using
[Jittor](https://cg.cs.tsinghua.edu.cn/jittor/) as the deep learning framework.

## Highlights

- Jittor port of the MedSora video diffusion backbone.
- Jittor `MambaBlock` with spatio/temporal Mamba2 paths.
- Spiral cross-scan and cross-merge ordering for the spatio Mamba branch.
- Pure-Jittor recurrent scan over the Mamba2 `dt/A/B/C/D` state update.
- Local-attention branch matching the original MedSora block structure.
- Gaussian diffusion training loss and a compact DDIM-like sampler.

## Repository Layout

```text
configs/                         Default training/sampling config
data/                            Dataset interface
diffusion/                       Gaussian diffusion utilities
models/medsora_net/MedSora.py    MedSora backbone in Jittor
models/medsora_net/mamba_block.py
models/medsora_net/SSM/          Spatio/temporal Mamba2 modules
train.py                         Training entry
sample.py                        Sampling entry
requirements.txt                 Python dependencies
```

## Installation

Create an environment with `uv`:

```bash
uv venv .venv --python python3
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or install dependencies with pip:

```bash
pip install -r requirements.txt
```

For GPU execution, install Jittor following the official CUDA instructions if
your system needs a specific CUDA toolkit:

```bash
python -m jittor_utils.install_cuda
```

## Data Preparation

Please follow the original [MedSora](https://github.com/wongzbb/MedSora)
repository for dataset download, preprocessing, pretrained VAE weights, RAFT
weights, DINO weights, and full experimental settings.

The datasets used by the original project include:

- CholecTriplet
- Colonoscopic
- Kvasir Capsule

After preparing the data according to the original repository, update the Jittor
config files under `configs/` to point to your local dataset and checkpoint
paths.

## Training

Run training with:

```bash
python train.py --epochs 1 --steps-per-epoch 5 --batch-size 1
```

Checkpoints are written to:

```text
results/jittor_medsora/checkpoints/
```

## Sampling

After training, sample latent videos with:

```bash
python sample.py --ckpt results/jittor_medsora/checkpoints/latest.pkl --steps 10
```

The sampler writes:

```text
sample_results/jittor_medsora/sample_latents.npy
```

## Using A Custom Config

You can override `configs/default.yaml` with another YAML file and adapt it to
the dataset paths described in the original MedSora repository:

```bash
python train.py --config configs/default.yaml --epochs 1 --steps-per-epoch 10
```

For larger experiments, increase `hidden_size`, `depth`, `d_state`, image size,
frame count, and training steps according to your target setup.

## Notes

- This repository focuses on the Jittor implementation of the MedSora model and
  diffusion workflow.
- Dataset preparation and benchmark settings should follow the original MedSora
  repository.
- The original PyTorch implementation uses Triton fused Mamba kernels. This
  Jittor version implements the same Mamba2 state update in pure Jittor so it can
  run without the PyTorch `mamba_ssm` package.
