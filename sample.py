import argparse
from pathlib import Path

import numpy as np
import jittor as jt

from diffusion import GaussianDiffusion
from train import build_model
from utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg.sample.steps = args.steps
    jt.set_global_seed(cfg.seed)
    jt.flags.use_cuda = 0 if args.cpu else int(cfg.use_cuda)

    model = build_model(cfg)
    if args.ckpt:
        model.load(args.ckpt)
    model.eval()

    diffusion = GaussianDiffusion(
        num_timesteps=cfg.diffusion.num_timesteps,
        beta_schedule=cfg.diffusion.beta_schedule,
    )
    shape = (
        cfg.sample.batch_size,
        cfg.model.num_frames,
        cfg.model.in_channels,
        cfg.model.image_size,
        cfg.model.image_size,
    )
    video = diffusion.p_sample_loop(model, shape, steps=cfg.sample.steps)
    out_dir = Path(cfg.sample.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sample_latents.npy"
    np.save(out_path, video.data)
    print(f"saved latent video tensor {tuple(video.shape)} to {out_path}")


if __name__ == "__main__":
    main()

