import argparse
from pathlib import Path
import time

import numpy as np
import jittor as jt
from jittor import nn

from data import DummyVideoDataset
from diffusion import GaussianDiffusion
from models import MedSoraJT, MedSoraJTConfig
from utils import load_config


def build_model(cfg) -> MedSoraJT:
    return MedSoraJT(
        MedSoraJTConfig(
            image_size=cfg.model.image_size,
            num_frames=cfg.model.num_frames,
            latent_num_frames=getattr(cfg.model, "latent_num_frames", min(4, cfg.model.num_frames)),
            latent_num_all=getattr(cfg.model, "latent_num_all", cfg.model.num_frames),
            in_channels=cfg.model.in_channels,
            hidden_size=cfg.model.hidden_size,
            depth=cfg.model.depth,
            patch_size=cfg.model.patch_size,
            strip_size=getattr(cfg.model, "strip_size", cfg.model.patch_size),
            learn_sigma=cfg.model.learn_sigma,
            dt_rank=getattr(cfg.model, "dt_rank", 16),
            d_state=getattr(cfg.model, "d_state", 16),
            use_image_num=getattr(cfg.model, "use_image_num", 8),
            use_covariance=getattr(cfg.model, "use_covariance", True),
            use_local_attention=getattr(cfg.model, "use_local_attention", False),
            use_local_cov=getattr(cfg.model, "use_local_cov", False),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", help="Optional YAML overriding configs/default.yaml")
    parser.add_argument("--cpu", action="store_true", help="Run on CPU for debugging")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.steps_per_epoch is not None:
        cfg.train.steps_per_epoch = args.steps_per_epoch
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size

    jt.set_global_seed(cfg.seed)
    jt.flags.use_cuda = 0 if args.cpu else int(cfg.use_cuda)

    results_dir = Path(cfg.train.results_dir)
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg)
    diffusion = GaussianDiffusion(
        num_timesteps=cfg.diffusion.num_timesteps,
        beta_schedule=cfg.diffusion.beta_schedule,
    )
    opt = nn.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    print(f"Jittor use_cuda={jt.flags.use_cuda}, parameters={sum(np.prod(p.shape) for p in model.parameters()):,}")
    global_step = 0
    for epoch in range(cfg.train.epochs):
        model.train()
        dataset = DummyVideoDataset(
            batch_size=cfg.train.batch_size,
            num_frames=cfg.model.num_frames,
            in_channels=cfg.model.in_channels,
            image_size=cfg.model.image_size,
            steps_per_epoch=cfg.train.steps_per_epoch,
            seed=cfg.seed + epoch,
        )
        start = time.time()
        for step, x in enumerate(dataset, start=1):
            t_np = np.random.randint(
                0, diffusion.num_timesteps, size=(cfg.train.batch_size,), dtype=np.int32
            )
            losses = diffusion.training_losses(model, x, jt.array(t_np))
            loss = losses["loss"]
            opt.step(loss)
            global_step += 1

            if global_step % cfg.train.log_every == 0:
                jt.sync_all()
                elapsed = max(time.time() - start, 1e-6)
                print(
                    f"epoch={epoch} step={global_step} "
                    f"loss={float(loss.data):.6f} steps/s={step / elapsed:.2f}"
                )

            if global_step % cfg.train.ckpt_every == 0:
                path = ckpt_dir / f"{global_step:07d}.pkl"
                model.save(str(path))
                print(f"saved checkpoint: {path}")

    final_path = ckpt_dir / "latest.pkl"
    model.save(str(final_path))
    print(f"done, latest checkpoint: {final_path}")


if __name__ == "__main__":
    main()
