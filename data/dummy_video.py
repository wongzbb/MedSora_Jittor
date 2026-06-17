from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
import jittor as jt


@dataclass
class DummyVideoDataset:
    """Small synthetic latent-video stream for smoke tests.

    The original PyTorch project expects VAE latents with shape
    (batch, frames, channels, height, width). This generator produces the same
    shape without downloading medical datasets or pretrained VAE/RAFT weights.
    """

    batch_size: int
    num_frames: int
    in_channels: int
    image_size: int
    steps_per_epoch: int
    seed: int = 25126

    def __iter__(self) -> Iterator[jt.Var]:
        rng = np.random.default_rng(self.seed)
        shape: Tuple[int, int, int, int, int] = (
            self.batch_size,
            self.num_frames,
            self.in_channels,
            self.image_size,
            self.image_size,
        )
        for _ in range(self.steps_per_epoch):
            base = rng.standard_normal(shape).astype("float32")
            trend = np.linspace(-1.0, 1.0, self.num_frames, dtype="float32")
            base += trend.reshape(1, self.num_frames, 1, 1, 1)
            yield jt.array(base)

