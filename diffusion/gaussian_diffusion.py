import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import jittor as jt


def _linear_betas(num_timesteps: int) -> np.ndarray:
    scale = 1000.0 / num_timesteps
    return np.linspace(scale * 0.0001, scale * 0.02, num_timesteps, dtype=np.float64)


def _cosine_betas(num_timesteps: int, max_beta: float = 0.999) -> np.ndarray:
    def alpha_bar(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = []
    for i in range(num_timesteps):
        t1 = i / num_timesteps
        t2 = (i + 1) / num_timesteps
        betas.append(min(1.0 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas, dtype=np.float64)


def _extract(arr: np.ndarray, t: jt.Var, shape: Sequence[int]) -> jt.Var:
    values = jt.array(arr.astype("float32"))[t]
    while len(values.shape) < len(shape):
        values = values.reshape(values.shape + (1,))
    return values


class GaussianDiffusion:
    def __init__(self, num_timesteps: int = 1000, beta_schedule: str = "linear"):
        if beta_schedule == "linear":
            betas = _linear_betas(num_timesteps)
        elif beta_schedule in {"cosine", "squaredcos_cap_v2"}:
            betas = _cosine_betas(num_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.num_timesteps = int(num_timesteps)
        self.betas = betas
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        self.sqrt_alphas_cumprod = np.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - alphas_cumprod)

    def q_sample(self, x_start: jt.Var, t: jt.Var, noise: Optional[jt.Var] = None) -> jt.Var:
        if noise is None:
            noise = jt.randn(x_start.shape)
        return (
            _extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def training_losses(self, model, x_start: jt.Var, t: jt.Var) -> Dict[str, jt.Var]:
        noise = jt.randn(x_start.shape)
        x_t = self.q_sample(x_start, t, noise)
        pred = model(x_t, t)
        if isinstance(pred, tuple):
            pred = pred[0]
        if pred.shape[2] == x_start.shape[2] * 2:
            pred = pred[:, :, : x_start.shape[2], :, :]
        mse = (pred - noise) * (pred - noise)
        return {"loss": mse.mean(), "pred": pred, "target": noise}

    def p_sample_loop(self, model, shape: Tuple[int, ...], steps: int = 25) -> jt.Var:
        """A compact DDIM-like sampler for quick qualitative checks."""
        x = jt.randn(shape)
        indices = np.linspace(self.num_timesteps - 1, 0, steps, dtype=np.int32)
        for i, idx in enumerate(indices):
            t = jt.array(np.full((shape[0],), int(idx), dtype=np.int32))
            eps = model(x, t)
            if isinstance(eps, tuple):
                eps = eps[0]
            if eps.shape[2] == shape[2] * 2:
                eps = eps[:, :, : shape[2], :, :]
            alpha = float(self.sqrt_alphas_cumprod[idx])
            sigma = float(self.sqrt_one_minus_alphas_cumprod[idx])
            x0 = (x - sigma * eps) / max(alpha, 1e-6)
            if i == len(indices) - 1:
                x = x0
            else:
                next_idx = int(indices[i + 1])
                next_alpha = float(self.sqrt_alphas_cumprod[next_idx])
                next_sigma = float(self.sqrt_one_minus_alphas_cumprod[next_idx])
                x = next_alpha * x0 + next_sigma * eps
            jt.sync_all()
        return x
