from dataclasses import dataclass
import math
from typing import List

import numpy as np
import jittor as jt
from jittor import Module, nn, init

from .mamba_block import MambaBlock
from .utils import spiral


def modulate(x, shift, scale):
    if scale.shape[0] == x.shape[0]:
        return x * (1 + scale.reshape((scale.shape[0], 1, scale.shape[1]))) + shift.reshape(
            (shift.shape[0], 1, shift.shape[1])
        )
    b = scale.shape[0]
    f = x.shape[0] // b
    x = x.reshape((b, f, x.shape[1], x.shape[2]))
    x = x * (1 + scale.reshape((b, 1, 1, scale.shape[1]))) + shift.reshape((b, 1, 1, shift.shape[1]))
    return x.reshape((b * f, x.shape[2], x.shape[3]))


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1).astype("float32")


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class PatchEmbed(Module):
    def __init__(self, img_size=16, patch_size=2, stride=2, in_chans=16, embed_dim=512, norm_layer=None, flatten=True):
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
        self.grid_size = (
            (self.img_size[0] - self.patch_size[0]) // stride + 1,
            (self.img_size[1] - self.patch_size[1]) // stride + 1,
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=self.patch_size, stride=stride)
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def execute(self, x):
        b, c, h, w = x.shape
        assert h == self.img_size[0] and w == self.img_size[1]
        x = self.proj(x)
        if self.flatten:
            x = x.reshape((b, x.shape[1], x.shape[2] * x.shape[3])).transpose((0, 2, 1))
        if self.norm is not None:
            x = self.norm(x)
        return x


class TimestepEmbed(Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        self.fc1 = nn.Linear(frequency_embedding_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = jt.array(
            np.exp(-math.log(max_period) * np.arange(half, dtype=np.float32) / half).astype("float32")
        )
        args = t.reshape((-1, 1)).float32() * freqs.reshape((1, -1))
        embedding = jt.concat([jt.cos(args), jt.sin(args)], dim=-1)
        if dim % 2:
            embedding = jt.concat([embedding, jt.zeros((embedding.shape[0], 1))], dim=-1)
        return embedding

    def execute(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.fc2(nn.silu(self.fc1(t_freq)))


class FinalLayer(Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.ada_fc = nn.Linear(hidden_size, 2 * hidden_size)

    def execute(self, x, c):
        shift, scale = jt.chunk(self.ada_fc(nn.silu(c)), 2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


@dataclass
class MedSoraJTConfig:
    image_size: int = 32
    num_frames: int = 6
    latent_num_frames: int = 4
    latent_num_all: int = 6
    in_channels: int = 4
    hidden_size: int = 128
    depth: int = 4
    patch_size: int = 2
    strip_size: int = 2
    learn_sigma: bool = False
    dt_rank: int = 16
    d_state: int = 16
    use_image_num: int = 8
    use_covariance: bool = True
    use_local_attention: bool = False
    use_local_cov: bool = False


class MedSoraJT(Module):
    def __init__(self, cfg: MedSoraJTConfig):
        self.cfg = cfg
        self.learn_sigma = cfg.learn_sigma
        self.depth = cfg.depth
        self.in_channels = cfg.in_channels
        self.out_channels = cfg.in_channels * 2 if cfg.learn_sigma else cfg.in_channels
        self.patch_size = cfg.patch_size
        self.input_size = cfg.image_size
        self.use_image_num = cfg.use_image_num
        self.use_covariance = cfg.use_covariance
        self.use_local_attention = cfg.use_local_attention
        self.latent_num_frames = cfg.latent_num_frames
        self.latent_num_all = cfg.latent_num_all
        self.use_local_cov = cfg.use_local_cov

        self.x_embedder = PatchEmbed(cfg.image_size, cfg.patch_size, cfg.strip_size, cfg.in_channels, cfg.hidden_size)
        self.t_embedder = TimestepEmbed(cfg.hidden_size)
        pos = get_2d_sincos_pos_embed(cfg.hidden_size, int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed = jt.array(pos.reshape((1, self.x_embedder.num_patches, cfg.hidden_size))).stop_grad()

        frame_order_list, frame_original_order_indexes_list = spiral(
            self.latent_num_all, int(self.input_size / self.patch_size)
        )
        self.block_names: List[str] = []
        for i in range(cfg.depth):
            name = f"block_{i}"
            block = MambaBlock(
                frame_token_list=frame_order_list[(2 * i) % len(frame_order_list)],
                frame_token_list_reversal=frame_order_list[(2 * i) % len(frame_order_list) + 1],
                frame_origina_list=frame_original_order_indexes_list[(2 * i) % len(frame_order_list)],
                frame_origina_list_reversal=frame_original_order_indexes_list[(2 * i) % len(frame_order_list) + 1],
                D_dim=cfg.hidden_size,
                E_dim=cfg.hidden_size * 2,
                dim_inner=cfg.hidden_size * 2,
                dt_rank=cfg.dt_rank,
                d_state=cfg.d_state,
                use_local_attention=cfg.use_local_attention,
            )
            setattr(self, name, block)
            self.block_names.append(name)
        self.final_layer = FinalLayer(cfg.hidden_size, cfg.patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        for name in self.block_names:
            block = getattr(self, name)
            init.zero_(block.ada_fc.weight)
            if block.ada_fc.bias is not None:
                init.zero_(block.ada_fc.bias)
            if block.use_local_attention:
                init.zero_(block.query_matrix.weight)
                init.zero_(block.key_matrix.weight)
                init.zero_(block.value_matrix.weight)
        init.zero_(self.final_layer.ada_fc.weight)
        if self.final_layer.ada_fc.bias is not None:
            init.zero_(self.final_layer.ada_fc.bias)
        init.zero_(self.final_layer.linear.weight)
        if self.final_layer.linear.bias is not None:
            init.zero_(self.final_layer.linear.bias)

    def unpatchify(self, x):
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape((x.shape[0], h, w, p, p, c))
        x = x.transpose((0, 5, 1, 3, 2, 4))
        return x.reshape((x.shape[0], c, h * p, w * p))

    def execute(self, x, t, frame_space=None):
        b, f, c, h, w = x.shape
        x = x.reshape((b * f, c, h, w))
        x = self.x_embedder(x) + self.pos_embed
        x = x.reshape((b, f, x.shape[1], x.shape[2]))
        cond = self.t_embedder(t)

        block_attention_list = []
        local_attention_list = []
        wh = int(self.input_size / self.patch_size)
        for name in self.block_names:
            block = getattr(self, name)
            x, local_x = block(
                x=x,
                c=cond,
                WH=wh,
                frame_space=frame_space,
                use_local_cov=self.use_local_cov,
            )
            block_attention_list.append(x[:, 0:self.latent_num_frames, :, :])
            if local_x is not None:
                local_attention_list.append(local_x[:, 0:self.latent_num_frames, :, :])

        x = x.reshape((b * f, x.shape[2], x.shape[3]))
        x = self.final_layer(x, cond)
        x = self.unpatchify(x)
        x = x.reshape((b, f, x.shape[1], x.shape[2], x.shape[3]))
        return (
            x,
            frame_space,
            block_attention_list,
            local_attention_list,
            self.use_covariance,
            self.use_local_attention,
        )

    def forward_with_cfg(self, x, t, frame_space=None, cfg_scale=1.0):
        half = x[: len(x) // 2]
        combined = jt.concat([half, half], dim=0)
        model_out = self.execute(combined, t, frame_space)[0]
        eps, rest = model_out[:, :, : self.in_channels], model_out[:, :, self.in_channels :]
        cond_eps, uncond_eps = jt.chunk(eps, 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = jt.concat([half_eps, half_eps], dim=0)
        return jt.concat([eps, rest], dim=2)
