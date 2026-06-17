import math

import jittor as jt
from jittor import Module, nn

from .SSM.spatio_mamba import Mamba2 as spatio_mamba
from .SSM.temporal_mamba import Mamba2 as temporal_mamba


def modulate1(x, shift, scale, B, F, WH, D):
    x = x.reshape((B, F, WH * WH, D))
    x = x * (1 + scale.reshape((B, 1, 1, D))) + shift.reshape((B, 1, 1, D))
    return x.reshape((B * F, WH * WH, D))


def modulate_gate(x, gate, B, F, WH, D):
    x = x.reshape((B, F, WH * WH, D))
    x = gate.reshape((B, 1, 1, D)) * x
    return x.reshape((B * F, WH * WH, D))


def modulate2(x, shift, scale, B, F, WH, D):
    x = x.reshape((B, WH * WH, F, D))
    x = x * (1 + scale.reshape((B, 1, 1, D))) + shift.reshape((B, 1, 1, D))
    return x.reshape((B * WH * WH, F, D))


def modulate_f(x, gate, B, F, WH, D):
    x = x.reshape((B, WH * WH, F, D))
    x = gate.reshape((B, 1, 1, D)) * x
    return x.reshape((B * WH * WH, F, D))


def modulate(x, shift, scale):
    return x * (1 + scale.reshape((scale.shape[0], 1, scale.shape[1]))) + shift.reshape(
        (shift.shape[0], 1, shift.shape[1])
    )


class LocalAttention(Module):
    """Windowed local attention matching the original local_attention use.

    The PyTorch dependency attends within the current window and one neighbor on
    each side. This pure Jittor implementation keeps the same window policy.
    """

    def __init__(self, dim, window_size=8, look_backward=1, look_forward=1):
        self.dim = dim
        self.window_size = window_size
        self.look_backward = look_backward
        self.look_forward = look_forward

    def execute(self, q, k, v):
        _, length, dim = q.shape
        outs = []
        scale = 1.0 / math.sqrt(dim)
        for start in range(0, length, self.window_size):
            end = min(start + self.window_size, length)
            ctx_start = max(0, start - self.look_backward * self.window_size)
            ctx_end = min(length, end + self.look_forward * self.window_size)
            q_i = q[:, start:end, :]
            k_i = k[:, ctx_start:ctx_end, :]
            v_i = v[:, ctx_start:ctx_end, :]
            attn = nn.softmax(jt.matmul(q_i, k_i.transpose((0, 2, 1))) * scale, dim=-1)
            outs.append(jt.matmul(attn, v_i))
        return jt.concat(outs, dim=1)


class MambaBlock(Module):
    def __init__(
        self,
        D_dim,
        E_dim,
        dt_rank,
        dim_inner,
        d_state,
        frame_token_list,
        frame_token_list_reversal,
        frame_origina_list,
        frame_origina_list_reversal,
        use_local_attention,
    ):
        self.D_dim = D_dim
        self.E_dim = E_dim
        self.dt_rank = dt_rank
        self.frame_token_list = frame_token_list
        self.frame_token_list_reversal = frame_token_list_reversal
        self.frame_origina_list = frame_origina_list
        self.frame_origina_list_reversal = frame_origina_list_reversal
        self.use_local_attention = use_local_attention

        self.norm1 = nn.LayerNorm(D_dim)
        self.norm2 = nn.LayerNorm(D_dim)
        self.norm3 = nn.LayerNorm(D_dim)

        self.mamba_hw = spatio_mamba(
            d_model=D_dim,
            d_state=d_state,
            d_conv=4,
            expand=2,
            frame_token_list=self.frame_token_list,
            frame_token_list_reversal=self.frame_token_list_reversal,
            frame_origina_list=self.frame_origina_list,
            frame_origina_list_reversal=self.frame_origina_list_reversal,
        )
        self.mamba_f = temporal_mamba(
            d_model=D_dim,
            d_state=d_state,
            d_conv=4,
            expand=2,
        )

        self.ada_fc = nn.Linear(D_dim, D_dim * 9)

        if self.use_local_attention:
            self.query_matrix = nn.Linear(D_dim, D_dim, bias=False)
            self.key_matrix = nn.Linear(D_dim, D_dim, bias=False)
            self.value_matrix = nn.Linear(D_dim, D_dim, bias=False)
            self.local_attention = LocalAttention(
                dim=D_dim,
                window_size=8,
                look_backward=1,
                look_forward=1,
            )

    def execute(self, x, c, WH, frame_space=None, use_local_cov=False):
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mamba,
            scale_mamba,
            gate_mamba,
            shift_f,
            scale_f,
            gate_f,
        ) = jt.chunk(self.ada_fc(nn.silu(c)), 9, dim=1)

        B, F, _, D = x.shape

        if self.use_local_attention:
            x = x.reshape((B * F, WH * WH, D))
            att_skip = x
            x = modulate1(self.norm1(x), shift_msa, scale_msa, B, F, WH, D)
            q_x = self.query_matrix(x)
            k_x = self.key_matrix(x)
            v_x = self.value_matrix(x)
            x = self.local_attention(q_x, k_x, v_x)
            x = att_skip + modulate_gate(x, gate_msa, B, F, WH, D)
        else:
            x = x.reshape((B * F, WH * WH, D))

        x = x.reshape((B, F * WH * WH, D))
        mamba_skip_hw = x
        x = modulate(self.norm2(x), shift_mamba, scale_mamba)
        x = self.mamba_hw(x, frame_num=F, WH=WH)
        x = x.reshape((B, F * WH * WH, D))
        x = mamba_skip_hw + gate_mamba.reshape((B, 1, D)) * x

        if use_local_cov:
            local_x = x.reshape((B, F, WH * WH, D))
        else:
            local_x = None

        x = x.reshape((B, F, WH, WH, D)).transpose((0, 2, 3, 1, 4))
        x = x.reshape((B * WH * WH, F, D))
        mamba_skip_f = x
        x = modulate2(self.norm3(x), shift_f, scale_f, B, F, WH, D)
        x = self.mamba_f(x)
        x = mamba_skip_f + modulate_f(x, gate_f, B, F, WH, D)
        x = x.reshape((B, WH, WH, F, D)).transpose((0, 3, 1, 2, 4))
        x = x.reshape((B, F, WH * WH, D))

        return x, local_x

