import math

import numpy as np
import jittor as jt
from jittor import Module, nn, init


def inverse_softplus_np(x):
    return x + np.log(-np.expm1(-x))


def rms_norm_gated(y, z, weight, eps=1e-5, norm_before_gate=False):
    if norm_before_gate:
        denom = jt.sqrt((y * y).mean(dim=-1, keepdims=True) + eps)
        y = y / denom * weight.reshape((1, 1, -1))
        return y * nn.silu(z)
    y = y * nn.silu(z)
    denom = jt.sqrt((y * y).mean(dim=-1, keepdims=True) + eps)
    return y / denom * weight.reshape((1, 1, -1))


class GatedFusion(Module):
    def __init__(self, feature_dim):
        self.gate_F1 = nn.Linear(feature_dim, feature_dim)
        self.gate_F2 = nn.Linear(feature_dim, feature_dim)

    def execute(self, f1, f2):
        gate_f1 = self.gate_F1(f1).sigmoid()
        gate_f2 = self.gate_F2(f2).sigmoid()
        return gate_f1 * f1 + gate_f2 * f2


class Mamba2Core(Module):
    """Pure Jittor Mamba2 path matching the original fused-kernel contract.

    The PyTorch project calls mamba_split_conv1d_scan_combined. This module keeps
    the same projection split, depthwise causal convolution, dt/A/B/C scan,
    RMSNorm-gate, and output projection, but implements the scan with Jittor
    tensor operations so it does not depend on Triton or mamba_ssm.
    """

    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,
        d_ssm=None,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        chunk_size=256,
        use_mem_eff_path=True,
        **kwargs,
    ):
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = self.expand * self.d_model
        self.headdim = headdim
        self.d_ssm = self.d_inner if d_ssm is None else d_ssm
        self.ngroups = ngroups
        assert self.ngroups == 1, "The original MedSora config uses ngroups=1."
        assert self.d_ssm % self.headdim == 0
        self.nheads = self.d_ssm // self.headdim
        self.D_has_hdim = D_has_hdim
        self.rmsnorm = rmsnorm
        self.norm_before_gate = norm_before_gate
        self.dt_limit = dt_limit
        self.activation = "silu"
        self.chunk_size = chunk_size
        self.use_mem_eff_path = use_mem_eff_path

        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias)

        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=d_conv,
            groups=conv_dim,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        if self.conv_init is not None:
            init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)

        dt = np.exp(
            np.random.rand(self.nheads).astype("float32") * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = np.clip(dt, dt_init_floor, None).astype("float32")
        self.dt_bias = jt.array(inverse_softplus_np(dt).astype("float32"))

        A = np.random.uniform(A_init_range[0], A_init_range[1], size=(self.nheads,)).astype("float32")
        self.A_log = jt.array(np.log(A).astype("float32"))
        self.D = init.one((self.d_ssm if self.D_has_hdim else self.nheads,), "float32")
        if self.rmsnorm:
            self.norm_weight = init.one((self.d_ssm,), "float32")
            self.norm_eps = 1e-5

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def _causal_conv1d(self, xbc):
        # xbc: (B, L, D). Conv1d padding=d_conv-1 produces causal + future tail;
        # the fused causal_conv1d path returns the first L positions.
        length = xbc.shape[1]
        y = self.conv1d(xbc.transpose((0, 2, 1))).transpose((0, 2, 1))
        y = y[:, :length, :]
        return nn.silu(y)

    def _scan(self, x, dt, A, B, C):
        batch, length, _ = x.shape
        h, p, n = self.nheads, self.headdim, self.d_state
        x = x.reshape((batch, length, h, p))
        B = B.reshape((batch, length, n))
        C = C.reshape((batch, length, n))
        dt = nn.softplus(dt + self.dt_bias.reshape((1, 1, h)))
        if self.dt_limit != (0.0, float("inf")):
            lo, hi = self.dt_limit
            dt = jt.maximum(dt, lo)
            if hi != float("inf"):
                dt = jt.minimum(dt, hi)

        state = jt.zeros((batch, h, p, n), dtype=x.dtype)
        outputs = []
        A = A.reshape((1, h, 1, 1))
        D = self.D.reshape((1, h, 1)) if not self.D_has_hdim else self.D.reshape((1, h, p))
        for i in range(length):
            dt_i = dt[:, i, :].reshape((batch, h, 1, 1))
            x_i = x[:, i, :, :].reshape((batch, h, p, 1))
            B_i = B[:, i, :].reshape((batch, 1, 1, n))
            C_i = C[:, i, :].reshape((batch, 1, 1, n))
            dA = jt.exp(dt_i * A)
            dBx = dt_i * B_i * x_i
            state = state * dA + dBx
            y_i = (state * C_i).sum(dim=-1)
            y_i = y_i + D * x[:, i, :, :]
            outputs.append(y_i)
        return jt.stack(outputs, dim=1).reshape((batch, length, h * p))

    def execute(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        seqlen_og = seqlen
        if seqlen is not None:
            batch_seqlen, dim = u.shape
            batch = batch_seqlen // seqlen
            u = u.reshape((batch, seqlen, dim))

        zxbcdt = self.in_proj(u)
        A = -jt.exp(self.A_log.float32())
        d_mlp = (
            zxbcdt.shape[-1]
            - 2 * self.d_ssm
            - 2 * self.ngroups * self.d_state
            - self.nheads
        ) // 2
        z0, x0, z, xbc, dt = jt.split(
            zxbcdt,
            [d_mlp, d_mlp, self.d_ssm, self.d_ssm + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )
        xbc = self._causal_conv1d(xbc)
        x, B, C = jt.split(
            xbc,
            [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )
        y = self._scan(x, dt, A, B, C)
        if self.rmsnorm:
            y = rms_norm_gated(y, z, self.norm_weight, self.norm_eps, self.norm_before_gate)
        else:
            y = y * nn.silu(z)
        if d_mlp > 0:
            y = jt.concat([nn.silu(z0) * x0, y], dim=-1)
        out = self.out_proj(y)
        if seqlen_og is not None:
            out = out.reshape((out.shape[0] * out.shape[1], out.shape[2]))
        return out

