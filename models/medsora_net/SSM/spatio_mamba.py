import jittor as jt

from .mamba_core import GatedFusion, Mamba2Core


def scan_permutation(x, perm):
    return x[:, perm, :]


def merge_permutation(x, perm):
    return x[:, perm, :]


def cross_scan(x, order, order_reversal):
    return jt.stack([scan_permutation(x, order), scan_permutation(x, order_reversal)], dim=1)


def cross_merge(y, origina, origina_reversal):
    return merge_permutation(y[:, 0], origina) + merge_permutation(y[:, 1], origina_reversal)


class Mamba2(Mamba2Core):
    def __init__(
        self,
        *args,
        frame_token_list=None,
        frame_token_list_reversal=None,
        frame_origina_list=None,
        frame_origina_list_reversal=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.frame_token_list = frame_token_list or []
        self.frame_token_list_reversal = frame_token_list_reversal or []
        self.frame_origina_list = frame_origina_list or []
        self.frame_origina_list_reversal = frame_origina_list_reversal or []
        self.gated_fusion = GatedFusion(self.d_model)

    def execute(self, u, frame_num, WH, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
        batch = u.shape[0]
        hidden = u.shape[-1]
        zxbcdt = self.in_proj(u)
        A = -jt.exp(self.A_log.float32())

        xz_fw = zxbcdt.reshape((batch, frame_num, WH, WH, zxbcdt.shape[-1]))
        xz_fw = xz_fw.transpose((0, 2, 1, 3, 4)).reshape((batch * WH, frame_num * WH, zxbcdt.shape[-1]))
        xz_fw_list = cross_scan(xz_fw, self.frame_token_list, self.frame_token_list_reversal)
        out1 = self._execute_projected(xz_fw_list[:, 0], A)
        out2 = self._execute_projected(xz_fw_list[:, 1], A)
        out_fw = jt.stack([out1, out2], dim=1)
        out_fw = cross_merge(out_fw, self.frame_origina_list, self.frame_origina_list_reversal)
        out_fw = out_fw.reshape((batch, WH, frame_num, WH, hidden)).transpose((0, 2, 1, 3, 4))

        xz_fh = zxbcdt.reshape((batch, frame_num, WH, WH, zxbcdt.shape[-1]))
        xz_fh = xz_fh.transpose((0, 3, 1, 2, 4)).reshape((batch * WH, frame_num * WH, zxbcdt.shape[-1]))
        xz_fh_list = cross_scan(xz_fh, self.frame_token_list, self.frame_token_list_reversal)
        out3 = self._execute_projected(xz_fh_list[:, 0], A)
        out4 = self._execute_projected(xz_fh_list[:, 1], A)
        out_fh = jt.stack([out3, out4], dim=1)
        out_fh = cross_merge(out_fh, self.frame_origina_list, self.frame_origina_list_reversal)
        out_fh = out_fh.reshape((batch, WH, frame_num, WH, hidden)).transpose((0, 2, 3, 1, 4))

        return self.gated_fusion(out_fw, out_fh)

    def _execute_projected(self, zxbcdt, A):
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
            from .mamba_core import rms_norm_gated

            y = rms_norm_gated(y, z, self.norm_weight, self.norm_eps, self.norm_before_gate)
        else:
            from jittor import nn

            y = y * nn.silu(z)
        if d_mlp > 0:
            from jittor import nn

            y = jt.concat([nn.silu(z0) * x0, y], dim=-1)
        return self.out_proj(y)

