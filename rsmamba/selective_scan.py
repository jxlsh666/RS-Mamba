# Mamba-derived portions: Copyright (c) 2023, Tri Dao, Albert Gu.
# See NOTICE.md and third_party/licenses/Apache-2.0.txt for upstream terms.
"""Regime-selective Mamba block used by RS-Mamba.

The block augments Mamba's input-dependent Delta, B, and C operations with
gated residuals derived from the time-aligned context token.

Design (mirrors official Mamba block layout, with three new linear projections
of s — for Δ, for B, for C):

    x [B, L, d_model]                                  (the "deviation channel" r)
        │
        ▼  in_proj   (d_model -> 2*d_inner)
    [x_branch, z_branch] each [B, L, d_inner]
        │
        ▼  Conv1d (depthwise, kernel d_conv) on x_branch
        │  SiLU
    x_inner [B, L, d_inner]
        │
        ▼  x_proj  (d_inner -> dt_rank + 2*d_state)
    [dt_raw, B_raw, C_raw] each at appropriate dim
        │
        │  s [B, D_s]
        │       ├─► s_proj_dt  (D_s -> d_inner)   →  Δ_t = softplus(dt_raw + s_Δ)
        │       ├─► s_proj_B   (D_s -> d_state)   →  B_t = B_raw + s_B
        │       └─► s_proj_C   (D_s -> d_state)   →  C_t = C_raw + s_C
        │
        ▼  selective_scan(x_inner, Δ, A, B, C, D)
        │
    y [B, L, d_inner]
        │  * SiLU(z_branch)   (gating, standard Mamba)
        ▼
    out_proj  (d_inner -> d_model)
        │
    output [B, L, d_model]

Two scan paths are implemented:
    * ``_selective_scan_slow``: pure PyTorch O(B*L*d_inner*d_state) loop.
      Gradient-safe. Runs anywhere (Windows/CPU smoke).
    * fast path via ``mamba_ssm.ops.selective_scan_interface.selective_scan_fn``
      when available. Both produce the same result up to floating point.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _try_import_selective_scan():
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        return selective_scan_fn
    except Exception:
        return None


def _selective_scan_slow(
    x: torch.Tensor,        # [B, L, d_inner]
    dt: torch.Tensor,        # [B, L, d_inner]
    A: torch.Tensor,         # [d_inner, d_state]  (negative real)
    B: torch.Tensor,         # [B, L, d_state]
    C: torch.Tensor,         # [B, L, d_state]
    D: Optional[torch.Tensor] = None,   # [d_inner]
) -> torch.Tensor:
    """Reference selective scan in pure PyTorch."""
    B_size, L, d_inner = x.shape
    d_state = A.shape[-1]

    h = x.new_zeros(B_size, d_inner, d_state)
    ys = []
    A_b = A.unsqueeze(0)                            # [1, d_inner, d_state]
    for t in range(L):
        dt_t = dt[:, t]                              # [B, d_inner]
        x_t = x[:, t]                                # [B, d_inner]
        B_t = B[:, t]                                # [B, d_state]
        C_t = C[:, t]                                # [B, d_state]
        dt_a = dt_t.unsqueeze(-1) * A_b              # [B, d_inner, d_state]
        A_bar = torch.exp(dt_a)
        B_bar = dt_t.unsqueeze(-1) * B_t.unsqueeze(1)
        h = A_bar * h + B_bar * x_t.unsqueeze(-1)
        y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)
        ys.append(y_t)
    y = torch.stack(ys, dim=1)
    if D is not None:
        y = y + x * D
    return y


class RegimeSelectiveMamba(nn.Module):
    """Mamba block with gated context residuals on Delta, B, and C.

    Args:
        d_model: hidden dim of the input/output stream
        d_state: SSM internal state size (Mamba default 16)
        d_conv:  depthwise conv kernel
        expand:  d_inner = expand * d_model
        state_dim:  size of the regime vector s
        force_slow_scan: skip the fast Mamba kernel even if available
        s_proj_dt_init_std / s_proj_B_init_std / s_proj_C_init_std:
            initialization standard deviation for the three context residuals.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        state_dim: int = 16,
        dt_rank: Optional[int] = None,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dt_init_floor: float = 1e-4,
        bias_in: bool = False,
        bias_conv: bool = True,
        force_slow_scan: bool = False,
        s_proj_dt_init_std: float = 0.1,
        s_proj_B_init_std: float = 0.1,
        s_proj_C_init_std: float = 0.1,
        regime_inject_dt: bool = True,
        regime_inject_B: bool = True,
        regime_inject_C: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.d_model * self.expand
        self.state_dim = int(state_dim)
        self.dt_rank = int(dt_rank) if dt_rank is not None else max(1, math.ceil(self.d_model / 16))
        self.force_slow_scan = bool(force_slow_scan)
        self.regime_inject_dt = bool(regime_inject_dt)
        self.regime_inject_B = bool(regime_inject_B)
        self.regime_inject_C = bool(regime_inject_C)

        # ---- Standard Mamba layout ----
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=bias_in)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=self.d_conv,
            padding=self.d_conv - 1,
            groups=self.d_inner,
            bias=bias_conv,
        )
        # x_inner -> dt_raw, B_raw, C_raw
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt_proj init — same recipe as official Mamba
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))   # softplus^{-1}(dt)
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True            # type: ignore[attr-defined]

        # Context residual projections for the three Mamba operations.
        # s -> Δ bias  [B, d_inner]
        if self.regime_inject_dt:
            self.s_proj_dt = nn.Linear(self.state_dim, self.d_inner, bias=False)
            nn.init.normal_(self.s_proj_dt.weight, std=float(s_proj_dt_init_std))
        else:
            self.s_proj_dt = None
        # s -> B bias  [B, d_state]
        if self.regime_inject_B:
            self.s_proj_B = nn.Linear(self.state_dim, self.d_state, bias=False)
            nn.init.normal_(self.s_proj_B.weight, std=float(s_proj_B_init_std))
        else:
            self.s_proj_B = None
        # s -> C bias  [B, d_state]
        if self.regime_inject_C:
            self.s_proj_C = nn.Linear(self.state_dim, self.d_state, bias=False)
            nn.init.normal_(self.s_proj_C.weight, std=float(s_proj_C_init_std))
        else:
            self.s_proj_C = None

        # ---- A and D parameters ----
        # A: HiPPO-style negative real eigenvalues, parameterised in log space
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32)
        A = A.unsqueeze(0).expand(self.d_inner, -1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True             # type: ignore[attr-defined]
        # D: per-channel skip
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True                  # type: ignore[attr-defined]

        # output projection
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

        self._fast_scan_fn = _try_import_selective_scan()

        # diagnostics
        self._last_dt: Optional[torch.Tensor] = None
        self._last_dt_s_bias: Optional[torch.Tensor] = None
        self._last_B_s_bias: Optional[torch.Tensor] = None
        self._last_C_s_bias: Optional[torch.Tensor] = None

    def forward(
        self,
        r: torch.Tensor,
        s: torch.Tensor,
        param_gates: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """r [B, L, d_model], s [B, state_dim] or [B, L, state_dim].

        param_gates optionally has shape [B, 3] or [B, L, 3] and softly
        scales regime contributions to Delta, B, and C respectively.
        """
        B_size, L, _ = r.shape
        if s.ndim == 2:
            s_seq = s.unsqueeze(1).expand(-1, L, -1)
        elif s.ndim == 3:
            if s.size(1) != L:
                raise ValueError(
                    'regime sequence length {} does not match input length {}'.format(
                        s.size(1), L
                    )
                )
            s_seq = s
        else:
            raise ValueError('s must have shape [B, D] or [B, L, D].')

        if param_gates is None:
            gates_seq = None
        elif param_gates.ndim == 2:
            if param_gates.size(-1) != 3:
                raise ValueError('param_gates last dimension must be 3.')
            gates_seq = param_gates.unsqueeze(1).expand(-1, L, -1)
        elif param_gates.ndim == 3:
            if param_gates.size(1) != L or param_gates.size(-1) != 3:
                raise ValueError('param_gates must have shape [B, L, 3].')
            gates_seq = param_gates
        else:
            raise ValueError('param_gates must have shape [B, 3] or [B, L, 3].')

        xz = self.in_proj(r)                          # [B, L, 2*d_inner]
        x_branch, z_branch = xz.chunk(2, dim=-1)      # each [B, L, d_inner]

        # depthwise conv on x_branch
        x_t = x_branch.transpose(1, 2).contiguous()
        x_t = self.conv1d(x_t)[:, :, :L]
        x_t = F.silu(x_t)
        x_inner = x_t.transpose(1, 2).contiguous()    # [B, L, d_inner]

        # x_proj -> [dt_raw, B_raw, C_raw]
        x_dbl = self.x_proj(x_inner)
        dt_raw, B_raw, C_raw = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt_raw = self.dt_proj(dt_raw)                 # [B, L, d_inner]

        # Apply the gated context residuals.
        if self.s_proj_dt is not None:
            dt_s = self.s_proj_dt(s_seq)              # [B, L, d_inner]
            if gates_seq is not None:
                dt_s = dt_s * gates_seq[..., 0:1]
            dt = F.softplus(dt_raw + dt_s)
            self._last_dt_s_bias = dt_s.detach()
        else:
            dt = F.softplus(dt_raw)
            self._last_dt_s_bias = None
        if self.s_proj_B is not None:
            B_s = self.s_proj_B(s_seq)                # [B, L, d_state]
            if gates_seq is not None:
                B_s = B_s * gates_seq[..., 1:2]
            B_full = B_raw + B_s
            self._last_B_s_bias = B_s.detach()
        else:
            B_full = B_raw
            self._last_B_s_bias = None
        if self.s_proj_C is not None:
            C_s = self.s_proj_C(s_seq)                # [B, L, d_state]
            if gates_seq is not None:
                C_s = C_s * gates_seq[..., 2:3]
            C_full = C_raw + C_s
            self._last_C_s_bias = C_s.detach()
        else:
            C_full = C_raw
            self._last_C_s_bias = None

        # diagnostics
        self._last_dt = dt.detach()

        A = -torch.exp(self.A_log.float())             # [d_inner, d_state]

        use_fast = (self._fast_scan_fn is not None) and (not self.force_slow_scan) and x_inner.is_cuda
        if not getattr(RegimeSelectiveMamba, '_scan_path_announced', False):
            if use_fast:
                print('[RS-Mamba] selective scan: FAST fused CUDA kernel (mamba_ssm).')
            else:
                reason = ('mamba_ssm import failed' if self._fast_scan_fn is None
                          else ('force_slow_scan=True' if self.force_slow_scan
                                else 'tensor not on CUDA'))
                print('[RS-Mamba] selective scan: PyTorch reference ({}). '
                      'Use a CUDA GPU and mamba-ssm for performance measurements.'.format(reason))
            RegimeSelectiveMamba._scan_path_announced = True

        if use_fast:
            # The fused CUDA kernel requires u/delta/B/C to have identical
            # dtype and to be contiguous in the [B, d, L] layout. Under AMP
            # bf16 some ops (notably softplus) can silently fall back to
            # fp32 — we explicitly cast every tensor here so we don't crash
            # downstream with "delta.scalar_type() != input_type".
            target_dtype = x_inner.dtype
            y = self._fast_scan_fn(
                x_inner.transpose(1, 2).contiguous(),
                dt.transpose(1, 2).contiguous().to(target_dtype),
                A,
                B_full.transpose(1, 2).contiguous().to(target_dtype),
                C_full.transpose(1, 2).contiguous().to(target_dtype),
                self.D.float(),
                z=None,
                delta_bias=None,
                delta_softplus=False,
                return_last_state=False,
            )
            y = y.transpose(1, 2).contiguous()         # [B, L, d_inner]
        else:
            y = _selective_scan_slow(x_inner, dt, A, B_full, C_full, D=self.D)

        # standard Mamba SiLU gate from z_branch
        y = y * F.silu(z_branch)
        out = self.out_proj(y)
        return out
