"""RS-Mamba reconstruction model used in the paper."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from rsmamba.selective_scan import RegimeSelectiveMamba


def _make_ix_like(x: torch.Tensor, dim: int):
    rho = torch.arange(1, x.size(dim) + 1, device=x.device, dtype=x.dtype)
    view = [1] * x.dim()
    view[0] = -1
    return rho.view(view).transpose(0, dim)


class _Sparsemax(Function):
    """Sparsemax projection used by the parameter-subset selector."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int = -1):
        ctx.dim = dim
        x = x - x.max(dim=dim, keepdim=True).values
        sorted_x = torch.sort(x, dim=dim, descending=True).values
        cumulative = sorted_x.cumsum(dim) - 1
        rho = _make_ix_like(sorted_x, dim)
        support = rho * sorted_x > cumulative
        support_size = support.sum(dim=dim).unsqueeze(dim).clamp_min(1)
        threshold = cumulative.gather(dim, support_size - 1)
        threshold = threshold / support_size.to(x.dtype)
        output = torch.clamp(x - threshold, min=0.0)
        ctx.save_for_backward(support_size, output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        support_size, output = ctx.saved_tensors
        dim = ctx.dim
        grad_input = grad_output.clone()
        grad_input[output == 0] = 0
        correction = grad_input.sum(dim=dim) / support_size.to(output.dtype).squeeze(dim)
        grad_input = torch.where(
            output != 0, grad_input - correction.unsqueeze(dim), grad_input
        )
        return grad_input, None


def sparsemax(logits: torch.Tensor, dim: int = -1):
    return _Sparsemax.apply(logits, dim)


def _channel_summary(x: torch.Tensor):
    """Five channel summaries used in Dynamic Regime Encoding."""
    return torch.stack(
        [
            x.mean(dim=-1),
            torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-5),
            x.abs().mean(dim=-1),
            x.square().mean(dim=-1),
            x.abs().amax(dim=-1),
        ],
        dim=-1,
    )


class DynamicRegimeEncoder(nn.Module):
    """Construct the time-aligned context representation from an input window."""

    def __init__(self, configs):
        super().__init__()
        self.enabled = getattr(configs, "v20_regime_features", "raw") != "none"
        self.state_dim = int(getattr(configs, "v20_state_dim", 16))
        self.hidden_dim = int(getattr(configs, "v20_regime_hidden", 64))
        self.num_regimes = int(getattr(configs, "v20_num_regimes", 6))
        self.temperature = float(getattr(configs, "v20_regime_temperature", 1.0))
        self.dropout = float(getattr(configs, "dropout", 0.1))
        if not self.enabled:
            return

        self.input_norm = nn.LayerNorm(10)
        gru_hidden = self.hidden_dim // 2
        self.encoder = nn.GRU(
            input_size=10,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.post = nn.Sequential(
            nn.Linear(2 * gru_hidden, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.to_token = nn.Linear(self.hidden_dim, self.state_dim)
        self.to_logits = nn.Linear(self.hidden_dim, self.num_regimes)
        self.regime_embed = nn.Parameter(
            torch.randn(self.num_regimes, self.state_dim) * 0.02
        )
        self.output_norm = nn.LayerNorm(self.state_dim)

    def forward(self, x: torch.Tensor):
        batch, length, _ = x.shape
        if not self.enabled:
            token = x.new_zeros(batch, length, self.state_dim)
            probabilities = x.new_full(
                (batch, length, self.num_regimes), 1.0 / self.num_regimes
            )
            return token, probabilities

        lagged = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        difference = x - lagged
        features = torch.cat(
            [_channel_summary(x), _channel_summary(difference)], dim=-1
        )
        encoded, _ = self.encoder(self.input_norm(features))
        hidden = self.post(encoded)
        logits = self.to_logits(hidden) / max(self.temperature, 1e-4)
        probabilities = F.softmax(logits, dim=-1)
        token = self.to_token(hidden) + probabilities @ self.regime_embed
        return self.output_norm(token), probabilities


class Model(nn.Module):
    """RS-Mamba and its matched Native Mamba configuration."""

    MODE_MATRIX = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 1.0),
    )

    def __init__(self, configs):
        super().__init__()
        self.enc_in = int(configs.enc_in)
        self.d_model = int(getattr(configs, "v20_d_model", 64))
        self.d_state = int(getattr(configs, "v20_d_state", 16))
        self.d_conv = int(getattr(configs, "v20_d_conv", 4))
        self.expand = int(getattr(configs, "v20_expand", 2))
        self.state_dim = int(getattr(configs, "v20_state_dim", 16))
        self.use_router = bool(getattr(configs, "v20_param_router", True))
        self.lambda_balance = float(getattr(configs, "v20_lambda_balance", 0.01))
        self.lambda_smooth = float(getattr(configs, "v20_lambda_smooth", 0.001))
        self.lambda_entropy = float(getattr(configs, "v20_lambda_entropy", 0.001))
        self.entropy_min_ratio = float(
            getattr(configs, "v20_entropy_min_ratio", 0.20)
        )
        self.entropy_max_ratio = float(
            getattr(configs, "v20_entropy_max_ratio", 0.95)
        )

        self.regime_encoder = DynamicRegimeEncoder(configs)
        self.input_proj = nn.Linear(self.enc_in, self.d_model)
        self.mamba = RegimeSelectiveMamba(
            d_model=self.d_model,
            d_state=self.d_state,
            d_conv=self.d_conv,
            expand=self.expand,
            state_dim=self.state_dim,
            force_slow_scan=bool(getattr(configs, "force_slow_scan", 0)),
            s_proj_dt_init_std=float(
                getattr(configs, "v20_s_proj_dt_init_std", 1e-3)
            ),
            s_proj_B_init_std=float(
                getattr(configs, "v20_s_proj_B_init_std", 1e-3)
            ),
            s_proj_C_init_std=float(
                getattr(configs, "v20_s_proj_C_init_std", 1e-3)
            ),
            regime_inject_dt=self.use_router,
            regime_inject_B=self.use_router,
            regime_inject_C=self.use_router,
        )
        self.output_proj = nn.Linear(self.d_model, self.enc_in)

        if self.use_router:
            router_hidden = int(getattr(configs, "v20_param_router_hidden", 16))
            self.subset_selector = nn.Sequential(
                nn.Linear(self.state_dim, router_hidden),
                nn.GELU(),
                nn.Dropout(float(getattr(configs, "dropout", 0.1))),
                nn.Linear(router_hidden, 8),
            )
            final = self.subset_selector[-1]
            nn.init.normal_(
                final.weight,
                std=float(getattr(configs, "v20_param_router_init_std", 1e-3)),
            )
            nn.init.zeros_(final.bias)
        else:
            self.subset_selector = None

        self.register_buffer(
            "mode_matrix", torch.tensor(self.MODE_MATRIX), persistent=False
        )
        self._input: Optional[torch.Tensor] = None
        self._reconstruction: Optional[torch.Tensor] = None
        self._probabilities: Optional[torch.Tensor] = None

    def _parameter_gates(self, token: torch.Tensor):
        if self.subset_selector is None:
            return None
        weights = sparsemax(self.subset_selector(token), dim=-1)
        return weights @ self.mode_matrix.to(token)

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        del x_mark_enc, x_dec, x_mark_dec, mask
        token, probabilities = self.regime_encoder(x)
        hidden = self.input_proj(x)
        hidden = self.mamba(hidden, token, param_gates=self._parameter_gates(token))
        reconstruction = self.output_proj(hidden)
        self._input = x
        self._reconstruction = reconstruction
        self._probabilities = probabilities
        return reconstruction

    def compute_loss(self, reconstruction, target, criterion=None, training=True):
        del reconstruction, target, criterion, training
        if self._input is None or self._reconstruction is None:
            raise RuntimeError("compute_loss must follow forward")
        reconstruction_loss = (self._input - self._reconstruction).square().mean()
        if not self.regime_encoder.enabled:
            return reconstruction_loss, {
                "reconstruction": float(reconstruction_loss.detach().cpu()),
                "balance": 0.0,
                "smoothness": 0.0,
                "entropy_band": 0.0,
                "total": float(reconstruction_loss.detach().cpu()),
            }

        probabilities = self._probabilities
        average = probabilities.mean(dim=(0, 1))
        balance = self.regime_encoder.num_regimes * average.square().sum() - 1.0
        smoothness = (
            probabilities[:, 1:] - probabilities[:, :-1]
        ).abs().mean() if probabilities.shape[1] > 1 else probabilities.new_tensor(0.0)
        entropy = -(
            probabilities * torch.log(probabilities.clamp_min(1e-8))
        ).sum(dim=-1)
        maximum = math.log(max(2, self.regime_encoder.num_regimes))
        lower = self.entropy_min_ratio * maximum
        upper = self.entropy_max_ratio * maximum
        entropy_band = F.relu(lower - entropy).mean() + F.relu(
            entropy - upper
        ).mean()
        total = (
            reconstruction_loss
            + self.lambda_balance * balance
            + self.lambda_smooth * smoothness
            + self.lambda_entropy * entropy_band
        )
        return total, {
            "reconstruction": float(reconstruction_loss.detach().cpu()),
            "balance": float(balance.detach().cpu()),
            "smoothness": float(smoothness.detach().cpu()),
            "entropy_band": float(entropy_band.detach().cpu()),
            "total": float(total.detach().cpu()),
        }
