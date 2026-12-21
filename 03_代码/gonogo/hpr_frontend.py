"""Streamlined HPR front-end; forecast heads and training objectives stay outside.

Default architecture (converged via 60-epoch ablations):
  1. Valid-point-only masked normalization with whole-channel fallback.
  2. Interpolation-free multi-rate physical-window patching (6h windows: 3 soil+3 mask, 6 weather).
  3. Continuous normalized depth MLP(z/100) + optional per-depth VGM hydraulic MLP.
  4. Intra-channel temporal self-attention + per-patch cross-channel attention (no relative bias, no empty-block key screening).
  5. Direct linear decoding back to the canonical historical soil grid (no mask-gated residual bypass).
"""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class HPROutput:
    history: Tensor
    reconstruction: Tensor
    mean: Tensor
    scale: Tensor
    gate: Tensor | None = None

    def to_physical(self, normalized: Tensor) -> Tensor:
        return normalized * self.scale + self.mean


def masked_normalize(x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    mask = mask.bool()
    observed = torch.where(mask, x, 0.0)
    n = mask.sum(1, keepdim=True)
    mu = observed.sum(1, keepdim=True) / n.clamp_min(1)
    centered = torch.where(mask, observed - mu, 0.0)
    sd = (centered.square().sum(1, keepdim=True) / n.clamp_min(1) + 1e-4).sqrt()
    valid = n > 0
    n_channels = valid.sum(2, keepdim=True)
    fallback_mu = (mu * valid).sum(2, keepdim=True) / n_channels.clamp_min(1)
    fallback_sd = (sd * valid).sum(2, keepdim=True) / n_channels.clamp_min(1)
    fallback_mu = torch.where(n_channels > 0, fallback_mu, 0.30)
    fallback_sd = torch.where(n_channels > 0, fallback_sd, 0.05)
    mu, sd = torch.where(valid, mu, fallback_mu), torch.where(valid, sd, fallback_sd)
    return torch.where(mask, (observed - mu) / sd, 0.0), mu, sd


class MissingDepthStats(nn.Module):
    """Estimate location and scale for empty depths from a set of observed depths.

    Input means/scales are the valid-point statistics from masked_normalize.
    No histories, target labels or future observations enter this module.
    """
    def __init__(self, width: int = 16):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(6, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU())
        self.head = nn.Linear(width, 2)
        # Start at the original equal-depth mean and scale.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, mean: Tensor, scale: Tensor, mask: Tensor,
                depth_cm: Tensor) -> tuple[Tensor, Tensor]:
        b, _, k = mask.shape
        if mean.shape != (b, 1, k) or scale.shape != mean.shape or depth_cm.shape != (b, k):
            raise ValueError('Expected statistics [B,1,K], mask [B,T,K], depths [B,K]')
        available = mask.bool().any(dim=1, keepdim=True)
        coverage = mask.bool().to(mean.dtype).mean(dim=1, keepdim=True)
        # Rows are target depths, columns are donors. Empty depths never donate.
        z = depth_cm.to(mean.dtype) / 100.0
        target, donor = torch.broadcast_tensors(z[:, :, None], z[:, None, :])
        src_mean = torch.where(available, mean, 0.30)
        src_scale = torch.where(available, scale, 0.05)
        features = torch.stack([target, donor, target - donor,
                                ((src_mean - 0.30) / 0.10).expand_as(target),
                                (src_scale / 0.05).log().expand_as(target),
                                coverage.expand_as(target)], dim=-1)
        pairs = self.pair(features).masked_fill(~available.unsqueeze(-1), 0.)
        pooled = pairs.sum(dim=2) / available.sum(dim=2).clamp_min(1).unsqueeze(-1)
        shift, log_ratio = self.head(pooled).transpose(1, 2).split(1, dim=1)
        replace = (~available) & available.any(dim=2, keepdim=True)
        mu = torch.where(replace, mean + 0.10 * shift, mean)
        sd = torch.where(replace, scale * log_ratio.clamp(-3., 3.).exp(), scale)
        return mu, sd


class CrossChannelAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads, self.head_width = heads, width // heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        b, p, k, d = tokens.shape
        q, key, v = (
            self.qkv(self.norm(tokens))
            .view(b, p, k, 3, self.heads, self.head_width)
            .permute(3, 0, 1, 4, 2, 5)
            .unbind()
        )
        delta = F.scaled_dot_product_attention(q, key, v)
        tokens = tokens + self.out(delta.transpose(2, 3).reshape(b, p, k, d))
        return tokens + self.ff(tokens)


class HPRFrontend(nn.Module):
    """Align past multi-rate, incomplete, heterogeneous-depth observations to the canonical soil grid."""

    def __init__(
        self,
        past_soil: int = 84,
        soil_per_patch: int = 3,
        weather_per_patch: int = 6,
        weather_channels: int = 5,
        width: int = 32,
        heads: int = 4,
        vgm_features: int = 0,
        learned_fallback: bool = False,
    ):
        super().__init__()
        if min(past_soil, soil_per_patch, weather_per_patch, weather_channels, width, heads) < 1:
            raise ValueError("Grid and width dimensions must be positive")
        if past_soil % soil_per_patch:
            raise ValueError("Only complete historical patches are supported")
        self.past_soil, self.soil_per_patch = past_soil, soil_per_patch
        self.weather_per_patch, self.weather_channels = weather_per_patch, weather_channels
        self.patches, self.width = past_soil // soil_per_patch, width

        self.soil_projection = nn.Linear(soil_per_patch * 2, width)
        self.weather_projection = nn.Linear(weather_per_patch, width)
        self.position = nn.Parameter(torch.randn(self.patches, width) * 0.02)
        self.weather_type = nn.Parameter(torch.randn(weather_channels, 1, width) * 0.02)
        self.depth_projection = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.vgm_projection = (
            nn.Sequential(nn.Linear(vgm_features, width), nn.GELU(), nn.Linear(width, width))
            if vgm_features
            else None
        )
        self.temporal = nn.TransformerEncoderLayer(
            width, heads, width * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.cross = CrossChannelAttention(width, heads)
        self.decoder = nn.Linear(width, soil_per_patch)
        self.missing_stats = MissingDepthStats() if learned_fallback else None

    def forward(
        self,
        soil: Tensor,
        mask: Tensor,
        weather: Tensor,
        depth_cm: Tensor,
        vgm: Tensor | None = None,
    ) -> HPROutput:
        b, t, k = soil.shape
        p, d, e = self.patches, self.width, self.weather_channels
        if (
            t != self.past_soil
            or mask.shape != soil.shape
            or depth_cm.shape != (b, k)
            or weather.shape != (b, p * self.weather_per_patch, e)
        ):
            raise ValueError("Inconsistent soil, mask, weather or depth grid")
        if vgm is not None and (
            self.vgm_projection is None or vgm.shape != (b, k, self.vgm_projection[0].in_features)
        ):
            raise ValueError("Expected configured per-depth VGM features")

        mask = mask.bool()
        xn, mu, sd = masked_normalize(soil, mask)
        if self.missing_stats is not None:
            # Empty channels have zero normalised inputs. Only output scaling changes.
            mu, sd = self.missing_stats(mu, sd, mask, depth_cm)
        sp = xn.transpose(1, 2).reshape(b, k, p, self.soil_per_patch)
        mp = mask.transpose(1, 2).reshape_as(sp)
        wp = weather.transpose(1, 2).reshape(b, e, p, self.weather_per_patch)

        z = depth_cm.unsqueeze(-1) / 100.0
        metadata = self.depth_projection(z)
        if vgm is not None:
            metadata = metadata + self.vgm_projection(vgm)

        soil_tokens = (
            self.soil_projection(torch.cat((sp, mp.to(sp.dtype)), -1))
            + self.position
            + metadata.unsqueeze(2)
        )
        weather_tokens = self.weather_projection(wp) + self.position + self.weather_type

        soil_tokens = self.temporal(soil_tokens.reshape(b * k, p, d)).reshape(b, k, p, d)
        weather_tokens = self.temporal(weather_tokens.reshape(b * e, p, d)).reshape(b, e, p, d)

        tokens = torch.cat((soil_tokens, weather_tokens), dim=1).transpose(1, 2)
        soil_refined = self.cross(tokens)[:, :, :k].transpose(1, 2)
        history = self.decoder(soil_refined).reshape(b, k, t).transpose(1, 2)
        return HPROutput(history, history, mu, sd, None)
