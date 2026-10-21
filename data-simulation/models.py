import math
from itertools import pairwise, repeat
from typing import Literal, Sequence

import torch
from einops import rearrange
from torch import nn
from torchvision.transforms.functional import get_image_size


def make_pooling(channels: int, factor: int, mode: Literal["avg", "max", "conv"] = "conv") -> nn.Module:
    if mode == "avg":
        return nn.AvgPool2d(kernel_size=factor, stride=factor)
    if mode == "max":
        return nn.MaxPool2d(kernel_size=factor, stride=factor)
    if mode == "conv":
        return nn.Conv2d(channels, channels, kernel_size=factor, stride=factor)

    raise ValueError(f"Unsupported pooling type: {mode}")


def make_upsampling(
    channels: int, scale: int = 2, mode: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle"
) -> nn.Module:
    if mode in ("nearest", "bilinear"):
        return nn.Upsample(scale_factor=scale, mode=mode)
    if mode == "pixelshuffle":
        return nn.Sequential(
            nn.Conv2d(channels, channels * scale * scale, kernel_size=1),
            nn.PixelShuffle(scale),
        )
    raise ValueError(f"Unsupported upsampling type: {mode}")


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int = 3, use_bn: bool = False):
        super().__init__()

        bias = not use_bn
        padding = kernel_size // 2

        self._block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=bias, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=bias, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._block(x)


class WindowedAttention(nn.Module):
    def __init__(self, channels: int, *, num_heads: int = 4, window_size: int = 3):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError("in_channels_q must be divisible by in_channels_kv")
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd")

        self._num_heads = num_heads
        self._head_dim = channels // num_heads  # Features per head
        self._window_size = window_size

        self.wq = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.wk = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        self.wv = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

        self.proj = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Q, K, V must have same height and width, K, V must have same channels num, returns tensor with Q shape."""
        if get_image_size(q) != get_image_size(k) or get_image_size(q) != get_image_size(v):
            raise ValueError("q, k, v must have the same h, w spatial dimensions")

        b, c, h, w = q.shape
        sequence_length = h * w
        pixels_in_window = self._window_size * self._window_size

        padding = self._window_size // 2
        scale = self._head_dim**-0.5

        q_in = q  # for residual
        q = self.wq(q).view(b, self._num_heads, self._head_dim, sequence_length)

        k_windows = torch.nn.functional.unfold(self.wk(k), kernel_size=self._window_size, padding=padding)
        v_windows = torch.nn.functional.unfold(self.wv(v), kernel_size=self._window_size, padding=padding)

        k_windows = k_windows.view(b, self._num_heads, self._head_dim, pixels_in_window, sequence_length)
        v_windows = v_windows.view(b, self._num_heads, self._head_dim, pixels_in_window, sequence_length)

        attn = torch.einsum("bhdl,bhdwl->bhlw", q, k_windows) * scale
        attn = attn.softmax(dim=-1)

        out = torch.einsum("bhlw,bhdwl->bhdl", attn, v_windows)
        out = out.reshape(b, self._num_heads * self._head_dim, h, w)
        out = self.proj(out)

        out = out + q_in
        return out


class Encoder(nn.Module):
    def __init__(
        self,
        channels: list[int],
        downsizing_factors: list[int],
        filter_sizes: list[int],
        *,
        use_bn: bool = False,
        pooling: Literal["avg", "conv"] = "conv",
    ):
        super().__init__()

        self._blocks = nn.ModuleList()
        for (in_ch, out_ch), filter_size, factor in zip(pairwise(channels), filter_sizes, downsizing_factors):
            self._blocks.append(
                nn.ModuleList(
                    [
                        DoubleConv(in_ch, out_ch, kernel_size=filter_size, use_bn=use_bn),
                        make_pooling(out_ch, factor=factor, mode=pooling),
                    ]
                )
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = []
        for conv, pool in self._blocks:
            x = conv(x)
            skips.append(x)
            x = pool(x)
        return x, skips


class Decoder(nn.Module):
    def __init__(
        self,
        in_channels: list[int],
        upsizing_factors: list[int],
        filter_sizes: list[int],
        fusion: Literal["attention", "concat", "none"] = "attention",
        use_bn: bool = False,
        upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle",
    ):
        """Pass the channels from deepest to the shallowest."""
        super().__init__()

        self._fusion = fusion

        self._blocks = nn.ModuleList()
        for (in_ch, out_ch), filter_size, factor in zip(pairwise(in_channels), filter_sizes, upsizing_factors):
            block = nn.ModuleList()
            block.append(make_upsampling(in_ch, factor, mode=upsampling))

            if fusion == "attention":
                attention_block = nn.ModuleList()
                attention_block.append(WindowedAttention(in_ch, window_size=filter_size))
                attention_block.append(DoubleConv(in_ch, out_ch, kernel_size=filter_size, use_bn=use_bn))
                block.append(attention_block)
            elif fusion == "concat":
                block.append(DoubleConv(in_ch * 2, out_ch, kernel_size=filter_size, use_bn=use_bn))
            elif fusion == "none":
                block.append(DoubleConv(in_ch, out_ch, kernel_size=filter_size, use_bn=use_bn))
            else:
                raise ValueError(f"Unsupported fusion mode: {fusion}")

            self._blocks.append(block)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Pass the skips from the shallowest to the deepest."""
        if skips is None and self._fusion != "none":
            raise ValueError("Skip connections are required for attention and concat fusion modes.")

        skips = repeat(None) if skips is None else reversed(skips)

        for (upsample, block), skip in zip(self._blocks, skips):
            x = upsample(x)

            if self._fusion == "attention":
                attention, conv = block
                x = attention(q=x, k=skip, v=skip)
                x = conv(x)

            elif self._fusion == "concat":
                x = torch.cat([x, skip], dim=1)
                x = block(x)

            elif self._fusion == "none":
                x = block(x)

            else:
                assert False

        return x


# TODO: Expand this with norm/mlp etc.
class AttentionBottleneck(nn.Module):
    def __init__(self, channels: int, *, num_heads: int = 1):
        super().__init__()
        self._attention = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self._double_conv = DoubleConv(channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c")
        attn_output, _ = self._attention(tokens, tokens, tokens)
        attn_output = rearrange(attn_output, "b (h w) c -> b c h w", h=h, w=w)
        x = attn_output + x
        x = self._double_conv(x)
        return x


# General-purpose UNet


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: Sequence[int] = (16, 32, 64),
        size_factors: Sequence[int] = (3, 2, 2),
        filter_sizes: Sequence[int] = (5, 3, 3),
        skips_fusion: Literal["concat", "attention", "none"] = "concat",
        use_bn: bool = False,
        pooling: Literal["avg", "max", "conv"] = "conv",
        upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "nearest",
        bottleneck: Literal["conv", "attention"] = "conv",
        omit_decoding_levels: int | None = None,
    ):
        super().__init__()
        self._skips_fusion = skips_fusion

        channels_enc = [in_channels] + list(channels)
        size_factors_enc = list(size_factors)
        filter_sizes_enc = list(filter_sizes)

        # We want output three times smaller than the input
        channels_dec = list(reversed(channels_enc[omit_decoding_levels:]))
        channels_dec.append(channels_dec[-1])
        size_factors_dec = list(reversed(size_factors_enc[omit_decoding_levels:]))
        filter_sizes_dec = list(reversed(filter_sizes_enc[omit_decoding_levels:]))

        self._encoder = Encoder(channels_enc, size_factors_enc, filter_sizes_enc, use_bn=use_bn, pooling=pooling)

        if bottleneck == "conv":
            self._bottleneck = DoubleConv(channels_enc[-1], channels_enc[-1], kernel_size=3, use_bn=use_bn)
        else:
            self._bottleneck = AttentionBottleneck(channels_enc[-1], num_heads=4)

        self._decoder = Decoder(
            channels_dec, size_factors_dec, filter_sizes_dec, fusion=skips_fusion, use_bn=use_bn, upsampling=upsampling
        )

        self._final_block = nn.Sequential(
            nn.Conv2d(channels_dec[-1], channels_dec[-1], kernel_size=3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_dec[-1], out_channels, kernel_size=3, padding=1, padding_mode="reflect"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self._encoder(x)
        x = self._bottleneck(x)
        x = self._decoder(x) if self._skips_fusion == "none" else self._decoder(x, skips)
        x = self._final_block(x)
        return x


# LR simulation specific models for 3 times downsampling


class EndFusion(nn.Module):
    def __init__(
        self,
        channels: int,
        upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle",
        pooling: Literal["avg", "max", "conv"] = "conv",
        use_gate: bool = False,
        use_norm: bool = False,
    ):
        super().__init__()
        self._y_upsampling = make_upsampling(channels, scale=3, mode=upsampling)
        self._attn_qy = WindowedAttention(channels, window_size=3)
        self._attn_qs = WindowedAttention(channels, window_size=3)
        self._conv = DoubleConv(channels * 2, channels, kernel_size=3)
        self._pool = make_pooling(channels, factor=3, mode=pooling)

        self.use_gate = use_gate
        self.use_norm = use_norm

        if use_gate:
            self._gate = nn.Parameter(torch.ones(1))
        if use_norm:
            self._norm1 = nn.GroupNorm(8, channels)
            self._norm2 = nn.GroupNorm(8, channels)

    def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """y is the decoder output, x is the input image for skip connection."""
        y_out_up = self._y_upsampling(y)
        qy_out_up = self._attn_qy(q=y_out_up, k=x, v=x)
        qs_out_up = self._attn_qs(q=x, k=y_out_up, v=y_out_up)

        if self.use_norm:
            qy_out_up = self._norm1(qy_out_up)
            qs_out_up = self._norm2(qs_out_up)

        fused = torch.cat([qy_out_up, qs_out_up], dim=1)
        fused = self._conv(fused)
        fused = self._pool(fused)

        if self.use_gate:
            fused = fused * self._gate

        y_out = y + fused
        return y_out


class CVAEUNet(nn.Module):
    def __init__(
        self,
        *,
        skips_fusion: Literal["concat", "attention", "none"] = "attention",
        end: Literal["simple", "attention"] = "attention",
        end_use_gate: bool = False,
        end_use_norm: bool = False,
        skips_dropout_rate: float = 0.0,
        use_bn: bool = False,
        pooling: Literal["avg", "conv"] = "conv",
        upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle",
        latent_size: int = 8,
        temperature: int = 1.0,
    ):
        super().__init__()

        self.temperature = temperature
        self.skips_dropout_rate = skips_dropout_rate
        self._skips_fusion = skips_fusion
        self._end = end
        self._end_use_gate = end_use_gate
        self._end_use_norm = end_use_norm
        self._upsampling = upsampling

        # Configuration
        channels_xy_enc = [2, 16, 32, 64]
        channels_x_prior_enc = [1, 16, 32, 64]
        size_factors_enc = [3, 2, 2]
        filter_sizes_enc = [5, 3, 3]

        # We want output three times smaller than the input
        channels_dec = [latent_size] + list(reversed(channels_xy_enc[1:-1]))
        size_factors_dec = list(reversed(size_factors_enc[1:]))
        filter_sizes_dec = list(reversed(filter_sizes_enc[1:]))

        # Encoders
        self._xy_encoder = Encoder(channels_xy_enc, size_factors_enc, filter_sizes_enc, use_bn=use_bn, pooling=pooling)
        self._x_prior_encoder = Encoder(channels_x_prior_enc, size_factors_enc, filter_sizes_enc, use_bn=use_bn, pooling=pooling)
        if skips_fusion != "none":
            self._x_encoder = Encoder(channels_x_prior_enc, size_factors_enc, filter_sizes_enc, use_bn=use_bn, pooling=pooling)
            self._latent_skip_proj = nn.Conv2d(channels_x_prior_enc[-1], latent_size, kernel_size=1)
        else:
            self._x_encoder, self._latent_skip_proj = None, None

        # Latent space
        self._mu = nn.Conv2d(channels_xy_enc[-1], latent_size, kernel_size=1)
        self._log_var = nn.Conv2d(channels_xy_enc[-1], latent_size, kernel_size=1)
        self._prior_mu = nn.Conv2d(channels_x_prior_enc[-1], latent_size, kernel_size=1)
        self._prior_log_var = nn.Conv2d(channels_x_prior_enc[-1], latent_size, kernel_size=1)

        self._decoder = Decoder(
            channels_dec, size_factors_dec, filter_sizes_dec, fusion=skips_fusion, use_bn=use_bn, upsampling=upsampling
        )

        # Final blocks
        if end == "attention":
            self._global_skip = DoubleConv(1, channels_dec[-1], kernel_size=3, use_bn=use_bn)
            self._end_fusion = EndFusion(
                channels_dec[-1], upsampling=upsampling, pooling=pooling, use_gate=end_use_gate, use_norm=end_use_norm
            )
        elif end == "simple":
            self._global_skip, self._end_fusion = None, None
        else:
            raise ValueError(f"Unsupported end mode: {end}")

        self._final_block = nn.Sequential(
            nn.Conv2d(channels_dec[-1], channels_dec[-1], kernel_size=3, padding=1, padding_mode="reflect"),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_dec[-1], 1, kernel_size=3, padding=1, padding_mode="reflect"),
        )

    def encode_xy(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTE: Hard coded to nn because pixel shuffle doesn't really fit here, may consider to changing to "bilinear"
        y_up = nn.functional.interpolate(y, size=get_image_size(x), mode="nearest")
        xy_encoder_output, _ = self._xy_encoder(torch.cat((x, y_up), dim=1))
        mu = self._mu(xy_encoder_output)
        log_var = self._log_var(xy_encoder_output)
        return mu, log_var

    def encode_x_prior(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_prior_encoder_output, _ = self._x_prior_encoder(x)
        prior_mu = self._prior_mu(x_prior_encoder_output)
        prior_log_var = self._prior_log_var(x_prior_encoder_output)
        return prior_mu, prior_log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        log_var = log_var + math.log(self.temperature)
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
        if self._skips_fusion == "none":
            return self._decoder(z)

        _, x_encoder_skips = self._x_encoder(x)

        if (p := self.skips_dropout_rate) > 0.0:
            x_encoder_skips = [nn.functional.dropout2d(s, p=p, training=self.training) for s in x_encoder_skips]

        # Latent is very narrow bottleneck, we must project first skip to smaller feature space
        x_encoder_skips[-1] = self._latent_skip_proj(x_encoder_skips[-1])

        return self._decoder(z, x_encoder_skips)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # Encode
        prior_mu, prior_log_var = self.encode_x_prior(x)

        # If y is provided generete from possterior, else from prior
        mu, log_var = (prior_mu, prior_log_var) if y is None else self.encode_xy(x, y)
        z = self.reparameterize(mu, log_var)

        # Decode
        y_out = self.decode(z, x)

        # Final blocks
        if self._end == "attention":
            assert self._global_skip is not None and self._end_fusion is not None
            global_skip = self._global_skip(x)
            y_out = self._end_fusion(y_out, global_skip)

        y_out = self._final_block(y_out)

        return {"y": y_out, "mu": mu, "log_var": log_var, "prior_mu": prior_mu, "prior_log_var": prior_log_var, "z": z}
