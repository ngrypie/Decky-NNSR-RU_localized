#!/usr/bin/env python3
"""Structural Re-parameterizable Conv3x3 block for XDNA 2 NPU deployment.

During training: y = Conv3x3(x) + Conv1x1(x) + Identity(x) (multi-branch gradient flow).
At deploy/ONNX export: analytically fused into a SINGLE plain Conv3x3 (zero residual skip
buffers in XDNA 2 MemTile L2 SRAM, peak AIE2P MAC utilization).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv3x3(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        act: bool = True,
        deploy: bool = False,
        use_asym: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_identity = (in_channels == out_channels)
        self.use_asym = use_asym
        self.rf_delta = 2
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        self.deploy = deploy

        if deploy:
            self.fused_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
        else:
            self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=True)
            nn.init.kaiming_normal_(self.conv3.weight, nonlinearity="relu")
            self.conv3.weight.data.mul_(0.5)
            nn.init.zeros_(self.conv3.bias)
            nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
            self.conv1.weight.data.mul_(0.5)
            nn.init.zeros_(self.conv1.bias)
            if use_asym:
                self.conv_h = nn.Conv2d(in_channels, out_channels, (1, 3), padding=(0, 1), bias=True)
                self.conv_v = nn.Conv2d(in_channels, out_channels, (3, 1), padding=(1, 0), bias=True)
                nn.init.kaiming_normal_(self.conv_h.weight, nonlinearity="relu")
                self.conv_h.weight.data.mul_(0.25)
                nn.init.zeros_(self.conv_h.bias)
                nn.init.kaiming_normal_(self.conv_v.weight, nonlinearity="relu")
                self.conv_v.weight.data.mul_(0.25)
                nn.init.zeros_(self.conv_v.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.fused_conv(x))
        out = self.conv3(x) + self.conv1(x)
        if self.use_asym:
            out = out + self.conv_h(x) + self.conv_v(x)
        if self.use_identity:
            out = out + x
        return self.act(out)

    def get_fused_weight(self) -> torch.Tensor:
        """Compute equivalent 3x3 Conv2d weight tensor differentiably without mutating/detaching."""
        if self.deploy:
            return self.fused_conv.weight
        w = self.conv3.weight + F.pad(self.conv1.weight, [1, 1, 1, 1])
        if self.use_asym:
            w = w + F.pad(self.conv_h.weight, [0, 0, 1, 1]) + F.pad(self.conv_v.weight, [1, 1, 0, 0])
        if self.use_identity:
            eye = torch.zeros_like(w)
            idx = torch.arange(self.in_channels, device=w.device)
            eye[idx, idx, 1, 1] = 1.0
            w = w + eye
        return w

    @torch.no_grad()
    def fuse_for_deploy(self) -> "RepConv3x3":
        if self.deploy:
            return self
        w = self.get_fused_weight().detach().clone()
        b = self.conv3.bias.detach().clone() + self.conv1.bias.detach()

        if self.use_asym:
            b = b + self.conv_h.bias.detach() + self.conv_v.bias.detach()

        fused = nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1, bias=True).to(w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)

        self.fused_conv = fused
        del self.conv3
        del self.conv1
        if self.use_asym:
            del self.conv_h
            del self.conv_v
        self.deploy = True
        return self


class _ECBBranch(nn.Module):
    """Edge-oriented 1x1 -> depthwise 3x3 fixed directional filter branch (bias=False before spatial pad)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_3x3: torch.Tensor):
        super().__init__()
        self.out_channels = out_channels
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=False)
        nn.init.kaiming_normal_(self.conv1x1.weight, nonlinearity="relu")
        self.conv1x1.weight.data.mul_(0.25)
        self.register_buffer("kernel", kernel_3x3.view(1, 1, 3, 3).repeat(out_channels, 1, 1, 1).contiguous())
        self.scale = nn.Parameter(torch.ones(out_channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv1x1(x)
        dw_w = self.kernel * self.scale
        return F.conv2d(z, dw_w, bias=self.bias, padding=1, groups=self.out_channels)

    def get_fused_weight(self) -> torch.Tensor:
        return self.conv1x1.weight * (self.scale * self.kernel)


class RepDBBECB3x3(nn.Module):
    """Diverse Branch Block + Edge-Oriented Convolution Block (collapses to single 3x3 Conv2d).

    Training branches:
      conv3 (3x3) + conv1 (1x1) + (1x3 + 3x1) + DBB_seq(1x1 no-bias -> 3x3)
      + DBB_avgpool(1x1 no-bias -> AvgPool2d(3)) + ECB(SobelX, SobelY, Laplacian)
      + gamma*I (gamma_init=0.5 when in_channels == out_channels).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand: int = 2,
        act: bool = True,
        deploy: bool = False,
        gamma_init: float = 0.5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand = expand
        self.use_identity = (in_channels == out_channels)
        self.rf_delta = 2
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        self.deploy = deploy

        if deploy:
            self.fused_conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
        else:
            mid_c = out_channels * expand
            self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=True)
            self.conv_h = nn.Conv2d(in_channels, out_channels, (1, 3), padding=(0, 1), bias=True)
            self.conv_v = nn.Conv2d(in_channels, out_channels, (3, 1), padding=(1, 0), bias=True)
            self.seq_1x1 = nn.Conv2d(in_channels, mid_c, 1, padding=0, bias=False)
            self.seq_3x3 = nn.Conv2d(mid_c, out_channels, 3, padding=1, bias=True)
            self.avg_1x1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=False)
            self.avg_pool = nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=True)

            nn.init.kaiming_normal_(self.conv3.weight, nonlinearity="relu")
            self.conv3.weight.data.mul_(0.35)
            nn.init.zeros_(self.conv3.bias)
            nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
            self.conv1.weight.data.mul_(0.25)
            nn.init.zeros_(self.conv1.bias)
            nn.init.kaiming_normal_(self.conv_h.weight, nonlinearity="relu")
            self.conv_h.weight.data.mul_(0.20)
            nn.init.zeros_(self.conv_h.bias)
            nn.init.kaiming_normal_(self.conv_v.weight, nonlinearity="relu")
            self.conv_v.weight.data.mul_(0.20)
            nn.init.zeros_(self.conv_v.bias)
            nn.init.kaiming_normal_(self.seq_1x1.weight, nonlinearity="relu")
            self.seq_1x1.weight.data.mul_(0.50)
            nn.init.kaiming_normal_(self.seq_3x3.weight, nonlinearity="relu")
            self.seq_3x3.weight.data.mul_(0.25)
            nn.init.zeros_(self.seq_3x3.bias)
            nn.init.kaiming_normal_(self.avg_1x1.weight, nonlinearity="relu")
            self.avg_1x1.weight.data.mul_(0.25)

            sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
            sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 4.0
            laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
            self.ecb_sx = _ECBBranch(in_channels, out_channels, sobel_x)
            self.ecb_sy = _ECBBranch(in_channels, out_channels, sobel_y)
            self.ecb_lap = _ECBBranch(in_channels, out_channels, laplacian)

            if self.use_identity:
                self.gamma = nn.Parameter(torch.full((out_channels,), float(gamma_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.fused_conv(x))
        out = (
            self.conv3(x)
            + self.conv1(x)
            + self.conv_h(x)
            + self.conv_v(x)
            + self.seq_3x3(self.seq_1x1(x))
            + self.avg_pool(self.avg_1x1(x))
            + self.ecb_sx(x)
            + self.ecb_sy(x)
            + self.ecb_lap(x)
        )
        if self.use_identity:
            out = out + x * self.gamma.view(1, -1, 1, 1)
        return self.act(out)

    def get_fused_weight(self) -> torch.Tensor:
        """Compute equivalent 3x3 Conv2d weight tensor differentiably without mutating/detaching."""
        if self.deploy:
            return self.fused_conv.weight
        w_seq = torch.einsum("omkl,mi->oikl", self.seq_3x3.weight, self.seq_1x1.weight[:, :, 0, 0])
        w_avg = self.avg_1x1.weight.expand(-1, -1, 3, 3) / 9.0
        w = (
            self.conv3.weight
            + F.pad(self.conv1.weight, [1, 1, 1, 1])
            + F.pad(self.conv_h.weight, [0, 0, 1, 1])
            + F.pad(self.conv_v.weight, [1, 1, 0, 0])
            + w_seq
            + w_avg
            + self.ecb_sx.get_fused_weight()
            + self.ecb_sy.get_fused_weight()
            + self.ecb_lap.get_fused_weight()
        )
        if self.use_identity:
            eye_mask = torch.zeros(self.out_channels, self.in_channels, 3, 3, device=w.device, dtype=w.dtype)
            idx = torch.arange(self.in_channels, device=w.device)
            eye_mask[idx, idx, 1, 1] = 1.0
            w = w + eye_mask * self.gamma.view(-1, 1, 1, 1)
        return w

    @torch.no_grad()
    def fuse_for_deploy(self) -> "RepDBBECB3x3":
        if self.deploy:
            return self
        w = self.get_fused_weight().detach().clone()
        b = (
            self.conv3.bias.detach().clone()
            + self.conv1.bias.detach()
            + self.conv_h.bias.detach()
            + self.conv_v.bias.detach()
            + self.seq_3x3.bias.detach()
            + self.ecb_sx.bias.detach()
            + self.ecb_sy.bias.detach()
            + self.ecb_lap.bias.detach()
        )
        fused = nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1, bias=True).to(w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)

        self.fused_conv = fused
        for attr in (
            "conv3",
            "conv1",
            "conv_h",
            "conv_v",
            "seq_1x1",
            "seq_3x3",
            "avg_1x1",
            "avg_pool",
            "ecb_sx",
            "ecb_sy",
            "ecb_lap",
        ):
            delattr(self, attr)
        if self.use_identity:
            del self.gamma
        self.deploy = True
        return self


class RepDBB5x5(nn.Module):
    """Diverse Branch Block 5x5 (collapses analytically into a single 5x5 Conv2d).

    Training branches:
      conv5 (5x5) + center-padded conv3 (3x3) + conv1 (1x1) + (1x5 + 5x1)
      + DBB_seq(1x1 no-bias -> 5x5) + DBB_avgpool(1x1 no-bias -> AvgPool2d(5))
      + gamma*I (gamma_init=0.5 when in_channels == out_channels).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand: int = 2,
        act: bool = True,
        deploy: bool = False,
        gamma_init: float = 0.5,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand = expand
        self.use_identity = (in_channels == out_channels)
        self.rf_delta = 4
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()
        self.deploy = deploy

        if deploy:
            self.fused_conv = nn.Conv2d(in_channels, out_channels, 5, padding=2, bias=True)
        else:
            mid_c = out_channels * expand
            self.conv5 = nn.Conv2d(in_channels, out_channels, 5, padding=2, bias=True)
            self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=True)
            self.conv_h = nn.Conv2d(in_channels, out_channels, (1, 5), padding=(0, 2), bias=True)
            self.conv_v = nn.Conv2d(in_channels, out_channels, (5, 1), padding=(2, 0), bias=True)
            self.seq_1x1 = nn.Conv2d(in_channels, mid_c, 1, padding=0, bias=False)
            self.seq_5x5 = nn.Conv2d(mid_c, out_channels, 5, padding=2, bias=True)
            self.avg_1x1 = nn.Conv2d(in_channels, out_channels, 1, padding=0, bias=False)
            self.avg_pool = nn.AvgPool2d(5, stride=1, padding=2, count_include_pad=True)

            nn.init.kaiming_normal_(self.conv5.weight, nonlinearity="relu")
            self.conv5.weight.data.mul_(0.35)
            nn.init.zeros_(self.conv5.bias)
            nn.init.kaiming_normal_(self.conv3.weight, nonlinearity="relu")
            self.conv3.weight.data.mul_(0.25)
            nn.init.zeros_(self.conv3.bias)
            nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
            self.conv1.weight.data.mul_(0.20)
            nn.init.zeros_(self.conv1.bias)
            nn.init.kaiming_normal_(self.conv_h.weight, nonlinearity="relu")
            self.conv_h.weight.data.mul_(0.20)
            nn.init.zeros_(self.conv_h.bias)
            nn.init.kaiming_normal_(self.conv_v.weight, nonlinearity="relu")
            self.conv_v.weight.data.mul_(0.20)
            nn.init.zeros_(self.conv_v.bias)
            nn.init.kaiming_normal_(self.seq_1x1.weight, nonlinearity="relu")
            self.seq_1x1.weight.data.mul_(0.50)
            nn.init.kaiming_normal_(self.seq_5x5.weight, nonlinearity="relu")
            self.seq_5x5.weight.data.mul_(0.25)
            nn.init.zeros_(self.seq_5x5.bias)
            nn.init.kaiming_normal_(self.avg_1x1.weight, nonlinearity="relu")
            self.avg_1x1.weight.data.mul_(0.25)

            if self.use_identity:
                self.gamma = nn.Parameter(torch.full((out_channels,), float(gamma_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.fused_conv(x))
        out = (
            self.conv5(x)
            + self.conv3(x)
            + self.conv1(x)
            + self.conv_h(x)
            + self.conv_v(x)
            + self.seq_5x5(self.seq_1x1(x))
            + self.avg_pool(self.avg_1x1(x))
        )
        if self.use_identity:
            out = out + x * self.gamma.view(1, -1, 1, 1)
        return self.act(out)

    def get_fused_weight(self) -> torch.Tensor:
        """Compute equivalent 5x5 Conv2d weight tensor differentiably without mutating/detaching."""
        if self.deploy:
            return self.fused_conv.weight
        w_seq = torch.einsum("omkl,mi->oikl", self.seq_5x5.weight, self.seq_1x1.weight[:, :, 0, 0])
        w_avg = self.avg_1x1.weight.expand(-1, -1, 5, 5) / 25.0
        w = (
            self.conv5.weight
            + F.pad(self.conv3.weight, [1, 1, 1, 1])
            + F.pad(self.conv1.weight, [2, 2, 2, 2])
            + F.pad(self.conv_h.weight, [0, 0, 2, 2])
            + F.pad(self.conv_v.weight, [2, 2, 0, 0])
            + w_seq
            + w_avg
        )
        if self.use_identity:
            eye_mask = torch.zeros(self.out_channels, self.in_channels, 5, 5, device=w.device, dtype=w.dtype)
            idx = torch.arange(self.in_channels, device=w.device)
            eye_mask[idx, idx, 2, 2] = 1.0
            w = w + eye_mask * self.gamma.view(-1, 1, 1, 1)
        return w

    @torch.no_grad()
    def fuse_for_deploy(self) -> "RepDBB5x5":
        if self.deploy:
            return self
        w = self.get_fused_weight().detach().clone()
        b = (
            self.conv5.bias.detach().clone()
            + self.conv3.bias.detach()
            + self.conv1.bias.detach()
            + self.conv_h.bias.detach()
            + self.conv_v.bias.detach()
            + self.seq_5x5.bias.detach()
        )
        fused = nn.Conv2d(self.in_channels, self.out_channels, 5, padding=2, bias=True).to(w.device, dtype=w.dtype)
        fused.weight.copy_(w)
        fused.bias.copy_(b)

        self.fused_conv = fused
        for attr in ("conv5", "conv3", "conv1", "conv_h", "conv_v", "seq_1x1", "seq_5x5", "avg_1x1", "avg_pool"):
            delattr(self, attr)
        if self.use_identity:
            del self.gamma
        self.deploy = True
        return self
