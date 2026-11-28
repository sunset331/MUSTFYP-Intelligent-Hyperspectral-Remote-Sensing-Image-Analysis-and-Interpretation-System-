# -*- coding: utf-8 -*-
"""
DGSNet — Differential Gated Sensing Network
差分门控感知网络

A lightweight hyperspectral change-detection network. It keeps the differential
dual-branch design (difference image + concatenation image), the local
multi-directional differential convolution, and the adaptive cross-differential
fusion, but replaces the selective state-space scan of the global branch with a
gated convolution block (DGEB). The result is a fully convolutional, image-level
change detector with no CUDA-only dependency.

Modules
-------
  LDC   Local Differential Convolution  (six re-parameterised kernels)
  DGEB  Differential Gated Enhancement Block (replaces the SSM block)
  AFM   Adaptive Fusion Module
  DGSNet  full network

This file is API-compatible with the baseline (`GLDMamba`) except that
`class_count` / shapes are identical and no VMamba / mamba-ssm is required.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sum_bias(*biases):
    b = None
    for bi in biases:
        if bi is None:
            continue
        b = bi if b is None else b + bi
    return b


class LDC(nn.Module):
    """Local Differential Convolution: six differential kernels merged at inference."""

    def __init__(self, d):
        super().__init__()
        self.p1 = nn.Conv2d(d, d, 3, padding=1, bias=True)                        # centre
        self.p2 = nn.Conv2d(d, d, kernel_size=(1, 3), padding=(0, 1), bias=True)  # horizontal
        self.p3 = nn.Conv2d(d, d, kernel_size=(3, 1), padding=(1, 0), bias=True)  # vertical
        self.p4 = nn.Conv2d(d, d, 3, padding=1, bias=True)                        # anti-diagonal
        self.p5 = nn.Conv2d(d, d, 3, padding=1, bias=True)                        # standard
        self.p6 = nn.Conv2d(d, d, 3, padding=1, bias=True)                        # main-diagonal

    def _k_centre(self):
        w = self.p1.weight
        o, i, _, _ = w.shape
        wf = w.view(o, i, 9)
        idx = torch.tensor([0, 1, 2, 3, 5, 6, 7, 8], device=w.device)
        ns = wf.index_select(2, idx).sum(dim=2)
        wc = wf.clone()
        wc[..., 4] = wf[..., 4] - ns
        return wc.view(o, i, 3, 3), self.p1.bias

    def _k_h(self):
        w = self.p2.weight
        o, i, _, _ = w.shape
        v = w.view(o, i, 3)
        w3 = w.new_zeros(o, i, 3, 3)
        w3[:, :, :, 0] = v
        w3[:, :, :, 2] = -v
        return w3, self.p2.bias

    def _k_v(self):
        w = self.p3.weight
        o, i, _, _ = w.shape
        v = w.view(o, i, 3)
        w3 = w.new_zeros(o, i, 3, 3)
        w3[:, :, 0, :] = v
        w3[:, :, 2, :] = -v
        return w3, self.p3.bias

    def _k_anti(self):
        w = self.p4.weight
        o, i, _, _ = w.shape
        wf = w.view(o, i, 9)
        idx = torch.tensor([3, 0, 1, 6, 4, 2, 7, 8, 5], device=w.device)
        return (wf - wf.index_select(2, idx)).view(o, i, 3, 3), self.p4.bias

    def _k_std(self):
        return self.p5.weight, self.p5.bias

    def _k_main(self):
        w = self.p6.weight
        o, i, _, _ = w.shape
        wf = w.view(o, i, 9)
        idx = torch.tensor([0, 3, 6, 1, 4, 7, 2, 5, 8], device=w.device)
        return (wf - wf.index_select(2, idx)).view(o, i, 3, 3), self.p6.bias

    def forward(self, x):
        w1, b1 = self._k_centre()
        w2, b2 = self._k_h()
        w3, b3 = self._k_v()
        w4, b4 = self._k_anti()
        w5, b5 = self._k_std()
        w6, b6 = self._k_main()
        w = torch.stack([w1, w2, w3, w4, w5, w6], dim=0).sum(dim=0)
        b = _sum_bias(b1, b2, b3, b4, b5, b6)
        return F.conv2d(x, w, b, stride=1, padding=1, groups=1)


class ChannelReducer(nn.Module):
    """1x1 reduction followed by BN/ReLU/dropout."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
        )

    def forward(self, x):
        return self.reduce(x)


class DGEB(nn.Module):
    """
    Differential Gated Enhancement Block.

    LayerNorm -> linear expansion into value/gate -> depthwise mixing (kernel configurable)
    of the value branch -> element-wise gating -> linear projection -> residual.
    """

    def __init__(self, dim=64, drop_path=0.0, mlp_ratio=4.0, kernel_size=3):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, hidden * 2)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size,
                                padding=kernel_size // 2, groups=hidden)
        self.proj_out = nn.Linear(hidden, dim)
        self.act = nn.SiLU()

    def forward(self, x):
        shortcut = x
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)          # B,H,W,C
        x = self.norm1(x)
        x = self.proj_in(x)                # B,H,W,2h
        v, g = x.chunk(2, dim=-1)
        v = v.permute(0, 3, 1, 2)          # B,h,H,W
        v = self.dwconv(v)
        v = v.permute(0, 2, 3, 1)          # B,H,W,h
        x = self.proj_out(v * self.act(g))
        x = x.permute(0, 3, 1, 2)
        return shortcut + x


class LRGCM(nn.Module):
    """
    Low-Resolution Global Context Module.

    Pools the feature map to a g x g grid, mixes it with three separable 3x3 convolutions
    (receptive field 1 + 3*(3-1) = 7, which exactly covers the grid), upsamples
    back to the original resolution and injects the result through an
    input-dependent channel gate. Every output position therefore sees the whole
    scene, while the cost is dominated by two 1x1 convolutions at full
    resolution rather than by full-resolution spatial mixing.
    """

    def __init__(self, dim=64, grid=7, drop_path=0.0, mlp_ratio=4.0, kernel_size=3):
        super().__init__()
        self.grid = grid
        self.pool = nn.AdaptiveAvgPool2d(grid)
        def sep_block():
            return nn.Sequential(
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
                nn.BatchNorm2d(dim), nn.GELU(),
                nn.Conv2d(dim, dim, 1, bias=False),
                nn.BatchNorm2d(dim), nn.GELU(),
            )
        self.body = nn.Sequential(*[sep_block() for _ in range(3)])
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.gate = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=True), nn.Sigmoid())

    def forward(self, x):
        h, w = x.shape[-2:]
        c = self.pool(x)
        c = self.body(c)
        c = F.interpolate(c, size=(h, w), mode='bilinear', align_corners=False)
        c = self.proj(c)
        return x + self.gate(x) * c


class AFM(nn.Module):
    """Adaptive Fusion Module: cross-differential gated fusion with channel attention."""

    def __init__(self, channels=64, r=4):
        super().__init__()
        inter = channels // r
        self.diff_conv = nn.Sequential(
            nn.Conv2d(channels, inter, 3, 1, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, channels, 3, 1, 1, bias=False),
        )
        self.att_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, channels, 1, bias=False),
        )
        self.att_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(channels, inter, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        xd = x2 - x1
        xlg = self.diff_conv(xd) + self.att_avg(xd) + self.att_max(xd)
        w = self.sigmoid(xlg)
        return x1 * w + x2 * (1 - w)


class DGSNet(nn.Module):
    """
    Differential Gated Sensing Network.

    Input  : x1, x2 of shape [H, W, C]
    Output : [H*W, class_count] class probabilities
    """

    def __init__(self, height: int, width: int, channel: int, class_count: int):
        super().__init__()
        self.class_count = class_count
        self.channel = channel
        self.height = height
        self.width = width

        self.diff_reduction = ChannelReducer(channel, 64)
        self.cat_reduction = ChannelReducer(channel * 2, 64)

        self.global_diff = DGEB(dim=64, drop_path=0.1, mlp_ratio=4.0)
        self.global_cat = DGEB(dim=64, drop_path=0.1, mlp_ratio=4.0)

        self.local_diff = LDC(64)
        self.local_cat = LDC(64)

        self.fuse_diff = AFM(64)
        self.fuse_cat = AFM(64)

        final_ch = 64 * 2
        self.head_norm = nn.LayerNorm(final_ch)
        self.head_drop = nn.Dropout(p=0.1)
        self.fc_out = nn.Linear(final_ch, 64)
        self.fc_out1 = nn.Linear(64, 32)
        self.fc_out2 = nn.Linear(32, class_count)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        x1 = torch.unsqueeze(x1.permute(2, 0, 1), 0)   # 1,C,H,W
        x2 = torch.unsqueeze(x2.permute(2, 0, 1), 0)

        xd = torch.abs(x2 - x1)
        xc = torch.abs(torch.cat([x1, x2], dim=1))

        fd = self.diff_reduction(xd)
        fc = self.cat_reduction(xc)

        gd = self.global_diff(fd)
        gc = self.global_cat(fc)

        ld = self.local_diff(fd)
        lc = self.local_cat(fc)

        out_d = self.fuse_diff(gd, lc)
        out_c = self.fuse_cat(ld, gc)

        fused = torch.cat([out_d, out_c], dim=1)
        out = torch.squeeze(fused, 0).permute(1, 2, 0)
        out = out.reshape(self.height * self.width, -1)

        out = self.head_norm(out)
        out = self.head_drop(out)
        out = self.fc_out(out)
        out = self.fc_out1(out)
        out = self.fc_out2(out)
        return F.softmax(out, dim=-1)


if __name__ == '__main__':
    torch.manual_seed(0)
    m = DGSNet(height=450, width=140, channel=155, class_count=2)
    print('params:', f'{sum(p.numel() for p in m.parameters()):,}')
    o = m(torch.randn(450, 140, 155), torch.randn(450, 140, 155))
    print('output:', tuple(o.shape))
