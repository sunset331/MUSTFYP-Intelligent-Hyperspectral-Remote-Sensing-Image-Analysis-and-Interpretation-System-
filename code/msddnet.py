# -*- coding: utf-8 -*-
"""
MSDDNet — Multi-Scale Self-Distilled Differential Network
多尺度自蒸馏差分网络

Full-image, Mamba-free hyperspectral change-detection network. It keeps the
differential dual-branch backbone of DGSNet (difference image + concatenation
image, six-direction differential convolution, cross-differential fusion) and
adds a resolution pyramid with self-distillation:

  - a shared differential encoder is applied at scales {1, 1/2, 1/4};
  - the full-resolution branch is the teacher (primary, kept at inference);
  - lower-resolution branches are students (auxiliary, dropped at inference),
    trained to match the teacher's soft targets via temperature-scaled KL.

Inference runs only the teacher branch, so it costs the same as a single-branch
DGSNet; the distillation term is computed over *all* pixels (no labels needed),
which is the label-efficiency mechanism under 0.1%/1% class-stratified labels.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from dgsnet import LDC, AFM, ChannelReducer


class MSDDNet(nn.Module):
    def __init__(self, height, width, channel, class_count,
                 scales=(1, 2, 4), temperature=2.0, alpha=1.0):
        super().__init__()
        self.height = height
        self.width = width
        self.class_count = class_count
        self.scales = tuple(int(s) for s in scales)
        self.temperature = float(temperature)
        self.alpha = float(alpha)

        # shared reduction (run once at full resolution)
        self.diff_reduction = ChannelReducer(channel, 64)
        self.cat_reduction = ChannelReducer(channel * 2, 64)

        # shared differential encoder (no global branch — the DGSNet 'none' path)
        self.local_diff = LDC(64)
        self.local_cat = LDC(64)
        self.fuse_diff = AFM(64)
        self.fuse_cat = AFM(64)

        # shared classification head (outputs logits, no softmax)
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

    def _encode(self, fd, fc):
        """Shared differential encoder: LDC local diff + AFM cross-diff fusion."""
        ld = self.local_diff(fd)
        lc = self.local_cat(fc)
        out_d = self.fuse_diff(fd, lc)
        out_c = self.fuse_cat(ld, fc)
        return torch.cat([out_d, out_c], dim=1)  # [B, 128, h, w]

    def _head(self, fused):
        """fused: [B, 128, H, W] -> logits [B*H*W, class_count]."""
        B, C, H, W = fused.shape
        x = fused.permute(0, 2, 3, 1).reshape(B * H * W, C)
        x = self.head_norm(x)
        x = self.head_drop(x)
        x = self.fc_out(x)
        x = self.fc_out1(x)
        x = self.fc_out2(x)
        return x

    def forward(self, x1, x2, return_all=False):
        # x1, x2: [H, W, C] -> [1, C, H, W]
        x1 = torch.unsqueeze(x1.permute(2, 0, 1), 0)
        x2 = torch.unsqueeze(x2.permute(2, 0, 1), 0)

        xd = torch.abs(x2 - x1)
        xc = torch.abs(torch.cat([x1, x2], dim=1))

        fd = self.diff_reduction(xd)   # [1, 64, H, W]
        fc = self.cat_reduction(xc)

        H, W = fd.shape[-2:]
        logits = []
        for s in self.scales:
            if s == 1:
                fd_s, fc_s = fd, fc
            else:
                fd_s = F.interpolate(fd, scale_factor=1.0 / s,
                                     mode='bilinear', align_corners=False)
                fc_s = F.interpolate(fc, scale_factor=1.0 / s,
                                     mode='bilinear', align_corners=False)
            fused_s = self._encode(fd_s, fc_s)          # [1, 128, h_s, w_s]
            if fused_s.shape[-2:] != (H, W):
                fused_s = F.interpolate(fused_s, size=(H, W),
                                        mode='bilinear', align_corners=False)
            logits.append(self._head(fused_s))          # [H*W, class_count]

        teacher = logits[0]
        if not return_all:
            return teacher
        return teacher, logits[1:]


def kd_loss(teacher_logits, student_logits, temperature=2.0):
    """
    Pure distillation term over *all* pixels:
        mean_s KL( softmax(teacher/T) || softmax(student_s/T) ) * T^2
    Label-free — the teacher's soft targets provide dense supervision.
    """
    if not student_logits:
        return torch.zeros((), device=teacher_logits.device)
    tp = F.softmax(teacher_logits.detach() / temperature, dim=1)
    losses = [
        F.kl_div(F.log_softmax(s / temperature, dim=1), tp, reduction='batchmean')
        * (temperature ** 2)
        for s in student_logits
    ]
    return torch.stack(losses).mean()


if __name__ == '__main__':
    torch.manual_seed(0)
    m = MSDDNet(height=450, width=140, channel=155, class_count=2)
    print('params:', f'{sum(p.numel() for p in m.parameters()):,}')
    x1 = torch.randn(450, 140, 155)
    x2 = torch.randn(450, 140, 155)
    teacher = m(x1, x2)
    print('teacher logits:', tuple(teacher.shape))
    t2, students = m(x1, x2, return_all=True)
    print('teacher2:', tuple(t2.shape), 'students:', [tuple(s.shape) for s in students])
    print('kd loss:', float(kd_loss(t2, students, 2.0).item()))
