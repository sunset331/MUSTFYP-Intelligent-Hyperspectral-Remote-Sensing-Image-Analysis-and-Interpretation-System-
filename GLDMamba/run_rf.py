# -*- coding: utf-8 -*-
"""
run_rf.py — 感受野(RF)对照实验：把两个已验证的正向因素合并

因素1: 门控块深度卷积核 3x3 -> 7x7 (River +10.7 F1 点, 旧损失下实测)
因素2: 类分层划分 + 平衡损失 (pure deletion +6.3 点)

之前这两者从未在同一次实验里组合。本脚本统一用 类分层 + 平衡损失,
对照 GLDMamba 全局分支 mode = none / ssm / gated(k=3..k=15)。

用法:
  python run_rf.py --dataset river --mode gated --gate_kernel 7 --seeds 3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_loss import load, boundary_band, balanced_loss, masked_ce, metrics
from gldmamba_ref import GLDMamba

OUT = os.path.join(HERE, '..', 'results', 'rf_results.json')


def split_indices(gt, seed, ratio):
    """类分层划分（每类各取 ratio，其余作测试集）。"""
    rng = np.random.default_rng(seed)
    flat = gt.reshape(-1)
    tr_parts, te_parts = [], []
    for label in (0, 1):
        idx = np.flatnonzero(flat == label)
        ntr = max(1, int(round(idx.size * ratio)))
        perm = rng.permutation(idx)
        tr_parts.append(perm[:ntr])
        te_parts.append(perm[ntr:])
    tr = np.sort(np.concatenate(tr_parts)).astype(np.int64)
    te = np.sort(np.concatenate(te_parts)).astype(np.int64)
    return tr, te


def run(name, mode, gate_kernel, gate_kernel_cat, gate_ratio, seed, epochs, ratio, loss, device):
    t1, t2, gt = load(name)
    H, W, B = t1.shape
    g = gt.reshape(-1)
    x1 = torch.from_numpy(t1).float().to(device)
    x2 = torch.from_numpy(t2).float().to(device)
    y = torch.from_numpy(g).long().to(device)
    band = torch.from_numpy(boundary_band(gt)).bool().to(device)

    tr_np, te_np = split_indices(gt, seed, ratio)
    tr = torch.from_numpy(tr_np).long().to(device)

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = GLDMamba(height=H, width=W, channel=B, class_count=2,
                     global_mode=mode, gate_kernel=gate_kernel,
                     gate_kernel_cat=gate_kernel_cat,
                     gate_ratio=gate_ratio).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.9)

    curve = {}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        prob = model(x1, x2)                       # softmax prob [HW, 2]
        l = masked_ce(prob, y, tr) if loss == 'ce' else balanced_loss(prob, y, tr, band)
        opt.zero_grad()
        l.backward()
        opt.step()
        sch.step()
        if ep in (0, 49, 99, 199, 299):
            curve[ep] = round(float(l.item()), 4)
    dt = time.time() - t0

    model.eval()
    with torch.no_grad():
        prob = model(x1, x2)[:, 1].cpu().numpy()
    m = metrics(g[te_np], prob[te_np])
    m.update(seed=seed, train_time_s=round(dt, 1), loss_curve=curve,
             params=sum(p.numel() for p in model.parameters()))
    print(f'  [mode={mode} k={gate_kernel} loss={loss} seed={seed}] F1={m["F1"]:.4f} '
          f'P={m["P"]:.4f} R={m["R"]:.4f} pred_ratio={m["pred_ratio"]:.3f} ({dt:.0f}s)')
    model.cpu()
    torch.cuda.empty_cache()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='river')
    ap.add_argument('--mode', default='gated', choices=['none', 'ssm', 'gated', 'lrgcm'])
    ap.add_argument('--gate_kernel', type=int, default=7)
    ap.add_argument('--gate_kernel_cat', type=int, default=None)
    ap.add_argument('--gate_ratio', type=float, default=4.0)
    ap.add_argument('--ratio', type=float, default=0.01)
    ap.add_argument('--loss', default='balanced', choices=['ce', 'balanced'])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--seed_offset', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=300)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    res = {}
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            res = json.load(f)

    runs = [run(args.dataset, args.mode, args.gate_kernel, args.gate_kernel_cat,
                args.gate_ratio, args.seed_offset + i, args.epochs, args.ratio,
                args.loss, device)
            for i in range(args.seeds)]
    agg = {}
    for k in ['OA', 'P', 'R', 'F1', 'IoU', 'pred_ratio']:
        v = [r[k] for r in runs]
        agg[k] = dict(mean=float(np.mean(v)), std=float(np.std(v)))
    agg['runs'] = runs
    kd = args.gate_kernel if args.gate_kernel_cat is None else args.gate_kernel_cat
    key = (f'{args.dataset}|mode={args.mode}|kdiff={args.gate_kernel}|kcat={kd}'
           f'|r={args.gate_ratio}|ratio={args.ratio}|loss={args.loss}|off={args.seed_offset}')
    res[key] = agg
    print(f'  => {key}: F1={agg["F1"]["mean"]:.4f} ± {agg["F1"]["std"]:.4f}')

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print('saved:', OUT)


if __name__ == '__main__':
    main()
