# -*- coding: utf-8 -*-
"""
run_msd.py — 多尺度自蒸馏差分网络（MSDDNet）训练 / 评测

消融矩阵：
  B0  单尺度        --scales 1                  （= DGSNet 'none' + balanced loss，类分层基线）
  B1  多尺度无蒸馏   --scales 1,2,4              （各尺度分支各自用 GT 的 balanced loss）
  B2  多尺度+自蒸馏  --scales 1,2,4 --kd          （teacher CE + α·KL(student||teacher)）

协议：类分层划分（每类各取 ratio），ratio ∈ {0.01, 0.001}，10 seeds。
除上述开关外其余一致：Adam 1e-4、StepLR(30, 0.9)、300 epochs、阈值 0.5、
teacher 损失 = balanced_loss（λ1=λ2=1 固定）。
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
sys.path.insert(0, os.path.join(HERE, '..', 'code'))

from run_loss import load, boundary_band, balanced_loss, metrics
from msddnet import MSDDNet, kd_loss

OUT = os.path.join(HERE, '..', 'results', 'msd_results.json')


def split_indices(gt, seed, ratio):
    """类分层划分：每类各取 ratio 作训练集，其余作测试集（与 MSDistillCD 同款）。"""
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


def _ce_fn(loss, prob, y, idx, band):
    if loss == 'wce':
        return balanced_loss(prob, y, idx, band, lam1=0.0, lam2=0.0)
    return balanced_loss(prob, y, idx, band)


def run(name, scales, kd, temperature, alpha, seed, epochs, ratio, loss, device):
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

    model = MSDDNet(height=H, width=W, channel=B, class_count=2,
                    scales=scales, temperature=temperature, alpha=alpha).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.9)

    curve = {}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if len(scales) == 1:
            teacher = model(x1, x2)                       # logits [HW, 2]
            l = _ce_fn(loss, F.softmax(teacher, -1), y, tr, band)
        else:
            teacher, students = model(x1, x2, return_all=True)
            ce = _ce_fn(loss, F.softmax(teacher, -1), y, tr, band)
            if kd:
                l = ce + alpha * kd_loss(teacher, students, temperature)
            else:
                l = ce + sum(_ce_fn(loss, F.softmax(s, -1), y, tr, band)
                             for s in students)
        opt.zero_grad()
        l.backward()
        opt.step()
        sch.step()
        if ep in (0, 49, 99, 199, 299):
            curve[ep] = round(float(l.item()), 4)
    dt = time.time() - t0

    model.eval()
    with torch.no_grad():
        teacher = model(x1, x2)                           # logits
        prob = F.softmax(teacher, -1)[:, 1].cpu().numpy()
    m = metrics(g[te_np], prob[te_np])
    m.update(seed=seed, train_time_s=round(dt, 1), loss_curve=curve,
             params=sum(p.numel() for p in model.parameters()))
    print(f'  [scales={scales} kd={kd} seed={seed}] F1={m["F1"]:.4f} '
          f'P={m["P"]:.4f} R={m["R"]:.4f} pred_ratio={m["pred_ratio"]:.3f} ({dt:.0f}s)')
    model.cpu()
    torch.cuda.empty_cache()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='farmland')
    ap.add_argument('--scales', default='1,2,4')
    ap.add_argument('--kd', action='store_true')
    ap.add_argument('--temperature', type=float, default=2.0)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--ratio', type=float, default=0.01)
    ap.add_argument('--loss', default='balanced', choices=['balanced', 'wce'])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=300)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)
    scales = tuple(int(s) for s in args.scales.split(','))

    res = {}
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            res = json.load(f)

    runs = [run(args.dataset, scales, args.kd, args.temperature, args.alpha,
                i, args.epochs, args.ratio, args.loss, device) for i in range(args.seeds)]
    agg = {}
    for k in ['OA', 'P', 'R', 'F1', 'IoU', 'pred_ratio']:
        v = [r[k] for r in runs]
        agg[k] = dict(mean=float(np.mean(v)), std=float(np.std(v)))
    agg['runs'] = runs
    key = f'{args.dataset}|scales={args.scales}|kd={args.kd}|ratio={args.ratio}|loss={args.loss}'
    res[key] = agg
    print(f'  => {key}: F1={agg["F1"]["mean"]:.4f} ± {agg["F1"]["std"]:.4f}')

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print('saved:', OUT)


if __name__ == '__main__':
    main()
