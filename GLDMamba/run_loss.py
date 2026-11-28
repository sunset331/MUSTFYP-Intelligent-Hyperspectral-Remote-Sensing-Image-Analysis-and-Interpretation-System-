# -*- coding: utf-8 -*-
"""
run_loss.py — 损失函数对照实验（R1 / R2 / R4）

R1: GLDMamba   + 原始 masked cross-entropy
R2: 纯删除      + 原始 masked cross-entropy
R3: LR-GCM     + 原始 masked cross-entropy   （已有，见 arch_results.json）
R4: LR-GCM     + 类别平衡目标（wCE + Dice + 边界）

除损失外，其余条件完全一致：同一划分（由 seed 决定）、同一优化器、同一学习率、
同一 epoch 数、同一阈值（0.5）、同一评测代码。权重 λ1 = λ2 = 1 预先固定，不做调参。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'code'))

DATA_ROOT = r'F:/xwechat_files/wxid_nrj6y516zdms32_924a/msg/file/2026-11/datasets'
OUT = os.path.join(HERE, '..', 'results', 'loss_ablation.json')

DATASETS = {
    'farmland': dict(dir='Farmland', a='farm06.mat', akey='imgh', b='farm07.mat',
                     bkey='imghl', gt='label.mat', gtkey='label', mode='as_is'),
    'river': dict(dir='River', a='river_before.mat', akey='river_before', b='river_after.mat',
                  bkey='river_after', gt='groundtruth.mat', gtkey='lakelabel_v1', mode='div255'),
    'usa': dict(dir='USA', a='USA_before.mat', akey='img_before', b='USA_after.mat',
                bkey='img_after', gt='USA_gt.mat', gtkey='gt', mode='minus1'),
}


def load(name):
    c = DATASETS[name]
    base = os.path.join(DATA_ROOT, c['dir'])
    t1 = sio.loadmat(os.path.join(base, c['a']))[c['akey']].astype(np.float32)
    t2 = sio.loadmat(os.path.join(base, c['b']))[c['bkey']].astype(np.float32)
    gt = sio.loadmat(os.path.join(base, c['gt']))[c['gtkey']].astype(np.int64)
    if c['mode'] == 'div255':
        gt = (gt > 0).astype(np.int64)
    elif c['mode'] == 'minus1':
        gt = gt - 1
    allx = np.concatenate([t1, t2], axis=0)
    mu = allx.mean(axis=(0, 1), keepdims=True)
    sd = allx.std(axis=(0, 1), keepdims=True)
    return (t1 - mu) / (sd + 1e-6), (t2 - mu) / (sd + 1e-6), gt


def boundary_band(gt, r=1):
    """形态学梯度得到的边界带（3x3）"""
    g = gt.astype(bool)
    dil = ndimage.binary_dilation(g, iterations=r)
    ero = ndimage.binary_erosion(g, iterations=r)
    return (dil ^ ero).reshape(-1)


def masked_ce(prob, y, idx):
    return F.nll_loss(torch.log(prob[idx] + 1e-8), y[idx])


def balanced_loss(prob, y, idx, band, lam1=1.0, lam2=1.0):
    """L = L_wCE + lam1 * L_Dice + lam2 * L_bnd，全部只在采样像素上计算"""
    p = prob[idx]                       # (n, 2)
    t = y[idx]
    n = t.numel()

    # 类别平衡加权交叉熵（权重来自采样集本身的类频率）
    counts = torch.bincount(t, minlength=2).float().clamp_min(1.0)
    w = (n / (2.0 * counts))
    wce = F.nll_loss(torch.log(p + 1e-8), t, weight=w)

    # 变化类的 Dice
    p1 = p[:, 1]
    y1 = (t == 1).float()
    dice = 1.0 - (2 * (p1 * y1).sum() + 1e-6) / (p1.sum() + y1.sum() + 1e-6)

    # 边界带内的平均绝对误差（带外采样点不参与）
    band_idx = band[idx]
    if band_idx.any():
        bnd = (p1 - y1).abs()[band_idx].mean()
    else:
        bnd = torch.zeros((), device=p.device)

    return wce + lam1 * dice + lam2 * bnd


def metrics(gt, prob):
    pred = (prob > 0.5).astype(np.int64)
    tp = int(((pred == 1) & (gt == 1)).sum()); fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum()); tn = int(((pred == 0) & (gt == 0)).sum())
    eps = 1e-12
    oa = (tp + tn) / max(tp + tn + fp + fn, 1)
    p = tp / max(tp + fp, eps); r = tp / max(tp + fn, eps)
    return dict(OA=oa, P=p, R=r, F1=2 * p * r / max(p + r, eps),
                IoU=tp / max(tp + fp + fn, eps),
                pred_ratio=(tp + fp) / max(tp + tn + fp + fn, 1),
                TP=tp, FP=fp, FN=fn, TN=tn)


def run(name, mode, loss, seed, epochs, ratio, device):
    from gldmamba_ref import GLDMamba
    torch.manual_seed(seed); np.random.seed(seed)
    t1, t2, gt = load(name)
    H, W, B = t1.shape
    n = H * W
    g = gt.reshape(-1)
    x1 = torch.from_numpy(t1).float().to(device)
    x2 = torch.from_numpy(t2).float().to(device)
    y = torch.from_numpy(g).long().to(device)
    band = torch.from_numpy(boundary_band(gt)).bool().to(device)

    perm = np.random.permutation(n)
    ntr = int(ratio * n)
    tr = torch.from_numpy(perm[:ntr]).long()
    te = torch.from_numpy(perm[ntr:]).long()

    kw = dict(gate_kernel=7) if mode == 'lrgcm' else {}
    model = GLDMamba(height=H, width=W, channel=B, class_count=2,
                     global_mode=mode, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.9)

    curve = {}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        prob = model(x1, x2)
        if loss == 'ce':
            l = masked_ce(prob, y, tr)
        else:
            l = balanced_loss(prob, y, tr, band)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if ep in (0, 49, 99, 199, 299):
            curve[ep] = round(float(l.item()), 4)
    dt = time.time() - t0

    model.eval()
    with torch.no_grad():
        prob = model(x1, x2).softmax(-1)[:, 1].cpu().numpy()
    m = metrics(g[te.cpu().numpy()], prob[te.cpu().numpy()])
    m.update(seed=seed, train_time_s=round(dt, 1), loss_curve=curve,
             params=sum(p.numel() for p in model.parameters()))
    print(f'  [{mode}/{loss} seed={seed}] F1={m["F1"]:.4f} P={m["P"]:.4f} R={m["R"]:.4f} '
          f'pred_ratio={m["pred_ratio"]:.3f} loss={list(curve.values())[-1] if curve else None} ({dt:.0f}s)')
    model.cpu(); torch.cuda.empty_cache()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='river')
    ap.add_argument('--mode', default='lrgcm')
    ap.add_argument('--loss', default='balanced', choices=['ce', 'balanced'])
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=300)
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)

    res = {}
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            res = json.load(f)

    runs = [run(args.dataset, args.mode, args.loss, i, args.epochs, 0.01, device)
            for i in range(args.seeds)]
    agg = {}
    for k in ['OA', 'P', 'R', 'F1', 'IoU', 'pred_ratio']:
        v = [r[k] for r in runs]
        agg[k] = dict(mean=float(np.mean(v)), std=float(np.std(v)))
    agg['runs'] = runs
    agg['loss_curve_mean'] = {
        str(ep): float(np.mean([r['loss_curve'].get(ep, float('nan')) for r in runs]))
        for ep in (0, 49, 99, 199, 299)}
    key = f'{args.dataset}|{args.mode}|{args.loss}'
    res[key] = agg
    print(f'  => {key}: F1={agg["F1"]["mean"]:.4f} ± {agg["F1"]["std"]:.4f}  '
          f'R={agg["R"]["mean"]:.4f} ± {agg["R"]["std"]:.4f}  '
          f'pred_ratio={agg["pred_ratio"]["mean"]:.3f} ± {agg["pred_ratio"]["std"]:.3f}')

    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    print('saved:', OUT)


if __name__ == '__main__':
    main()
