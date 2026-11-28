# -*- coding: utf-8 -*-
"""
bench_full.py — 完整效率基准

覆盖 GPT 建议的四个维度：
  Complexity : Parameters / MACs / FLOPs / Model Size
  Runtime    : Latency / Throughput / Pixels per second
  Memory     : Inference peak GPU / Training peak GPU / CPU peak RSS
  Training   : Time per epoch / Total training time (fixed epochs)

三档消融（同一套代码，只改全局分支）：
  ssm   = 原版 GLDMamba（官方选择性扫描核）
  none  = 去掉全局分支，不做替换
  gated = DGSNet（用门控卷积替换）

约定：MACs 由 thop 统计（一次乘加计 1 MAC）；FLOPs 按 1 MAC = 2 FLOPs 换算，文中必须声明。
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'code'))

OUT = os.path.join(HERE, '..', 'results', 'bench_full.json')

MODES = ['ssm', 'none', 'gated', 'gated7', 'lrgcm']
LABEL = {'ssm': 'GLDMamba', 'none': 'GLDMamba (global branch removed)',
         'gated': 'DGSNet (gated, r=4 k=3)', 'gated7': 'DGSNet (gated, r=4 k=7)',
         'lrgcm': 'LR-GCM (proposed)'}

# 三个数据集的真实输入尺寸
SIZES = {
    'Farmland': (450, 140, 155),
    'River': (463, 241, 198),
    'USA': (307, 241, 154),
}


def build(mode, h, w, c):
    from gldmamba_ref import GLDMamba
    torch.manual_seed(0)
    kw = {}
    gm = mode
    if mode == 'lrgcm':
        kw['gate_kernel'] = 7
    elif mode == 'gated7':
        gm = 'gated'
        kw['gate_kernel'] = 7
    return GLDMamba(height=h, width=w, channel=c, class_count=2, global_mode=gm, **kw)


def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(m):
    import tempfile
    fd, path = tempfile.mkstemp(suffix='.pth')
    os.close(fd)
    torch.save(m.state_dict(), path)
    size = os.path.getsize(path) / 1024 ** 2
    os.remove(path)
    return size


def count_macs(m, x1, x2):
    try:
        from thop import profile
        if torch.cuda.is_available():
            m = m.to('cuda')
            x1, x2 = x1.to('cuda'), x2.to('cuda')
        macs, _ = profile(m, inputs=(x1, x2), verbose=False)
        if torch.cuda.is_available():
            m.cpu()
            torch.cuda.empty_cache()
        return float(macs)
    except Exception as e:
        print('   [macs failed]', type(e).__name__, str(e)[:80])
        return None


def gpu_latency(m, x1, x2, warmup=10, iters=30):
    dev = torch.device('cuda')
    m = m.to(dev).eval()
    a, b = x1.to(dev), x2.to(dev)
    with torch.no_grad():
        for _ in range(warmup):
            m(a, b)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        m(a, b)
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
        ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record(); m(a, b); e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2], peak_mem


def gpu_training(m, x1, x2, iters=10):
    """一个 epoch = 一次整图前向+反向+更新"""
    dev = torch.device('cuda')
    m = m.to(dev).train()
    a, b = x1.to(dev), x2.to(dev)
    n = a.shape[0] * a.shape[1]
    idx = torch.randperm(n, device=dev)[: max(1, n // 100)]
    y = torch.randint(0, 2, (idx.numel(),), device=dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)

    for _ in range(2):   # warmup
        out = m(a, b)[idx]
        loss = torch.nn.functional.cross_entropy(out, y)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    ts = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = m(a, b)[idx]
        loss = torch.nn.functional.cross_entropy(out, y)
        opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    ts.sort()
    peak = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
    return ts[len(ts) // 2], peak


def cpu_latency(m, x1, x2, iters=1):
    try:
        import psutil
        proc = psutil.Process()
        m = m.to('cpu').eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(iters):
                m(x1, x2)
            dt = (time.perf_counter() - t0) / iters
        mem = proc.memory_info()
        return dt * 1000, getattr(mem, 'peak_wset', mem.rss) / 1024 ** 2
    except Exception as e:
        return None, None


def run_size(name, h, w, c, modes, epochs):
    print('=' * 70)
    print(f'[{name}] input {h}x{w}x{c}')
    print('=' * 70)
    x1 = torch.randn(h, w, c)
    x2 = torch.randn(h, w, c)
    out = {}
    for mode in modes:
        m = build(mode, h, w, c)
        p_tot, p_tr = count_params(m)
        size_mb = model_size_mb(m)
        macs = count_macs(m, x1, x2)
        flops = macs * 2 if macs else None
        lat, inf_mem = gpu_latency(m, x1, x2)
        ep_t, train_mem = gpu_training(m, x1, x2)
        cpu_lat, cpu_mem = cpu_latency(m, x1, x2)

        rec = dict(
            mode=mode, label=LABEL[mode],
            params_total=p_tot, params_trainable=p_tr,
            model_size_mb=round(size_mb, 2),
            macs_g=round(macs / 1e9, 4) if macs else None,
            flops_g=round(flops / 1e9, 4) if flops else None,
            latency_ms=round(lat, 2),
            throughput_scene_s=round(1000.0 / lat, 2),
            pixels_per_s=round(h * w * 1000.0 / lat, 0),
            infer_peak_mem_mb=round(inf_mem, 1),
            train_peak_mem_mb=round(train_mem, 1),
            epoch_time_s=round(ep_t, 3),
            total_train_s=round(ep_t * epochs, 1),
            cpu_latency_ms=round(cpu_lat, 1) if cpu_lat else None,
            cpu_peak_rss_mb=round(cpu_mem, 1) if cpu_mem else None,
        )
        out[mode] = rec
        print(f'  {LABEL[mode]:34s} params={p_tot:>9,}  MACs={rec["macs_g"]} G  '
              f'size={rec["model_size_mb"]} MB')
        print(f'  {"":34s} lat={rec["latency_ms"]} ms  fps={rec["throughput_scene_s"]}  '
              f'infer_mem={rec["infer_peak_mem_mb"]} MB  train_mem={rec["train_peak_mem_mb"]} MB')
        print(f'  {"":34s} epoch={rec["epoch_time_s"]} s  total({epochs})={rec["total_train_s"]} s  '
              f'cpu={rec["cpu_latency_ms"]} ms  rss={rec["cpu_peak_rss_mb"]} MB')
        m.cpu()
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--sizes', default='Farmland')
    ap.add_argument('--epochs', type=int, default=300)
    args = ap.parse_args()

    modes = args.modes.split(',')
    names = list(SIZES) if args.sizes == 'all' else args.sizes.split(',')

    result = {}
    if os.path.exists(OUT):
        with open(OUT, encoding='utf-8') as f:
            result = json.load(f)
    for nm in names:
        h, w, c = SIZES[nm]
        result[nm] = run_size(nm, h, w, c, modes, args.epochs)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('\nsaved:', OUT)


if __name__ == '__main__':
    main()
