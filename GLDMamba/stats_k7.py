# -*- coding: utf-8 -*-
"""计算 River 上 gated k=7 vs none 的配对统计（t / Wilcoxon / 符号 / CI）。"""
import numpy as np
from scipy import stats

none = np.array([0.7999, 0.7811, 0.7890, 0.7856, 0.7970, 0.7861,
                 0.7988, 0.7999, 0.7838, 0.7601])
k7 = np.array([0.8036, 0.7943, 0.8143, 0.7878, 0.7936, 0.7880,
               0.7877, 0.8249, 0.7960, 0.7845])

d = k7 - none
n = len(d)

t, p_t = stats.ttest_rel(k7, none)
w, p_w = stats.wilcoxon(k7, none)  # two-sided, zero_method default
n_pos = int((d > 0).sum())
n_neg = int((d < 0).sum())
n_zero = int((d == 0).sum())
p_sign = stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue * 2  # two-sided

mean_d = d.mean()
sd_d = d.std(ddof=1)
se = sd_d / np.sqrt(n)
ci_lo, ci_hi = mean_d + stats.t.ppf([0.025, 0.975], n - 1) * se
dz = mean_d / sd_d

print(f'n={n}')
print(f'mean diff = {mean_d*100:.4f} pp (sd {sd_d*100:.4f})')
print(f'paired t = {t:.4f}, p = {p_t:.4f}')
print(f'Wilcoxon W = {w:.4f}, p = {p_w:.4f}')
print(f'sign: {n_pos} pos / {n_neg} neg / {n_zero} zero, p = {p_sign:.4f}')
print(f'95% CI = [{ci_lo*100:.4f}, {ci_hi*100:.4f}] pp')
print(f"Cohen dz = {dz:.4f}")

# bootstrap CI (paired, 100k resamples)
rng = np.random.default_rng(0)
boot = np.array([rng.choice(d, size=n, replace=True).mean() for _ in range(100000)])
print(f'bootstrap 95% CI = [{np.percentile(boot, 2.5)*100:.4f}, '
      f'{np.percentile(boot, 97.5)*100:.4f}] pp')
