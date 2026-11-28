# -*- coding: utf-8 -*-
"""River 四路 10-seed 的配对统计：none / gated k=3 / gated k=7 / ssm。"""
import numpy as np
from scipy import stats

none = np.array([0.7999, 0.7811, 0.7890, 0.7856, 0.7970, 0.7861,
                 0.7988, 0.7999, 0.7838, 0.7601])
k3 = np.array([0.7955, 0.7901, 0.8055, 0.7782, 0.8102, 0.7949,
               0.7873, 0.8105, 0.7952, 0.7775])
k7 = np.array([0.8036, 0.7943, 0.8143, 0.7878, 0.7936, 0.7880,
               0.7877, 0.8249, 0.7960, 0.7845])
ssm = np.array([0.8066, 0.7889, 0.7853, 0.7906, 0.8082, 0.8002,
                0.8099, 0.8261, 0.7921, 0.7991])


def report(a_name, a, b_name, b):
    d = a - b
    n = len(d)
    t, p_t = stats.ttest_rel(a, b)
    _, p_w = stats.wilcoxon(a, b)
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    p_sign = stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue * 2
    md = d.mean() * 100
    sd = d.std(ddof=1) * 100
    lo, hi = md + stats.t.ppf([0.025, 0.975], n - 1) * sd / np.sqrt(n)
    print(f'{a_name} vs {b_name}: diff={md:+.2f}pp  '
          f't={t:.2f} p={p_t:.3f}  W p={p_w:.3f}  sign {n_pos}/{n_neg} p={p_sign:.3f}  '
          f'CI=[{lo:.2f},{hi:.2f}]pp')


print('=== River 10-seed paired comparisons ===')
report('gated k3', k3, 'none', none)
report('gated k7', k7, 'gated k3', k3)
report('gated k7', k7, 'none', none)
report('ssm', ssm, 'gated k7', k7)
report('ssm', ssm, 'none', none)
