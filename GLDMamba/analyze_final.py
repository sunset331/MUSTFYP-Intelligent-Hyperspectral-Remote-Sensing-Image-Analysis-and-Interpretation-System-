# -*- coding: utf-8 -*-
"""最终统计：River 20-seed 合并 + Farmland/USA 10-seed 配对。"""
import numpy as np
from scipy import stats

# River seeds 0-9 (round1) + 10-19 (round2)
none = np.array([0.7999, 0.7811, 0.7890, 0.7856, 0.7970, 0.7861, 0.7988, 0.7999, 0.7838, 0.7601,
                 0.7996, 0.7970, 0.8015, 0.7711, 0.7871, 0.8038, 0.7967, 0.7975, 0.7839, 0.7677])
k3 = np.array([0.7955, 0.7901, 0.8055, 0.7782, 0.8102, 0.7949, 0.7873, 0.8105, 0.7952, 0.7775,
               0.8060, 0.8051, 0.8012, 0.8040, 0.8026, 0.8136, 0.8025, 0.8004, 0.7937, 0.8045])
k7 = np.array([0.8036, 0.7943, 0.8143, 0.7878, 0.7936, 0.7880, 0.7877, 0.8249, 0.7960, 0.7845,
               0.8129, 0.7873, 0.8074, 0.7994, 0.8014, 0.7940, 0.8116, 0.8033, 0.7938, 0.8014])
ssm = np.array([0.8066, 0.7889, 0.7853, 0.7906, 0.8082, 0.8002, 0.8099, 0.8261, 0.7921, 0.7991,
                0.8133, 0.8120, 0.8026, 0.7895, 0.8130, 0.8208, 0.8012, 0.8172, 0.8054, 0.7941])

# Farmland 10-seed
f_none = np.array([0.9597, 0.9502, 0.9544, 0.9540, 0.9574, 0.9552, 0.9585, 0.9515, 0.9602, 0.9581])
f_k7 = np.array([0.9578, 0.9514, 0.9544, 0.9580, 0.9583, 0.9553, 0.9579, 0.9557, 0.9642, 0.9582])
f_ssm = np.array([0.9614, 0.9558, 0.9563, 0.9600, 0.9583, 0.9600, 0.9665, 0.9551, 0.9633, 0.9603])

# USA 10-seed
u_none = np.array([0.9054, 0.9107, 0.9053, 0.9014, 0.8984, 0.8987, 0.8922, 0.9019, 0.9068, 0.8991])
u_k7 = np.array([0.9043, 0.9114, 0.9030, 0.9063, 0.8991, 0.9012, 0.8949, 0.9027, 0.9079, 0.8994])
u_ssm = np.array([0.9103, 0.9116, 0.9000, 0.9074, 0.9059, 0.9080, 0.9009, 0.9076, 0.9090, 0.9028])


def report(a_name, a, b_name, b):
    d = a - b
    n = len(d)
    t, p_t = stats.ttest_rel(a, b)
    _, p_w = stats.wilcoxon(a, b)
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    p_sign = stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue * 2
    md, sd = d.mean() * 100, d.std(ddof=1) * 100
    lo, hi = md + stats.t.ppf([0.025, 0.975], n - 1) * sd / np.sqrt(n)
    # bootstrap CI
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(d, size=n, replace=True).mean() for _ in range(100000)]) * 100
    b_lo, b_hi = np.percentile(boot, 2.5), np.percentile(boot, 97.5)
    print(f'{a_name} vs {b_name}: diff={md:+.2f}pp  t={t:.2f} p={p_t:.3f}  '
          f'W p={p_w:.3f}  sign {n_pos}/{n_neg} p={p_sign:.3f}  '
          f'CI95=[{lo:.2f},{hi:.2f}]  bootCI=[{b_lo:.2f},{b_hi:.2f}]')


print('=== River 20-seed Mean ± Std ===')
for nm, a in [('none', none), ('gated k3', k3), ('gated k7', k7), ('ssm', ssm)]:
    print(f'  {nm:10s}: {a.mean()*100:.4f} ± {a.std(ddof=1)*100:.4f}')

print('\n=== River 20-seed paired ===')
report('gated k7', k7, 'none', none)
report('gated k3', k3, 'none', none)
report('gated k7', k7, 'gated k3', k3)
report('ssm', ssm, 'gated k7', k7)
report('ssm', ssm, 'none', none)

print('\n=== Farmland 10-seed Mean ± Std ===')
for nm, a in [('none', f_none), ('gated k7', f_k7), ('ssm', f_ssm)]:
    print(f'  {nm:10s}: {a.mean()*100:.4f} ± {a.std(ddof=1)*100:.4f}')
print('Farmland paired:')
report('gated k7', f_k7, 'none', f_none)
report('ssm', f_ssm, 'gated k7', f_k7)
report('ssm', f_ssm, 'none', f_none)

print('\n=== USA 10-seed Mean ± Std ===')
for nm, a in [('none', u_none), ('gated k7', u_k7), ('ssm', u_ssm)]:
    print(f'  {nm:10s}: {a.mean()*100:.4f} ± {a.std(ddof=1)*100:.4f}')
print('USA paired:')
report('gated k7', u_k7, 'none', u_none)
report('ssm', u_ssm, 'gated k7', u_k7)
report('ssm', u_ssm, 'none', u_none)
