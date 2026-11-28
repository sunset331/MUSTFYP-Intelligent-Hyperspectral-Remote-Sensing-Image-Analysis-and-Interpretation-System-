# -*- coding: utf-8 -*-
"""River 2x2 消融：结构(gated vs none) × 损失(balanced vs CE)，配对统计。"""
import numpy as np
from scipy import stats

none_ce = np.array([0.7896, 0.7453, 0.7565, 0.7668, 0.7638, 0.7553, 0.7702, 0.7864, 0.7259, 0.7122])
none_bal = np.array([0.7999, 0.7811, 0.7890, 0.7856, 0.7970, 0.7861, 0.7988, 0.7999, 0.7838, 0.7601])
gated_ce = np.array([0.7769, 0.7889, 0.7748, 0.7471, 0.7776, 0.7613, 0.7778, 0.7863, 0.7854, 0.7688])
gated_bal = np.array([0.8036, 0.7943, 0.8143, 0.7878, 0.7936, 0.7880, 0.7877, 0.8249, 0.7960, 0.7845])


def rpt(a, b, label):
    d = a - b
    t, p = stats.ttest_rel(a, b)
    _, pw = stats.wilcoxon(a, b)
    print(f'{label:34s} diff={d.mean()*100:+.2f}pp  t={t:.2f} p={p:.3f}  W p={pw:.3f}  '
          f'CI=[{(d.mean()-d.std(ddof=1)/np.sqrt(len(d))*stats.t.ppf(.975,len(d)-1))*100:.2f},'
          f'{(d.mean()+d.std(ddof=1)/np.sqrt(len(d))*stats.t.ppf(.975,len(d)-1))*100:.2f}]')


print('2x2 均值:')
print(f'  none+CE      = {none_ce.mean()*100:.4f}')
print(f'  none+bal     = {none_bal.mean()*100:.4f}')
print(f'  gated+CE     = {gated_ce.mean()*100:.4f}')
print(f'  gated+bal    = {gated_bal.mean()*100:.4f}')
print()
print('四个效应（配对）:')
rpt(gated_ce, none_ce, '结构效应(CE下): gatedCE - noneCE')
rpt(gated_bal, none_bal, '结构效应(bal下): gatedBal - noneBal')
rpt(none_bal, none_ce, '损失效应(none上): noneBal - noneCE')
rpt(gated_bal, gated_ce, '损失效应(gated上): gatedBal - gatedCE')
# 交互：结构收益是否依赖损失
inter = (gated_bal - none_bal) - (gated_ce - none_ce)
t, p = stats.ttest_rel(gated_bal - none_bal, gated_ce - none_ce)
print(f'{"交互(结构×损失)":34s} diff={inter.mean()*100:+.2f}pp  t={t:.2f} p={p:.3f}')
