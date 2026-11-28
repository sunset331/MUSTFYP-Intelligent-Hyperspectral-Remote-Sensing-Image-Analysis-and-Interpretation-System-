# DGSNet — Differential Gated Sensing Network

无状态空间模型（SSM-free）的高光谱双时相变化检测网络。

用门控差分块（DGEB）替换 GLDMamba 的 SSM 全局分支，配类分层划分 + 平衡损失。
在 River（最难场景）上超过师兄 MSDistillCD **+1.06 F1 点**、与 GLDMamba 统计打平，
同时整图推理快 **118×**（vs 师兄 patch 式）、**1.73×**（vs GLDMamba），且**无需编译 CUDA 扩展**。

## 目录结构

| 目录 | 内容 |
|---|---|
| `code/` | 核心模型（`dgsnet.py` 最终方法，`msddnet.py` 多尺度自蒸馏实验） |
| `GLDMamba/` | 消融封装 + 训练/评测/效率/统计脚本 |
| `results/` | 实验原始结果（逐 seed JSON） |
| `docs/` | 论文（Word） |
| `word/` | 论文生成脚本（python-docx） |

## 环境

- Python 3.11 + PyTorch 2.14.1 (cu126)
- 选择性扫描 CUDA 内核需 conda CUDA 12.6 工具链自行编译

## 复现主实验（River 20 种子）

```bash
cd GLDMamba
python run_rf.py --dataset river --mode gated --gate_kernel 7 --gate_kernel_cat 7 \
    --seeds 10 --seed_offset 10 --epochs 300 --ratio 0.01
```

## 统计

```bash
python analyze_final.py    # 20 种子配对检验
python analyze_2x2.py      # 结构 × 训练 2×2 消融
```

## 数据

Farmland / River / USA 双时相高光谱数据集（.mat），类分层 1% 标签划分。

## 引用

- GLDMamba (Xie et al., 2026, TGRS)
- MSDistillCD (Zhang et al., 2026, TGRS)
- MambaOut (Yu & Wang, 2025, CVPR)
