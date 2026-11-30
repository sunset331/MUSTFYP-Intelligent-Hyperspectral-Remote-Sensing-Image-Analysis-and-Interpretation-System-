# 项目交接文档 — 高光谱变化检测毕设（学生 C · 刘毅）

> 这份文档是给接手者（Codex / 任何人）的完整上下文。读完它，你应该能独立继续这个项目。

---

## 0. 一句话 + 当前状态

**一句话**：本毕设做的是**高光谱双时相变化检测**，最终方法叫 **DGSNet**——一个"无状态空间模型（SSM-free）的差分门控网络"，用门控卷积块替换 GLDMamba 里难部署的 SSM，配类分层划分 + 平衡损失，在 River（最难场景）上超过师兄 MSDistillCD +1.06 F1 点、与 GLDMamba 统计打平，同时整图推理快 118×（vs 师兄）、1.73×（vs GLDMamba）、无需编译 CUDA 扩展。

**当前状态**：代码和实验全部完成，论文（Word）已定稿，代码已分 5 批 push 到 GitHub。

---

## 1. 项目背景

- **学校**：澳门科技大学（MUST），理学士毕业设计（FYP）
- **导师**：Zhijing Ye（叶志京）
- **题目**：高光谱遥感影像智能分析与解译系统
- **三人分工**：
  - A：去噪与质量提升
  - B：特征提取与增强
  - C（**刘毅，本项目负责人**）：地物分类 / 变化检测 / 后处理 / 制图 / 评估
- **导师方向**：第三周起转向 **detection（变化检测）**，主方法 GLDMamba

---

## 2. 研究方向演变时间线（**重点，接手前必须理解**）

这个项目不是一开始就做 DGSNet 的，中间经历了多次方向调整和失败尝试。**理解这段演变，才能理解为什么最终方案长这样。**

| 时间 | 阶段 | 关键结论 |
|---|---|---|
| Week 1 (10-13) | HybridSN 分类 | 学生 C 做分类/检测/后处理/制图 |
| Week 3 (10-26) | 转向 detection + Mamba | 主讲 GLDMamba（变化检测 Mamba 论文，DOI 10.1109/TGRS.2026.3701799） |
| Week 5 (11-09) | 搭 CUDA 环境 + **DGSNet 雏形** | 复现 GLDMamba，把 SSM 换成门控 CNN（MambaOut 交叉创新思想） |
| 11-10 | 门控块诊断 + **LR-GCM** | 发现 3×3 感受野太小；提 LR-GCM（低分辨率全局上下文） |
| 11-10 晚 | LR-GCM 失败 | 平衡损失后 LR-GCM ≈ 纯删除（无优势），定位改为"保留全局分支的便宜方式" |
| 11-16 | **MSDDNet**（多尺度自蒸馏） | 搬师兄 MSDistillCD 机制，失败：1% 无增益、0.1% 更差（弱 teacher 毒化 student） |
| 11-17 | **最终方案确立** | 门控差分块（DGEB）+ 类分层 + 平衡损失，20 种子验证成功 |
| 11-19 | 2×2 消融 + 效率修正 + 论文重写 | 平衡损失是主力（+3 点）、门控块次要（+1 点）；效率口径修正（1.73×） |
| 11-23 | 三模型对比 | 删 none、加师兄 MSDistillCD，确立 DGSNet 优势点 |
| 11-28 | GitHub 上传 | 5 批代码 push 到远程 |

**三个失败尝试（重要教训）**：
1. **门控卷积 k=3**：感受野太小（3 像素），River 上比"纯删除"还差 → 教训：感受野不够。
2. **LR-GCM**：低分辨率全局池化抹平边界 → 教训：全局不等于有用，关键是"全分辨率中等感受野"。
3. **MSDDNet**：自蒸馏在 0.1% 下弱 teacher 毒化 student → 教训：自蒸馏迁移不到全图模型。

**最终洞察**：SSM 的价值不是"全局感受野"，而是"**全分辨率中等感受野**"；一个门控块（核大小无关）就能补回它。

---

## 3. 当前方法：DGSNet

**全称**：Differential Gated Sensing Network（差分门控感知网络）

**核心组件**：
- **差分双分支输入**：差值图 `D = |x_t2 − x_t1|` + 拼接图 `C = Concat(x_t2, x_t1)`（继承 GLDMamba）
- **LDC（局部差分卷积）**：六方向差分核，训练六核推理合一（重参数化）
- **DGEB（门控差分块）**：`LayerNorm → 展开 value/gate 两路 → value 路深度卷积 → 门控 → 残差`，替换 SSM
- **AFM（自适应融合）**：用两路输入的"差"算融合权重，交叉配对
- **训练协议**：类分层划分（每类各取 1%）+ 平衡损失（wCE + Dice + 边界）

**关键发现**：
- 核大小无关：k=3 和 k=7 统计无差别（p=0.841），起作用的是门控块本身
- 分支对称性必须：diff 和 cat 两分支核必须对称，否则融合门被感受野错位污染

---

## 4. 实验协议（完整参数）

### 数据集（三个，都在 `F:\xwechat_files\wxid_nrj6y516zdms32_924a\msg\file\2026-11\datasets\`）

| 数据集 | 尺寸 | 波段 | 变化占比 | .mat 文件 |
|---|---|---|---|---|
| Farmland | 450×140 | 155 | 29.0% | farm06.mat(imgh) + farm07.mat(imghl) + label.mat(label) |
| River | 463×241 | 198 | 9.8% | river_before.mat + river_after.mat + groundtruth.mat(lakelabel_v1) |
| USA | 307×241 | 154 | 3.4% | USA_before.mat(img_before) + USA_after.mat(img_after) + USA_gt.mat(gt) |

### 训练协议

| 参数 | 值 |
|---|---|
| 划分 | **类分层**（每类各取 ratio），ratio = 0.01（1%）|
| 损失 | 平衡损失 = wCE + λ1·Dice + λ2·bnd，λ1=λ2=1（事先固定，不在测试集调）|
| 优化器 | Adam，lr=1e-4 |
| 学习率调度 | StepLR(step_size=30, gamma=0.9) |
| epochs | 300 |
| 阈值 | 0.5 |
| 种子 | River 20 种子（0-9 + 10-19），Farmland/USA 10 种子 |
| 评估指标 | OA、Precision、Recall、F1、IoU、pred_ratio |

### 模型配置（消融变量）

- `global_mode`：`none`（纯删除）/ `ssm`（GLDMamba 原版）/ `gated`（门控块，最终方案）
- `gate_kernel`：深度卷积核大小，3 / 7 / 9 / 11 / 15（结论：3≈7，核大小无关）
- `gate_kernel_cat`：拼接分支的核大小（结论：必须与 diff 分支对称）
- `gate_ratio`：扩展比例，2 / 4

---

## 5. 最终实验结果（三模型对比，1% 类分层协议）

### 精度（F1 %）

| 数据集 | MSDistillCD（师兄） | DGSNet（本方法） | GLDMamba |
|---|---|---|---|
| Farmland | 95.68 ± 0.22 | 95.71 ± 0.32 | 95.97 ± 0.34 |
| **River** | 78.88 ± 1.34 | **79.94 ± 1.08** | 80.38 ± 1.15 |
| USA | 90.70 ± 0.68 | 90.30 ± 0.45 | 90.63 ± 0.37 |

### 效率（River）

| 模型 | 参数 | 整图推理时间 | 需编译扩展 |
|---|---|---|---|
| MSDistillCD | 530,820 | 5740 ms（patch 式逐像素） | 否 |
| DGSNet | 564,130 | **48.6 ms**（全图一次前向） | 否 |
| GLDMamba | 617,122 | 84.1 ms | 是 |

### DGSNet 三个优势点
1. **精度**：River（最难场景）超师兄 +1.06 点，与 GLDMamba 差 0.44（p=0.168 不显著）
2. **速度**：整图推理快 118×（vs 师兄 patch 式）、1.73×（vs GLDMamba）
3. **免编译**：无需 CUDA 扩展，CPU 可跑

### 关键统计结果（配对检验，River 20 种子）
- 删 SSM 掉 1.44 点（p<0.001）
- 门控块补回 1.00 点（p=0.003）
- k3 vs k7 差 0.05（p=0.841，不显著）

---

## 6. 代码结构（文件地图）

项目根目录：`F:\projects\fyp\`

```
fyp/
├── code/                       # 核心模型（纯 PyTorch，无 SSM 依赖）
│   ├── dgsnet.py               #   ★ DGSNet 最终模型（LDC/DGEB/AFM/DGSNet）
│   └── msddnet.py              #   MSDDNet 实验（多尺度自蒸馏，已弃用）
├── GLDMamba/                   # 参考实现 + 实验脚本
│   ├── gldmamba_ref.py         #   ★ GLDMamba 消融封装（global_mode 三档 dispatch）
│   ├── run_rf.py               #   ★ 主实验（类分层+平衡损失+核/对称消融）
│   ├── run_loss.py             #   损失函数对照 + 数据加载/评估（被 run_rf import）
│   ├── run_msd.py              #   MSDDNet 实验
│   ├── bench_full.py           #   效率基准（参数/MACs/延迟/显存）
│   ├── analyze_final.py        #   ★ 20 种子配对统计
│   ├── analyze_2x2.py          #   ★ 结构×训练 2×2 消融统计
│   ├── stats_full.py / stats_k7.py  # 统计辅助
│   └── vmamba_ref.py / csms6s.py / csm_triton.py  # SSM 依赖（ssm 模式需要，需自编译内核）
├── MSDistillCD/                # 师兄基线（patch 式，改 train_ratio=0.01）
├── results/                    # 实验结果 JSON（逐 seed）
│   ├── rf_results.json         #   ★ 最终 RF 实验（含 off=0/10 两批种子）
│   ├── bench_full.json         #   效率基准结果
│   ├── msd_results.json / loss_ablation.json / gate_sweep.json / gate_cost.json
├── docs/                       # 论文 + 汇报
│   └── FYP_Paper_DGSNet_Word.docx  # ★ 最终论文
├── word/                       # 论文生成脚本（python-docx + OMML 公式）
│   ├── build_paper.py          #   生成入口（末尾自动用 Word COM 更新域）
│   ├── content_paper.py        #   论文内容
│   └── docx_kit.py             #   排版库（含 $...$ 内联公式支持）
├── .gitignore                  # 已排除 kernels/（84MB 编译产物）、__pycache__、*.pyd 等
└── README.md                   # 项目简介
```

**★ 标记 = 核心文件**，接手后优先看这些。

---

## 7. 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX 4060 Laptop 8GB（sm_89） |
| Python | 3.11（conda env `fyp`，位于 `F:\miniconda3\envs\fyp\python.exe`） |
| PyTorch | 2.14.1 + cu126 |
| CUDA 工具链 | conda 装的 CUDA 12.6（`CUDA_HOME=F:\miniconda3\envs\fyp\Library`），编译 SSM 内核用 |
| 关键依赖 | einops, timm, fvcore, thop, scipy, scikit-image, matplotlib |
| 论文生成 | 用**基环境** `F:\miniconda3\python.exe`（有 docx + lxml + latex2mathml），**不是** fyp 环境 |

**重要**：选择性扫描 CUDA 内核 `selective_scan_cuda_oflex.pyd` 是编译产物（在 kernels/，被 .gitignore 排除）。ssm 模式需要它，gated/none 模式不需要。

---

## 8. Git 仓库状态

- 远程：`https://github.com/sunset331/MUSTFYP-Intelligent-Hyperspectral-Remote-Sensing-Image-Analysis-and-Interpretation-System-.git`
- 分支：main
- git 元数据：`Yi Liu <219594386+sunset331@users.noreply.github.com>`（已配置，**后续 commit 别改成别的身份**）
- 已上传 5 批（代码部分）：.gitignore + README + code/ + GLDMamba 核心脚本
- **还没传**：results/、docs/（论文）、MSDistillCD/、word/
- **三人共用仓库**：A/B 加入时建议各自建分支再 merge，别直接 main 上互相 push

---

## 9. 待办事项（按优先级）

1. **Progress Report**（小组）：模板在 `E:\2. Progress Report Template (BIT)_20231124.docx`，三人合写，需要甘特图 + 软硬件列表，Methodology 要分"已实现/部分实现/未来实现"三档
2. **继续上传**：results/、docs/、word/、MSDistillCD 还没 push
3. **空间独立划分**（论文 Future Work 提了"待做"）：当前用类分层随机划分，有乐观性
4. **AUC-ROC / AUC-PR**：当前 metrics() 只存混淆矩阵，没存原始概率，要算 AUC 需改 metrics 重跑评估
5. **门控权重可视化**：验证"感受野匹配"假设（Table 4-3 对称性结论的机制）
6. **更深堆叠 DGEB**：看能否补上 River 上落后 GLDMamba 的 0.44 点

---

## 10. 关键注意事项（踩过的坑）

1. **嵌套 .git**：GLDMamba/ 和 tools/ 原本是 clone 来的第三方仓库，带嵌套 .git 会导致外层 `git add` 失效。已删除这些嵌套 .git（代码文件都在）。
2. **CUDA 版本**：系统 CUDA 13.3 与 PyTorch cu126 不匹配，必须用 conda 的 CUDA 12.6 工具链编译 SSM 内核。
3. **公式 OMML**：论文正文里含 `$...$` 的 Python 字符串必须用 raw string（`r'...'`），否则 `\b`→退格、`\t`→tab 会报 XML 错误。
4. **效率口径**：gate_cost.json 里的延迟（61.9ms）是旧的不规范测量，正确的 bench_full.py 测量是 48.6ms。
5. **核大小结论**：Table 4-3（3 种子）里 7×7 看起来高 0.66，但那是 3 种子噪声；20 种子的结论是 k3≈k7（p=0.841）。
6. **元数据**：commit 作者必须是 Yi Liu，不要改成 Claude/AI 身份。
7. **非确定性**：同一 seed 两进程跑结果有 ±0.003 差异，原因未定位，论文里如实写了"未定位"。

---

## 附：Obsidian 笔记（刘毅的汇报材料，在 `F:\笔记\学习笔记\FYP毕设\`）

- `FYP_DGSNet方法与实验完整说明.md` — 零基础完整说明（每版改动 + 每个参数）
- `FYP_DGSNet方法论精讲.md` — Chapter 3 方法论逐节讲解
- `FYP_DGSNet第四章实验数据精讲.md` — Chapter 4 每张表数据讲解（汇报主力）
- `FYP_GitHub上传与进度同步计划书.md` — GitHub 上传计划
