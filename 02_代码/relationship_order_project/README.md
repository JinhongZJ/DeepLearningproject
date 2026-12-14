# 多关系图中的关系顺序建模

深度学习课程设计 · 2026439144 林弘仪

本项目对应课程报告的关系顺序建模与初步实验部分，节选并整理自本人尚未发表、仍在完善中的工作。只保留课程报告使用的两个分支：真实图上的预算保留，以及合成任务上的先保留后压缩（STC），不附带其他研究模型或审计脚本。

## 1. 项目解决什么问题

同一组节点沿两种关系依次汇总信息时，先后顺序可能改变结果。对于关系 `r`、`s`，程序分别计算 `Y = S_r(S_s X)` 和 `Z = S_s(S_r X)`；括号内的传播先执行。

- **预算保留**：给每对关系的两种响应计算差异分数，选择前 K 对保留两个方向，其余保留固定方向。共有 P 对时，完整表示有 2P 个名义二阶项，预算表示有 P+K 项。
- **STC**：先拼接两种顺序，再用可训练的线性层压缩。报告中的合成任务将 72 维输入压回 36 维，与相加、直接拼接和四项控制实验比较。

真实图模型还保留一阶关系项。已选择关系对用平均项与差异项分别乘可训练权重，等价于对 Y、Z 使用独立权重，不是把选中的两种顺序固定等权相加。

## 2. 目录与代码职责

```text
relationship_order_project/
├── configs/
│   ├── toy.json                   原始五种子合成实验设置
│   ├── smoke.json                 两轮 CPU 流程检查
│   └── hgb/{acm,imdb,dblp}.json    真实图实验设置
├── src/order_project/
│   ├── data/
│   │   ├── synthetic.py           稀疏合成图、顺序响应、分层划分
│   │   ├── io.py                  响应 NPZ 读写与划分检查
│   │   └── hgb.py                 HGB 特征、关系矩阵与节点划分
│   ├── graph/
│   │   ├── operators.py           稀疏传播、行归一化、差异评分
│   │   └── selection.py           排序与前 K 对预算选择
│   ├── representations.py         七项合成表示/控制实验的输入构造
│   ├── models/
│   │   ├── probes.py              线性分类器与 STC 压缩层
│   │   └── budget.py              真实图预算层及单隐藏层分类器
│   ├── training/
│   │   ├── loop.py                合成训练、标准化、早停和随机种子
│   │   └── graph.py               多分类/多标签真实图训练
│   ├── evaluation/metrics.py      F1 指标和均值/样本标准差汇总
│   ├── experiment.py              合成实验模型构造与训练编排
│   └── utils/io.py                配置、环境信息和结果保存
├── scripts/
│   ├── run_toy.py                 合成实验入口
│   ├── run_hgb.py                 真实图预算选择与测试入口
│   └── validate_archive.py        无需训练的历史结果核对
├── tests/test_smoke.py            小规模自动测试
└── results/history/               报告的历史结果和来源校验信息
```

各 `__init__.py` 只负责定义 Python 包，不包含重复实现。实验入口负责读配置和保存结果，核心算法均在 `src/` 对应模块中实现。

## 3. 环境准备

建议在独立环境运行，避免修改已有研究环境。Python 3.9 或以上版本：

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

真实图入口额外需要 `requirements-hgb.txt`。依赖范围是课程版的兼容建议，不是历史训练环境的锁定文件。新运行会自动记录实际的软件版本。

## 4. 从最小检查开始

无需安装训练依赖即可核对报告已有数据：

```bash
python scripts/validate_archive.py
```

安装依赖后，运行七项自动测试和两轮小实验：

```bash
python -m unittest discover -s tests -v
python scripts/run_toy.py --config configs/smoke.json --output results/new_runs/smoke_01
```

完整合成实验沿用原始配置：1400 节点、4 类关系、每对响应 6 维、3 个类别、5 个种子。训练/验证/测试比例为 0.60/0.15/0.25，最多 220 轮，patience 35。

```bash
python scripts/run_toy.py --config configs/toy.json --output results/new_runs/toy_5seeds
```

如果只想对已保存的响应运行分类对照，也可以加 `--responses results/history/synthetic/toy_example_responses.npz`。此时配置中的种子只影响模型训练，所有运行使用同一个响应和划分，不能当作重新生成五份图的数据实验。

## 5. 合成对照与报告的对应

| 结果中的 model 名称 | 表示与目的 | 输入/最终维度 |
|---|---|---|
| canonical | 只保留一个固定顺序 | 36 / 36 |
| additive | 直接相加 Y+Z | 36 / 36 |
| nested | 两种顺序拼接 | 72 / 72 |
| stc | 拼接后学习压缩 | 72 / 36 |
| dup_canonical_stc | 重复同一方向，检查仅增宽是否足够 | 72 / 36 |
| dup_additive_stc | 重复相加表示，检查压缩层本身的影响 | 72 / 36 |
| node_shuffled_stc | 打乱反向响应的节点对应，检查配对信息 | 72 / 36 |

特征标准化只在训练节点上拟合；验证集用于早停，测试集只在恢复最佳验证参数后评价一次。种子在模型初始化之前设置，与原始修正版本保持一致。

## 6. 真实图预算分支

准备 HGB 数据缓存后，从项目根目录执行。首次使用 PyG 的 HGBDataset 可能需要下载数据；课程包不附带数据集。

```bash
python -m pip install -r requirements-hgb.txt
python scripts/run_hgb.py --config configs/hgb/acm.json --data-root data/hgb --phase select --output results/new_runs/acm_select
python scripts/run_hgb.py --config configs/hgb/acm.json --data-root data/hgb --phase test --selection results/new_runs/acm_select/selection.json --output results/new_runs/acm_test
```

IMDB、DBLP 只需替换对应配置和输出目录。选择阶段只评价验证集，冻结 K 后才能进入测试阶段；测试入口不根据测试结果调整 K。完整表示与预算表示使用相同的一阶权重、公共二阶权重及分类器初值。配置中的 `reported_budget` 记录报告既有 K，不会强制新的验证过程选出相同 K。

## 7. 已归档结果

| 合成表示 | 历史测试 Macro-F1，均值 ± 样本标准差 |
|---|---|
| 直接相加 | 0.4766 ± 0.0235 |
| 顺序拼接 | 0.8832 ± 0.0253 |
| STC | 0.9070 ± 0.0095 |

| 数据集 | 完整表示 Macro-F1 (%) | 预算表示 Macro-F1 (%) | K | 名义二阶项数 |
|---|---|---|---|---|
| ACM | 86.65 ± 0.14 | 86.48 ± 0.29 | 14 | 56 → 42 |
| IMDB | 62.47 ± 0.03 | 62.47 ± 0.03 | 4 | 30 → 19 |
| DBLP | 83.57 ± 0.27 | 83.46 ± 0.35 | 4 | 30 → 19 |

`results/history/synthetic/` 保存 35 条逐种子记录、JSON 汇总、图、示例 NPZ 和原始配置；`results/history/hgb/summary.csv` 保存三组真实图汇总。`results/history/provenance.json` 记录原始压缩包及合成结果的 SHA-256，可核对原文件未被整理过程改写。

新实验统一写入 `results/new_runs/<运行名称>/`，包括配置、环境、逐次记录和汇总；合成任务还保存各个种子的响应与图，真实图任务保存关系评分和预算选择记录。输出目录必须为空，避免覆盖历史结果。

真实图本次保留汇总级历史证据，没有补造缺失的逐种子日志或模型权重；当前整理过的入口用于重新运行课程实验，不声称在不同依赖或数据版本下逐位重建历史数值。名义项数变化也不等于已经测得运行加速。
