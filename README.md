# 多关系图节点分类中的关系顺序建模与初步实验

深度学习课程设计代码包。通过保留不同关系传播顺序的信息，比较基础表示、顺序组合和学习压缩等方法在节点分类中的表现。

## 目录

- `02_代码/feasibility_pack/`：可独立运行的合成数据实验，包含七种比较模型、配置、训练入口和外部 NPZ 输入工具。
- `02_代码/hgb_order/`：HGB 多关系图节点分类代码、预算选择入口和环境说明。
- `02_代码/核对实验汇总.py`：仅依赖 Python 标准库的实验汇总一致性检查。
- `03_实验结果/`：五个种子的合成实验记录、汇总、示例输入与初步真实数据结果。

## 1. 无需训练的快速检查

在仓库根目录运行：

```powershell
python "02_代码/核对实验汇总.py"
```

预期显示 `PASS: 35 records; 7 model summaries matched.`。该检查验证 CSV/JSON 汇总一致，不代表重新训练模型。

## 2. 运行独立合成实验

建议使用 Python 3.10–3.12 和独立虚拟环境：

```powershell
cd "02_代码/feasibility_pack"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_toy_feasibility.py --out outputs/course_reproduction
```

Linux/macOS 使用 `.venv/bin/python` 代替 Windows 环境路径。默认生成小型多关系图，运行五个随机种子、七种模型。详细设置见该目录 README 与 `configs/toy.json`。

## 3. HGB 实验

进入 `02_代码/hgb_order/`，按其 README 安装依赖并准备数据。此部分依赖 PyTorch 和 PyTorch Geometric；不随仓库发布大型原始数据集。

```powershell
python -m experiments.hgb_adaptive_order --help
```

真实数据表属于初步结果汇总，不附完整逐轮训练日志；当前代码快照不保证逐位重建历史数值。合成实验结果含 35 条逐种子记录，可用上述脚本核对。本次代码包整理未重新运行完整训练；不同设备和依赖版本的重跑结果可能有差异。名义响应项数不等于实际运行时间或加速比。

## 公共工具与数据来源

- PyTorch：<https://pytorch.org/>
- PyTorch Geometric 与 HGBDataset：<https://pytorch-geometric.readthedocs.io/>
- Heterogeneous Graph Benchmark：<https://github.com/THUDM/HGB>
- NumPy、SciPy、scikit-learn：数值计算及评估工具，依赖范围见各子目录 `requirements.txt`。
- 合成图由本仓库 `feasibility_pack/src/data.py` 生成。

本仓库只提供课程代码和配套小型实验文件，不包含报告、个人信息文件或原始研究文档。代码运行生成的 `outputs/`、缓存、虚拟环境和模型检查点不纳入版本控制。
