# 多关系图节点分类中的关系顺序建模与初步实验

深度学习课程设计代码与实验结果。只保留报告涉及的关系顺序、直接相加、顺序拼接、STC 学习压缩和真实图预算保留，不包含报告正文、原始论文和其他研究分支。

## 目录

- `02_代码/relationship_order_project/`：统一代码项目，数据、图操作、模型、训练、评价各有对应模块。
- `02_代码/relationship_order_project/README.md`：方法介绍、模块职责、依赖与运行说明。
- `02_代码/relationship_order_project/configs/`：合成及真实图实验配置。
- `02_代码/relationship_order_project/tests/`：自动测试。
- `02_代码/relationship_order_project/results/history/`：历史结果与来源校验信息。
- `03_实验结果/`：合成任务逐种子记录与 ACM、IMDB、DBLP 结果汇总。

## 快速开始

```powershell
cd "02_代码/relationship_order_project"
python scripts/validate_archive.py
```

该检查只依赖 Python 标准库，核对 35 条记录、7 个模型、每个模型 5 个种子、3 个真实图数据集与 5 个历史文件校验值。

安装训练依赖后可运行测试和小规模实验：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/run_toy.py --config configs/smoke.json --output results/new_runs/smoke_01
```

完整合成实验使用 `configs/toy.json`。真实图入口为 `scripts/run_hgb.py`，依赖与数据准备见项目 README。大型数据集、模型检查点、缓存和新运行输出不上传。

## 结果说明

历史结果来自已有实验，并非本次整理时重新训练所得。合成任务保留逐种子记录，真实图保留汇总级证据；没有补造日志或权重。新运行写入 `results/new_runs/`，不覆盖历史结果。不同环境下重跑可能有差异，名义项数减少不等同于已测得运行加速。本次整理已通过 7 项自动测试和历史结果核对。
