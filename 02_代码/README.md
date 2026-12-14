# 代码使用总览

1. **无需训练的快速检查**：在此目录运行 `python 核对实验汇总.py`，只依赖 Python 标准库，验证 35 条原始记录与 JSON 汇总一致。
2. **独立小实验**：进入 `feasibility_pack/`，创建独立环境，安装 requirements.txt 后运行 `python run_toy_feasibility.py`。自动生成合成数据，比较 7 种模型。
3. **真实图入口**：`hgb_order/` 为选取的已有实现快照，需要准备 HGB 数据与 PyG，不承诺逐位重建历史汇总。

依赖文件为建议兼容范围，不是历史原始环境的精确锁定。提交包没有虚构旧运行的 Python/CUDA 版本。

本机默认 Anaconda 环境存在 NumPy 2 与旧 SciPy/scikit-learn 二进制不兼容，整理时没有改动该全局环境。推荐用独立环境，避免直接覆盖原环境的软件包。
