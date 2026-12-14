# 课程实验：关系顺序表示与学习压缩

此目录是小型、可独立运行的合成数据实验。它不依赖 HGB 数据，不产生真实图上的速度结论。

推荐新建 Python 3.10–3.12 环境，不要直接修改已有研究环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_toy_feasibility.py --out outputs/course_reproduction
```

默认配置：1400 节点，4 类关系，6 个关系对，6 维特征，3 个类别；种子 0–4。
`src/data.py` 构造图和标签，`src/experiment.py` 比较 7 种表示，`src/train.py` 训练和早停。
模型构造之前固定随机种子；确定性模式默认开启，但跨设备/依赖版本仍可能产生数值差异。

报告第 4 页结果对应 `../../03_实验结果/synthetic_5seeds/toy_results.csv`，共 35 行。
这些是已有五种子结果；本次材料整理未重新运行完整训练。不要拿旧版根目录结果与当前修正版本混用。
`run_from_npz.py` 支持外部响应输入；完整训练会写入 outputs/，本提交包没有隐藏下载或上传操作。
