# 课程实验：HGB 多关系节点分类

`src/` 和两个实验入口来自已有的同一实现快照。材料整理没有重新运行三组真实数据训练，不能保证这个快照逐位重建报告表 2 的历史汇总。

依赖：Python、PyTorch、PyG（torch-geometric）以及 requirements.txt 中的数值计算库。建议单独创建环境。数据由 PyG 的 HGBDataset 入口加载；本目录不附带大型原始数据，首次运行可能下载数据，网络不通时请手动准备 data/HGB/。

从此目录运行（CPU 小规模检查可用 --device cpu）：

```powershell
python -m experiments.hgb_adaptive_order --help
python -m experiments.hgb_adaptive_order --dataset ACM --feature-dim 32 --budget-values 14 28 --random-repeats 1 --max-epochs 300 --patience 30 --device cpu --validation-only --output results/acm_validation
```

以上命令仅检查验证集上的预算选择，不会生成报告中五次独立测试汇总。正式扩展应先用验证集确定预算，再冻结设置进行独立测试，不能反复看测试集挑预算。

注意：报告只展示部分分类结果和名义响应项数。此实现快照不是声称经过严格类型优化与算子融合的效率基准；所有方法应先公平移除结构无效路径，再研究实际时间/显存。本课程报告没有据此给出实测加速比。
