# CircFormer　多任务审计与下一阶段实验

2026-12-12 · [第一轮数据审计](history/initial-audit.md) · [第二轮判别实验](REPORT.md) · [架构与实验计划](proposal/PLAN.md) · [复现说明](REPRODUCE.md)

**最值得检验的是整环上下文能否帮助模型在同一条 RNA 上区分不同蛋白对应的区域。** 全环 M1 加 1–3 元频率在已有候选的配对任务上为 66.02%。强局部融合为 65.72%。两者差值的宿主重采样区间为 −1.03 至 +1.62 个百分点。迄今没有同协议的独立多任务 SOTA 证据。

![Discrimination audit](results/discrimination.png)

| 核查问题 | 结论 | 证据 |
|---|---|---|
| 物种和起点 | 2,414 条阳性中 1,848 条为单一人源。小鼠与大鼠仅起点格式的 AUROC 为 0.99874 和 0.99541 | [来源](results/species.json) · [逐样本](results/source_registry.csv) |
| 选型隔离 | 378 条验证样本出现在后续测试折中 | [折表](results/h4_overlap.csv) |
| 背景变化 | 本次独立拟合人源三缓存平均 AUROC 为 0.73315，更换背景为 0.59481 | [重新拟合](results/human_rerun.json) · [预测](results/human_scores.csv) |
| 定位 | 汇总 RBP30 AUROC 为 0.69889，将每环每蛋白的预测设成常数仍为 0.70056 | [分解](results/decomposition.json) · [环内](results/within.json) |
| 配对判别 | 2,235 条环的 17,919 对给定区间。冻结表征比较 16 种读出 | [统计](results/fair.json) · [融合参数](results/hybrid_readouts.npz) |
| 新目标能否改善 | 新增 15 臂共 75 次线性拟合，最高 65.50%，未超过 66.02% | [前测代码](code/assignment_pilot.py) · [结果](results/assignment.json) |
| 计算开销 | 8 条上限时全环更快，64 条上限时区间更快 | [计时](results/fair_benchmark.json) |

## 使用方式

在本目录运行。只查看汇总统计和图表无需模型。核查当前快照可运行 `sha256sum -c SHA256SUMS.txt`。使用安装了 PyTorch 的环境运行 `python -m unittest discover -s proposal -v` 可检查新架构的数学与输入输出约束。完整复现按 [运行说明](REPRODUCE.md) 执行，将产生新的结果和本地缓存。原始模型和序列由 [公开上游](https://modelscope.cn/datasets/xinshixiaojie/cirRNA) 通过校验清单重新取得。

## 阅读时需要区分的范围

- 第一轮旧电脑脚本没有包含在迁移包里，已据原审计记录重建检查与人源探针，保留原值和差异。
- 第二轮从 4,410 条人源记录中重建 4,090 条严格坐标子集。既有底座和 LoRA 是已训练模型。75 次新增前测使用缓存特征，不涉及主干重训。
- [下一阶段原型](proposal/model.py) 只做了 [5 项 CPU 测试](results/prototype_tests.txt)。[拟议矩阵](proposal/matrix.json) 用于实验规划，不是根目录 CLI 的配置文件。没有把提案分数当作已完成结果。
- 未标注不等于测量阴性，已知区间配对不等于从头发现。所有已见历史数据均属开发证据。原仓库训练实现保持不变。
