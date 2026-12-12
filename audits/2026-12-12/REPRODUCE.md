# CircFormer 判别任务实验包

本目录使用 [ModelScope 发布物](https://modelscope.cn/datasets/xinshixiaojie/cirRNA)。结论见 [REPORT.md](REPORT.md)，图见 [PDF](results/discrimination.pdf)。结果按 0–1 记录，除非另有说明。

## 复现

- 测试环境为 Python 3.11，PyTorch 2.8.0+cu128，单块 NVIDIA H20-3e。精确依赖版本见 `requirements.txt`。在本目录中，选择可用的支持 BF16 的 GPU，使用此环境运行 `bash run.sh`。脚本取可见设备的第 0 块。针对本机大显存卡，推理脚本设了 3.5% 的进程显存上限，前测上限为 3%，小卡需调整。用包内的 `source/tree.json` 和 `source/config.json` 固定上游清单和模型配置，下载 01、02、05、13 号包、M1 底座和五折 LoRA 并核验 SHA-256。原始模型和序列按需从上游获取。
- 执行脚本后，工作目录会保留 `work/out0.npz` 至 `work/out4.npz`，包括原始及半圈 logits 和仅受影响边界上的开链、错接对照。`work/dataset.json` 保存样本顺序、宿主、序列和区间。`work/labels.npz` 保存标签和偏移。`work/emb.npz` 保存三组冻结区间特征。已有的分折预测和解包目录会复用。要完全从头跑，请使用新的工作副本。时间、BF16 末位和不同设备的并行算子可能不同。
- 已有缓存时，`python code/verify.py` 独立求解融合读出并检查每对结果。`python code/paired.py`、`python code/mirror.py`、`python code/decompose.py` 复算三种诊断。`python code/fair.py` 重跑 16 种冻结表征及特征设置的五折比较。该脚本依赖 `code/paired.py`、`code/challenge.py` 和 `code/embed.py` 的产物。完整顺序见 `run.sh`。
- `check.py` 对照上游 13 号包的原始 CPU 模型、01 号包中选出的 LoRA 类和卷积头，需本地 transformers。原始依赖通过校验后在本地读取。对照用 7 条人源序列和相同权重，只检查实现，不构成完整评估重放。
- 这轮没有更新预训练和历史 LoRA。小模型每个外折只用三个训练折拟合，下一折选正则强度，当前折测试。全体已见历史数据用于研究开发。对照的数目及事后提出的子组未做多重性调整。

## 文件索引

| 文件 | 内容 |
|---|---|
| results/cohort.csv、manifest.json、geometry.json | 4,410 条原始记录去留、轨道顺序、区间多标情况 |
| results/pooled.json、decomposition.json | 汇总 AUROC、AP、环内配对占比、每环常数和距离对照 |
| results/within.json、position.json、mirror.json | 环内排序、训练折位置先验、两侧等距比较 |
| results/match.json、match_baseline.json | 当前 H4 输出、最初固定正则基线的区间匹配 |
| results/fair.json、nested_selection.json | 所有冻结读出和子组、逐折均值和选型 |
| results/hybrid.json、fair_pairs.npz | 以融合模型为参照的差值、样本下标和逐区间对得分 |
| results/hybrid_readouts.npz | 五折线性权重、均值、尺度、轨道顺序、区间 ID 和折外分数。特征顺序是区间内 84 个 1–3 元频率及全环 M1 区间平均的 768 维隐藏向量。模型输出是用于排序的连续分数 |
| results/ring_stats.npz、mirror.npz | 环内、区间及镜像位置匹配的明细，index 是 dataset.json 的零基下标，对应 cohort.csv 中 reason=include 的行序 |
| results/benchmark.json、fair_benchmark.json、reference.json | 时间测量、GPU 显存记录和 CPU 数值核对 |

`raw_minus` 与 `delta_ci` 始终指同一结果块**首列参照减去该方法**。`hybrid.json` 的参照为 kmer3_raw，`fair.json` 的 scores 参照为冻结 raw，其他 relative_to 块参照见字段名。`*_within` 在拟合时对同环各区间的特征和训练目标去均值。测试只对特征去均值。未使用测试标记构造输入。对位置和方向先验，按与原 H4 相同的三个训练折从重建子集中估计带平滑的注释比例。环内匹配排除没有正负变化的轨道。未注释不代表测量阴性。

## 新增检查

- `code/restore.py` 验证上游包。02 包只提取宿主表、作者记录与三份归档特征。根目录运行环境与本目录不同，请在本目录安装 `requirements.txt`，准备 curl 和 SHA-256 工具。复跑会改写结果，建议使用干净副本。校验清单仅约束提交的快照。
- `code/species.py` 对照 13 的实际评估 ID 与 02 的物种来源，生成 `results/source_registry.csv` 与 `results/species.json`。`code/split_audit.py` 只读 13 的划分和训练配置。`code/human_probes.py` 独立重建三缓存探针，具体实现与早期数值差异见 [第一轮审计](history/initial-audit.md)。查看逐样本结果时按 set 过滤。负一折代表外测五折平均，规范缓存行的 ID 指向实际查到的缓存。
- `code/assignment_pilot.py` 读取 `work/dataset.json`、`work/emb.npz`、`work/cluster_predictions.npz` 和 `results/fair_pairs.npz`，生成 `results/assignment.json` 与 `results/assignment_pairs.npz`。前者以各结果块名为参照，字段 reference_minus_method 是参照减方法。含全部 15 臂及 4 个历史对照。固定权重统计以宿主为单位，未校正多重比较。
- `results/upstream_tests.txt` 是仓库根目录既有的 7 项 CPU 测试记录。从仓库根目录运行 `PYTHONPATH=src python -m unittest discover -s tests -v` 可重复。
