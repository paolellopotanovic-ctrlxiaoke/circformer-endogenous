# CircFormer Endogenous

CircFormer 对观测到的完整内源环和来源明确的非致病报告序列进行分析。输入是原始存储方向的 RNA、拓扑、可用的生物 BSJ 坐标及可选 BPP。H1 输出报告活性，H2 输出逐位 TIS、TTS 和编码分数，H3 对已观测序列中的 ORF 候选和父环给出排序分数。

主干复用 structRFM 的兼容参数，以整数谐波旋转位置编码替换可学习的绝对位置。图模块、序列模块、证据标签、损失和评估各自独立。详细执行步骤见 [服务器运行手册](docs/server.md)。数据字段见 [输入输出契约](docs/data_contract.md)。[实验矩阵](configs/experiment_matrix.yaml) 保存每个对照的配置和依赖。

| 分支 | 默认实验 |
| --- | --- |
| `main` | 全部实验与公共实现 |
| `exp/m1-topology` | 环拓扑、位置编码与 TTA |
| `exp/m2-structure` | BPP 模态、稀疏度与序列推理 |
| `exp/m3-reporter` | 报告系统池化、微调与监督强度 |
| `exp/m4-translation` | 位点预热、跨 BSJ ORF 与 RPF |
| `exp/m5-diagnostics` | 分层指标与观测候选回溯 |

## 本地检查

```bash
python -m pip install -e .
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
OMP_NUM_THREADS=1 circformer rotation-gate --config configs/fixture.yaml --output runs/cpu_rotation.json
circformer plan --output runs/plan.json
circformer arm-config --id M3-P2-lora --seed 43 --output runs/m3-p2-s43.yaml
```

实验分支会让 `circformer plan` 默认只取本分支的实验族。所有分支共享主干代码。
