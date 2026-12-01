# 服务器执行手册

## 安装与冻结资产

在 3 张 RTX 3090 可见的 CUDA 环境安装与驱动匹配的 PyTorch，再安装项目、ViennaRNA、MMseqs2 和与 PyTorch ABI 匹配的 FlashAttention。固定各组件版本，并记录在每次运行的环境清单中。

```bash
python -m pip install -e '.[checkpoint,structure]'
python -m pip install flash-attn --no-build-isolation
python -m unittest discover -s tests -v
```

使用 structRFM 官方预训练权重，已知的制品修订为 `5fca714bd82815c65a83d12d008a7b217ae57224`。已核对该版本权重的 SHA-256 为 `f6fb2c0770e5d4f5b19bdc899572d36b0d0873776b720c973ca508de6b56adfb`。权重目录需有 `config.json`、`tokenizer.json` 和 `model.safetensors`。导入回执记录 SHA-256 及映射张量数。基准的原始版本和暴露清单单独冻结。[structRFM 官方制品](https://huggingface.co/heqin-zhu/structRFM/tree/5fca714bd82815c65a83d12d008a7b217ae57224)

## 数据准备

1. 从服务器冻结的来源包导出每个源及任务。将可审核的成熟环、线性位点、报告测量、RPF 阴阳及 MS 兼容 ORF 分别映射到同一数据契约。若输入是 Parquet，映射文件使用 `columns`、`constants`、可选 `include_if`，交给 `circformer normalize`。只有来源已通过范围审核才能给审核字段设置常量。
2. 对五折分别生成 JSONL。同一折的各任务和评估组放进同一份文件，保留冻结的 `group_id`。MS 及留出家族统一排他。核对 MS 排他清单是否涵盖附件规定的 27 个基因、86 个转录本和 43 个 ORF。种子 TSV 使用 `record_id`、`host_gene_id`、`transcript_id`、`orf_id` 四列，一行可只填已知项。具体评估折和种子清单随服务器数据准备。
3. 提前缓存结构。循环和线性折叠应分别保留。`--allow-lonely-pairs` 的输出放到另一个文件并单独生成审计回执。长序列分批先测 ViennaRNA 内存和耗时。
4. 对每个最终输入文件执行同源搜索与审计，随后冻结文件。流程只剔除训练侧记录。哈希绑定搜索结果、种子和训练文件。

```bash
circformer structure-cache --dataset data/fold0.records.jsonl --mode linear_bpp --mode circular_bpp --output data/fold0.bpp.jsonl
circformer homology --dataset data/fold0.bpp.jsonl --seeds data/ms29_host_gene_exclusions.tsv --hits runs/fold0.hits.tsv --output runs/fold0.search.json
circformer audit --dataset data/fold0.bpp.jsonl --seeds data/ms29_host_gene_exclusions.tsv --hits runs/fold0.hits.tsv --search-receipt runs/fold0.search.json --output runs/fold0.audit.json
```

## 门禁与各实验线

**Gate 0** 保存数据排他回执和 GPU 几何回执。下列命令用随机输入验证坐标与数值一致性，用规定长度测真实算子吞吐。数据回执仍需逐折审核。另用 `--stress-structure` 检查非零结构门的数值稳定性。该模式写独立回执，不作为零门初始化回执。

```bash
circformer rotation-gate --production --config configs/cpt_b.yaml --init-bert checkpoints/structrfm --output runs/gate_0.json
```

**Gate 1** 先跑 M3-P0 至 P3 和 M4-R0 至 R4。可用 `arm-config` 将矩阵一项转成固定配置。R4 先用线性位点数据训练 `M4-R4-sites`，再以 `M4-R4` 配置覆盖推理并转移到环。P2 对比冻结、全量和 LoRA，P3 使用连续与二值监督。汇总实际运行、来源覆盖和指标之后，由执行人写入 `gate_1.json`，使用 `scope=production_stage_1` 与 `status=passed`。实际效果以对照和置信区间验收。

```bash
circformer arm-config --id M3-P3 --seed 42 --output runs/m3-p3.yaml
scripts/launch_3090.sh 1 runs --config runs/m3-p3.yaml --dataset data/fold0.bpp.jsonl --eligibility runs/fold0.audit.json --init-bert checkpoints/structrfm --output runs/m3-p3-42/fold0
circformer predict --checkpoint runs/m3-p3-42/fold0/checkpoint.pt --dataset data/fold0.bpp.jsonl --eligibility runs/fold0.audit.json --split test --output runs/m3-p3-42/fold0/test.jsonl
circformer report --dataset data/fold0.bpp.jsonl --predictions runs/m3-p3-42/fold0/test.jsonl --output runs/m3-p3-42/fold0/metrics.json
```

**Gate 2** 顺序训练 `configs/cpt_a.yaml` 和 `configs/cpt_b.yaml`。CPT-A 从 structRFM 初始化，CPT-B 从 CPT-A 检查点初始化。CPT 使用的全量或代表性子集及上限由服务端数据包控制。获得两个阶段的训练回执和权重后，执行人写入 `gate_2.json`，使用 `scope=production_stage_2` 与 `status=passed`。

**Gate 3** 运行 M2、P4/P5、R5 和 M5。R5 以 H2 权重开始下游训练，并通过 `--reporter-init` 加载 P4 或 P5 的 H1 查询头。要测试 CPT 加 H2 的增益，先从 CPT-B 继续线性位点预热，再传给 R5。组簇配对比较使用 `report --baseline`，默认 1,000 次重采样。重注释切片用验证集定阈后给 `report --threshold`。预测候选保留来源和坐标。

## 对照的执行边界

- 外部 EVA、RNA-FM、UTR-LM、IRES-LM、IRESeek、DeepCIP、TranslationAI 和数据库原生分数在其冻结版本运行，再按数据契约接入。M1 A2 外部预测需完成八切点旋转、坐标还原和分数聚合。项目内训练的模型可用 `rotation_tta` 完成同样的聚合。
- A0 配置按绝对位置的长度上限评估，并以共同长度子集比较。超限的独立滑窗结果用外部预测接口导入，单列其覆盖情况。
- `circformer heuristic` 支持 M4 的 `uniform` 和 `longest`。断点坐标和 ORF 一致性在联表前检查。
- P5 的差值训练只使用 `paired_normalization_id` 已审核的共尺度数据。RPF 训练只使用实测支持和有覆盖的阴性。所有显存、速度和真实数据指标由服务器产生。
- 此工程包含标准输入适配和每折运行入口。完整 V6 映射、外部预测、五折清单、MS 排他种子和最终训练结果由实际数据和外部工具补齐。
