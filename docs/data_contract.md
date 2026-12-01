# 输入输出契约

每折由一个冻结 JSONL 表描述。每行是一条观测，同一实体的多个测量可各有自己的 `id`，并共享防泄漏 `group_id`。归一化器接受 JSONL 或 Parquet 和字段映射。来源版本、实验名称、取值单位、测量条件与审核人由导出端保留在配套来源清单中。

| 字段 | 约束 |
| --- | --- |
| `id`, `source_id`, `group_id` | 非空，观测 ID 全表唯一；分组取模板或宿主同源簇 |
| `scope` | `endogenous_eukaryotic` 或 `nonpathogenic_reporter` |
| `exclude_viral_ires`, `unresolved_plasmid_mapping` | 审核后的布尔字段，分别要求 true、false |
| `sequence_rna`, `topology` | 大写 ACGU，`circular` 或 `linear` |
| `task`, `split` | `mlm`、`reporter`、`sites`、`rpf` 之一；`train`、`validation`、`test` 之一 |
| `bsj0` | 生物 BSJ 后第一位的 0-based 坐标。存储切口固定在 0。已测 RPF 行必须显式提供 BSJ |
| `host_gene_id`, `transcript_id`, `orf_id` | 证据提供时写入，用于精确排他 |
| `sequence_sha256` | 可选。线性序列直接取 SHA-256。圆环先取字典序最小旋转，再取 SHA-256 |
| `structure_edges_by_mode` | `circular_bpp` 或 `linear_bpp` 到 `[target0, source0, probability]` 列表的映射 |
| `opening_target` | 每碱基开放度，未知位置为 null |
| `circ_value`, `circ_class`, `linear_value`, `linear_class` | 独立可空的报告端点。连续量的单位与变换由来源清单定义 |
| `paired_normalization_id` | 仅在已证实可直接比较的配对连续端点上填写 |
| `position_labels` | `-100` 未知，`0` 已标 other，`1` TIS，`2` TTS |
| `coding_labels` | 每碱基 `0`、`1` 或 null |
| `rpf_detection` | `1` 实测支持，`0` 有覆盖的实测阴性，null 未知 |
| `verified_assay_negative` | RPF 标签为 0 时必须为 true |
| `compatible_orfs` | 验证用已审核候选集合，每项 `start` 和 `stop` 以密码子第一位定位，rolling 的 stop 为 null |
| 诊断扩展字段 | `distance_to_storage_cut`、`orf_topology`、`cross_bsj_pair_density`、`chromosome_partition`、`l0_annotation_complete`、`l0_orfs` |

`rpf` 只处理内源完整环。样本没有可评分的跨 BSJ 候选时，父环分数为空。预测记录按 `id` 联表。H1 的 `reporter_scores` 固定顺序为环连续、环二值 logit、线性连续、线性二值 logit。H2 的 `site_scores` 每位顺序为 other、TIS、TTS、coding。H3 另写 `rpf_score` 与 `orfs`。

外部模型输出应采用同一预测格式，并在配套清单记录工具及权重版本、运行设置、训练集暴露审计、坐标映射和预测覆盖。来源缺失保留 null。配对比较要求两侧纳入完全一致的观测 ID。可用分数的数量由报告逐端点输出。
