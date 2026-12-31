# Evaluation Datasets

Evaluation-only datasets live here, grouped by capability. Generated classifier
training, validation, and test splits remain under `data/classifier/dataset/`; they
are local model artifacts and are excluded from Git. Their reports remain in
`data/classifier/reports/` because the acceptance API reads those paths.

Do not put real customer data here. Add only reviewed, anonymized examples and
record dataset provenance and intended split when introducing new datasets.

## RAG 双引擎评测资产

题集与结果分开保存：冻结输入留在本目录，运行生成的 JSON/TXT 报告留在
`data/baseline/reports/`。不要把机器报告复制进 `docs/`；面向人的验收总结
放在 `docs/reports/`。

| 评测范围 | 冻结题集 | 用途与口径 |
| --- | --- | --- |
| AgenticRAG / 知识路 GraphRAG | [`baseline/complex_questions.jsonl`](baseline/complex_questions.jsonl)、[`baseline/stress_questions.jsonl`](baseline/stress_questions.jsonl)、[`baseline/guard_questions.jsonl`](baseline/guard_questions.jsonl) | 80 道复杂题 + 280 道压力题 + 60 道守卫题；420 题主集用于知识路基线、补检和图谱对照，守卫题用于安全与简单题回归 |
| 售前旧查询基线 | [`baseline/presales_query_questions.jsonl`](baseline/presales_query_questions.jsonl) | 18 条预填 entities 的历史数据，仅供旧报告追溯，已不参与当前验收 |
| 售前 Text-to-SQL 历史基线 | [`baseline/presales_text_to_sql.jsonl`](baseline/presales_text_to_sql.jsonl) | 原始 6 条历史问句，仅用于追溯旧报告 |
| 售前 Text-to-SQL v1 业务验收 | [`baseline/presales_text_to_sql_v1.jsonl`](baseline/presales_text_to_sql_v1.jsonl) | 22 条冻结问句，含多轮上下文、人工编写的参考 SQL、问题族和澄清题；`make eval-presales-sql` 使用真实模型与专用只读 MySQL 逐题对照。参考查询和模型查询使用同一当前目录库，目录数据变化可能改变结果；这不是隔离 fixture，也不代表线上准确率 |
| 普通 RAG 回归 | [`rag/eval_rag.jsonl`](rag/eval_rag.jsonl) | 原有混合检索与重排质量回归；与构造的压力题分开报告 |

结果追溯入口：

- [`baseline/reports/baseline_report.txt`](../../data/baseline/reports/baseline_report.txt)：当前知识路基线。
- [`baseline/reports/agentic_report.txt`](../../data/baseline/reports/agentic_report.txt)：AgenticRAG 对照结果。
- [`baseline/reports/graph_report.txt`](../../data/baseline/reports/graph_report.txt)：知识路 GraphRAG 结果。
- [`baseline/reports/presales_text_to_sql_v1_report.json`](../../data/baseline/reports/presales_text_to_sql_v1_report.json)：售前 Text-to-SQL v1 的真实模型与只读 MySQL 逐题结果。
- [`baseline/reports/ablation_report.txt`](../../data/baseline/reports/ablation_report.txt)：四臂消融与引擎归因。
- [`baseline/reports/routing_report.txt`](../../data/baseline/reports/routing_report.txt) 与 [`baseline/reports/e2e_graph_report.txt`](../../data/baseline/reports/e2e_graph_report.txt)：生产路由和端到端抽检。

数值解释以对应规格及 `docs/指标清单.md` 为准。上述题集是构造并冻结的业务基准，结果不能表述为线上准确率；小流量或 smoke 报告也不能替代全量报告。
