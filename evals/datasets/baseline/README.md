# 模块一评测基线数据集

本目录是「模块一：评测基线 P0」的测试集，针对当前固定 RAG 管道在电商客服真实复杂问题上的能力短板设计，作为后续所有改造（Agentic RAG、知识图谱、长期记忆等）的对照基线。

## 文件说明

| 文件 | 规模 | 内容 |
|---|---|---|
| `complex_questions.jsonl` | 80 条 | 多跳 / 对比 / 全局 / 精确属性四类复杂问题，每类 20 条 |
| `memory_scenarios.json` | 25 问 / 6 会话 | 跨会话长期记忆场景，对齐 LongMemEval 五类能力 |
| `routing_labels.json` | 80 条旁路标签 | G0 步骤 0.4：每题 `route_expected`（both/text）、`mechanism_expected`（loop/graph/both/neither）、`knowledge_gap` 与诊断归因附加字段；与题目分离存放，冻结题目字节不变 |
| `guard_questions.jsonl` | 60 条守卫 | G0 步骤 0.4：30 简单 FAQ（RAG 评估集 A1–A15/B1–B15，延迟与零额外调用守卫）+ 15 应拒（D1–D15，业务范围外请求）+ 15 知识缺失（D16–D30，貌似域内但 KB 无此知识）；逐题带 `source` 溯源 |
| `stress_questions.jsonl` | 280 条压力层 | G0 步骤 0.6：业务规模压力基准，4 桶 × 70（filter/enumerate/compare/policy_applicability），每桶 易30/中25/难15；答案由结构化目录机械推导 |

## G0 资产口径（2026-11-21）

- 生成器：`evals/baseline/make_g0_assets.py`（含一致性断言，可重复执行）；诊断依据 `data/baseline/reports/g0_diagnosis.md`，协议见协同规格 §4.2/§4.4。
- `routing_labels.json` 的 `mechanism_expected` 表示"期望改善该题薄弱指标的主责机制"；通过且无薄弱指标的题为 `neither`；CP06 为 T_cal 可修案（`calibration_fixable=true`），GL09 为会员域已知残留（`known_residual=true`）。
- 守卫集红线：简单 FAQ 零额外调用、P95 无回归；应拒/知识缺失题不得因补检或图谱放行。
- **扩库约束**：`routing_labels.json` meta 内 `expansion_forbidden_topics` 列出目录扩充（G0 步骤 0.6）不得引入的知识主题，否则知识缺失守卫失效；扩充后须逐条复核。
- 冻结不变量：`complex_questions.jsonl`（SHA256 `6741FA11…3DA01`）与 `evals/datasets/rag/eval_rag.jsonl` 字节不变；任何评测集变更需显式记录理由。

## stress_questions.jsonl 字段与口径（G0 步骤 0.6）

| 字段 | 含义 |
|---|---|
| `id` | ST-FI/EN/CO/PO + 序号（filter/enumerate/compare/policy_applicability） |
| `bucket` | 压力桶；`category` 为复用基线度量函数的映射：filter/enumerate→global，compare→comparison，policy_applicability→multi_hop |
| `difficulty` | easy/medium/hard，按条件数/实体数/答案集规模构造，分层报告 |
| `scope` | `extended_catalog`=限扩展目录（价格与 pid 对齐已知）；`full_catalog`=含旧型号（特征逐条核对自 product-specs.md） |
| `answer_models` / `derivation` | 机械推导的答案型号集与条件/实体/属性，供复核与未来图谱评测对照 |
| 其余字段 | 与 complex_questions.jsonl 同口径（expect_sections/expect_points/forbidden_points/reference_answer） |

- 生成器：`scripts/expand_catalog.py`（确定性零 LLM）；唯一事实源 `scripts/catalog_extended_data.py`（84 款新品）；结构化副本 `data/kb/catalog_extended.json`（未来 graph_build 来源）。
- 校验：每题 expect_points 逐字命中 KB 语料、expect_sections 命中章节标题、条件题答案重算一致、守卫禁区 48 项扫描通过、SKU 章节 ≤400 字且不含关键条款词。详见 `data/baseline/reports/g0_stress_report.md`。
- **披露口径**：压力层是构造的业务规模基准，不是真实流量；对外披露时应写"在构造的 280 题复杂基准上"，不表述为"线上准确率"。
- 旧型号价格与交易库 SKU 对齐未确认，故价格条件题显式限定"扩展目录/新目录"；旧类目不出类目级政策断言题（政策旗标未对齐）。
- 扩库后原 80 题报告数字不再可比，对比锚点切换为重基线（步骤 0.7）；原报告归档为小 KB 历史基线。

## complex_questions.jsonl 字段

| 字段 | 含义 |
|---|---|
| `id` | 题目编号（MH=多跳，CP=对比，GL=全局，PR=精确） |
| `category` | `multi_hop` / `comparison` / `global` / `precise` |
| `query` | 用户真实问法 |
| `expect_sections` | 期望命中的知识库 `section_path` 关键词（子串匹配，可多个） |
| `expect_points` | 标准答案关键事实，机械匹配是否出现在召回证据中 |
| `forbidden_points` | 易混淆的错误事实，出现在召回证据中即记为属性混淆风险 |
| `reference_answer` | 参考答案 |

## memory_scenarios.json 能力口径（对齐 LongMemEval）

- `information_extraction` 信息抽取：从历史会话抽取具体事实
- `multi_session_reasoning` 多会话推理：跨多个会话综合
- `temporal_reasoning` 时间推理：时间先后与时长
- `knowledge_update` 知识更新：信息变更后以最新为准
- `abstention` 弃答：历史中不存在的信息应弃答而非编造

## 数据来源与口径

- 题目全部基于 `data/kb/` 六份知识库文档与 `sql/016_ecommerce_seed.sql` 种子数据，标准答案可追溯到具体 `section_path`。
- 交易库使用 SKU（P1001 等），知识文档使用型号（MH-LP100 等），两套标识的实体对齐需人工确认，本测试集不臆造对应关系。
- 已知数据质量问题：基础运费在 `开票与配送/运费与包邮` 口径为 6 元，而 `商品与购物 FAQ` 两处口径为 10 元，存在文档间冲突，基线报告中如实记录，留待知识治理处理。

## 运行

```bash
make eval-baseline            # 确定性基线，零 LLM、可重复
make eval-baseline GEN=1      # 含生成段（需模型凭证，可选）
```

产物落 `data/baseline/reports/`。
