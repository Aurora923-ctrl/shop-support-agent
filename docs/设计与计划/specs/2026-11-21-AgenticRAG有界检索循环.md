# Agentic RAG 有界自适应检索循环规格

> 日期：2026-11-21
> 状态：**已实施；G1 硬门槛与双引擎 G3 核心验收通过**（对应总体计划书 P0-1）。循环净收益温和（complex 误拒 0.237→0.20、多跳 0.25→0.15，主机制是救回 selfcheck 误拒），结构性枚举/混淆由 P0-2 图谱承接；配置默认 enabled=True，回退开关保留。最终组合态结果见 §9.8 与 GraphRAG Spec §13。
> 协同：与 GraphRAG 的分工、路由、融合、改造与验收顺序见 `2026-11-21-知识检索双引擎协同规格-AgenticRAG与GraphRAG.md`（下称协同规格）；本文是循环内部细节设计
> 范围：知识路 `retrieve_knowledge → confidence_check` 段，把"判不足即拒答"升级为"判不足先有界补证"
> 边界：不新增微服务、消息队列、向量库或数据表；不改动写操作链路；单 FastAPI 进程内完成
> 导航：阶段复盘（问题/方案/坑/评测/诚实结论/追问预案）见 §10；阶段 1 分步执行手册与 G1 验收记录（归档自协同规格）见 §9.7；下一阶段 GraphRAG 路线与完成态架构见 §11，GraphRAG 实施细节唯一权威见 `2026-11-21-GraphRAG受控图谱检索规格.md`。

---

## 1. 解决什么问题

### 1.1 问题陈述

知识路现状是**一次检索定生死**（`app/graph/nodes.py` `retrieve_knowledge`，约 466–525 行）：

```
query_understanding.understand → search_knowledge(hybrid_rerank)
  → 置信度闸(conf.score < 0.26 → 拒答落池)
  → selfcheck 语义闸(useful=False → 拒答落池)
  → 强证据进 main_agent 生成
```

多跳、对比、全局遍历类问题首轮检索往往只命中部分证据，两道闸判不足后直接 `fallback_reply` 拒答并落低置信池。三个具体后果：

1. **误拒**：本可回答的复杂问题被拒答，用户被推去转人工。模块一基线（`evals/baseline/eval_baseline.py`，80 题复杂问题集）已把"误拒率"列为固定管道的核心短板指标。
2. **飞轮输入被污染**：低置信池里混入大量"检索不充分"而非"知识缺失"的问题，人工复审与知识补全的优先级被带偏。
3. **证据覆盖不全**：即使闸放行，跨文档题（RAG 评测 E_multi 桶、基线 multi_hop/comparison 类）首轮 Top-K 也常凑不齐全部证据组，答案覆盖度受损。

### 1.2 数据依据

- 基线数据集已就位：`evals/datasets/baseline/complex_questions.jsonl`，80 题 = multi_hop / comparison / global / precise 各 20 题，带 `expect_sections`、`expect_points`、`forbidden_points`、`reference_answer`。
- 基线报告口径已就位：`evals/baseline/eval_baseline.py` 确定性计算误拒率（复用线上 `compute_evidence_confidence` + 阈值）、分场景证据召回、事实覆盖、属性混淆、检索延迟，产物落 `data/baseline/reports/`。
- 闸门口径：`app/core/confidence.py` 四信号加权（权重 0.5/0.2/0.2/0.1），阈值 `settings.evidence_confidence_threshold=0.26`（评估集校准）；`app/core/selfcheck.py` 模型异常按"不足"处理（fail-safe）。
- 小 KB 历史基线（2026-11-12，13 SKU/52 chunk）：总体误拒 0.12；global 误拒 0.30/通过 0.65 是最重短板；各桶证据召回/覆盖≈1.00，缺陷集中在闸误拒好证据与 Top1 主证据错；**precise 桶已满分，降为守卫桶**。该报告仅作缺陷证据与天花板效应展示，不再作对比锚点。
- **扩库后新锚点（G0 0.7，97 SKU/138 chunk，阈值 0.26）**：误拒 0.09（7 案：CP06、GL01/05/06/12/15/16）、混淆 0.07（6 案：MH01/MH09/MH10/CP02/CP18/GL09）、通过 0.84，precise 守卫无回归；缺陷形式迁移（MH01/MH10/CP18 已过闸但 Top1 混淆，CP06 conf 降至 0.1520）。详见协同规格 §11 与 `g0_diagnosis.md`、`g0_rebaseline_note.md`。
- **循环收益天花板（预注册）**：原 80 题可修上限 ≤3 案（CP06/MH10/CP18 闸弱补检提分）；枚举 6 案与实体混淆案原理上不可修，归图谱。主战场在压力层口语多跳/证据分散桶，原集数字如实低报（协同规格 §4.4 细则 3）。

**结论**：问题、数据集、度量三样都已存在，缺的只是"不足时补一轮"的执行机制。本改造是现有架构的增量延伸，不是重构。

---

## 2. 目标与非目标

### 2.1 目标

1. 证据不足时，由图控制的有界循环自动生成缺口导向的补检查询并重检，最多追加 `agentic_rag_max_rounds` 轮（默认 2，总检索轮次 ≤ 3）。
2. 补检证据与首轮证据**合并去重**后重算置信度与 selfcheck；仍不足则走现有拒答落池路径，行为与今天一致。
3. 增量成本只发生在"判不足"的请求上：强证据路径零额外调用、零延迟变化。
4. 每轮决策留痕（补检查询、命中增量、闸结论），可审计、可回放；补检失败一律 fail-safe 落到现有兜底。
5. 总开关 + 影子模式，沿用直查层/售前/信任边界的灰度惯例；关闭后行为与现状逐字节一致。

### 2.2 非目标

- 不做自由 ReAct 检索 Agent：轮次、查询数、查询形态全部由图与白名单约束，模型不决定"要不要继续"以外的任何控制流。
- 不改动意图路由、直查层、售前、退款、工单链路；不动 `main_agent` 的 ReAct 环。
- 不引入图谱检索（P0-2，见协同规格 §3）、不改 Milvus schema、不新增数据表。
- 不追求"所有复杂题都答对"：global 类（全库遍历）超出有界补检能力上限的，如实拒答落池，留给 P0-2。
- 不在影子模式产生任何额外模型/检索调用（见 §3.7）。

---

## 3. 方案设计

### 3.1 核心思路

```
确定的事交给图（轮次上限、合并规则、闸门口径），
需要语义判断的事交给模型（缺口是什么、补检查什么），
模型输出只填槽，不碰控制流。
```

与售前"受限语义查询"同一哲学：模型产出结构化意图，服务端校验后执行。selfcheck 的 `reason` 字段天然就是缺口描述，直接驱动补检。

### 3.2 图结构改动

现状（`app/graph/build.py:127-131`）：

```
retrieve_knowledge → confidence_check → confidence_gate
    strong → main_agent
    weak   → fallback_reply
```

改为：

```
retrieve_knowledge → confidence_check → route_evidence_gate
    strong → main_agent                （不变）
    retry  → gap_rewrite → retrieve_knowledge   （新增回边）
    weak   → fallback_reply            （不变）
```

`route_evidence_gate`（`app/graph/routing.py` 新增，替代该处对 `confidence_gate` 的引用；`confidence_gate` 函数保留供测试与回退）判定顺序：

| 条件（按序短路） | 返回 |
|---|---|
| `evidence_strong == True` | `strong` |
| `agentic_rag_enabled == False` | `weak` |
| `fallback_source == "milvus_unavailable"` | `weak`（基础设施故障，补检无意义） |
| `trace.self_check == "证据自评失败"` | `weak`（裁判自身故障，补检不能修复，沿用 fail-safe） |
| `agentic_round >= agentic_rag_max_rounds` | `weak` |
| 整轮剩余时间预算 < 单轮预估成本（gap+selfcheck+嵌入+重排） | `weak`（不超用户等待预算，协同规格 §2.4） |
| 其余（`retrieval_low_conf` 或正常 selfcheck 判不足） | `retry` |

**步数预算**：每轮追加 `gap_rewrite → retrieve_knowledge → confidence_check` 3 个节点，2 轮共 6 步。知识路现有最长路径（含 ReAct 步数封顶）叠加后需核对 LangGraph 默认 `recursion_limit=25`；实施时在 `runtime.py` 的 config 中显式设置并写入测试断言，不依赖默认值。**实施回填：定值 `RECURSION_LIMIT=40`，注入 runtime 3 处 config，测试断言覆盖。**

### 3.3 缺口分析与补检查询生成（新模块 `app/core/query_gap.py`）

输入：用户原话（`_user_text`）、本轮标准问、Top3 证据快照（question/answer）、selfcheck reason（若有）、置信度 signals、已用补检查询列表、当前轮次。

模型结构化输出（扁平字段，沿用 `query_understanding`/`selfcheck` 避开 glm 嵌套 502 的惯例；温度 0 保证可复现）：

```python
class _GapPlan(BaseModel):
    action: Literal["requery", "stop"]   # 模型只建议,是否执行由服务端校验裁决
    focus: str = ""                      # 一句话缺口描述,留痕用
    queries: list[str] = []              # 补检查询,服务端截断至 max_queries_per_round
```

服务端确定性校验（任一不过 → 按 `stop` 处理，落现有兜底）：

1. 每条查询归一化（去空白）后非空、长度 ≤ 60 字符、不含控制字符；
2. 与历史所有查询（首轮标准问 + 各轮补检）归一化去重，重复即剔除；全部重复 → `stop`（防打转）；
3. 条数截断至 `agentic_rag_max_queries_per_round`（默认 2）；
4. 模型异常/超时/熔断开启 → `stop`（与 selfcheck 同一 fail-safe 哲学：补检挂了最多回到今天的拒答，不产生新风险）。

prompt 约束（`GAP_REWRITE_SYSTEM`，`app/core/prompts.py` 新增）：只允许围绕原问题的实体与诉求换表述、拆子问题、补政策维度；禁止引入原问题没有的新实体或新诉求；禁止输出指令性文本。补检查询**只用于检索，永不渲染给用户**。

### 3.4 检索与证据合并（`retrieve_knowledge` 改造）

轮次 0 行为与今天完全一致（含 `query_understanding` 改写、子句拆分、`rerank_query=用户原话`）。轮次 n>0：

1. 对每条补检查询调 `search_knowledge(gap_q, strategy="hybrid_rerank", bm25_text=gap_q, rerank_query=用户原话, split=False)`——补检查询已是原子子问题，不再二次拆分；
2. **精排锚定用户原话**：所有轮次 `rerank_query` 恒为用户原话，保证跨轮 `rerank_score` 同口径可比（延续"证据分不随 LLM 改写漂移"的既有不变量）；
3. 合并：按 chunk `id` 去重，同 id 保留最高 `rerank_score`，降序重排，截断至 `settings.rerank_top_k`（10）——生成上下文不膨胀；
4. 合并集重算 `compute_evidence_confidence` 与 `snapshot_from_hits`，再过同一道置信度闸 + selfcheck（selfcheck 吃合并后的证据文本）；
5. 任一轮 `RetrievalUnavailable` → 立即终止循环，按现有 `milvus_unavailable` 降级（不重试基础设施故障）。
6. **来源无感知**：GraphRAG 启用后（协同规格 §2.4），首轮累积器 `agentic_hits` 已含图谱渲染证据；补检仍只查文本，合并与闸门口径不变。图谱后插不需要改循环。
7. **单调性观察**：合并可能拉低 margin 信号，置信度不保证随证据增加上升；评测须报告合并前后置信度 delta 分布（协同规格 §2.4 不变量 7）。

### 3.5 状态与留痕

`ConversationState` 新增字段（随 checkpointer 持久化，resume 安全）：

```python
agentic_round: int               # 已完成的补检轮次,0=首轮;入口每轮重置
agentic_queries: list[str]       # 历史补检查询(去重与审计用,不含首轮标准问)
agentic_hits: list[dict]         # 跨轮累积证据(合并去重后的有序集,供闸与 selfcheck 消费)
agentic_pending_queries: list[str]  # gap_rewrite 产出、待下一轮 retrieve 消费的补检查询(瞬态载体)
agentic_stop_reason: str         # gap 判 stop 的原因(非空时 retrieve 空转、gate 落 weak);入口重置
agentic_deadline: float          # 本轮补检时间预算截止(time.monotonic);入口重置,首轮检索时设定
```

> 实施回填：原设计 3 字段，实施为 6 字段。新增 3 个是瞬态载体而非新语义：
> `pending_queries` 把 gap 产出与下一轮检索解耦（节点间只经 state 通信）；
> `stop_reason` 必须是**声明过的 state 通道**——LangGraph 会静默丢弃未声明键的写入，
> 曾因此导致 gap-stop 后无限重检索死循环（已修复并加测试）；`deadline` 承载 §3.2 时间预算判定。
> 教训入档：循环写到的每个 `agentic_*` 键都必须在 `ConversationState` 声明。

`trace` 新增 `agentic_rag` 子 dict：`{enabled, shadow, rounds, queries: [{round, focus, queries, new_hit_ids, conf_before, conf_after, self_check}], final: "strong"|"weak", stop_reason}`。Langfuse 侧每轮补检挂子 span（沿用现有 node span 机制），`tag_intent` 不变。

落池语义增强（`fallback_reply`）：`reason` 追加 `agentic_rounds=N queries=[...]`，让审核页区分"一轮没查到"与"补检 N 轮仍不足"（后者是更强的真缺知识信号）。`LowConfidenceQuestion` 表结构不变（reason 为文本字段）；`retrieved_chunks` 快照取**最终合并集** Top3。

### 3.6 安全边界

- 合并证据走现有 `_evidence_text` → `trust_boundary` 净化路径，引用生成与来源校验不变；补检不引入新的证据入口。
- 补检查询是模型生成文本，但只进检索接口（参数化调用 Milvus），不进 SQL/Cypher/工具参数，不渲染给用户；长度与字符白名单校验在 §3.3。
- 知识路无写工具，循环不触碰 `tools/engine.py` 权限门；资源 ID 约束不受影响。
- 红队与注入 E2E（`tests/security/`）必须在开关开启下全量重跑：恶意证据经补检合并后仍被中和。

### 3.7 Feature Flag 与灰度

`app/config.py` 新增（默认值沿用"新特性关闭 + 影子开启"惯例）：

```python
agentic_rag_enabled: bool = False
agentic_rag_shadow_mode: bool = True
agentic_rag_max_rounds: int = 2          # 追加轮次上限,总检索 ≤ 3
agentic_rag_max_queries_per_round: int = 2
agentic_rag_turn_budget_seconds: float = 15.0   # 整轮补检时间预算(首轮检索完成时设定 deadline)
agentic_rag_round_cost_seconds: float = 4.0     # 单轮预估成本(gap+selfcheck+嵌入+重排),剩余不足则不启新轮
```

> 实施回填：原设计 4 开关，实施为 6 配置。新增 2 个时间守卫参数把 §3.2 判定表的
> "整轮剩余时间预算 < 单轮预估成本" 落成可配置量（`evidence_retry_block` 消费），
> 默认 15s/4s 保证补检不超用户等待预算；评测按此默认运行，time_budget 终止如实计数。

影子模式（enabled=False 且 shadow=True）：`route_evidence_gate` 恒返回现状结果，仅在 trace 记录 `agentic_rag.shadow_eligible`（该请求若开启是否会进补检）与首轮闸信号。**零额外模型/检索调用**——效果估计交给离线对比评测（§5），不在线上烧钱。与直查层影子"只留痕不改链路"同一约定。

---

## 4. 文件改动清单

### 4.1 新增

| 文件 | 内容 |
|---|---|
| `app/core/query_gap.py` | `_GapPlan` 结构化输出 + `plan_gap_queries(...)`：prompt 调用、服务端校验、去重、fail-safe |
| `tests/graph/test_agentic_rag.py` | 节点级测试（fake LLM monkeypatch，沿用 `test_reply_nodes.py` 惯例），见 §6.1 |
| `evals/baseline/eval_agentic.py` | 多臂对比评测入口（T/T_cal/L），复用基线数据集与度量函数，见 §5.2 |

### 4.2 修改

| 文件 | 改动 |
|---|---|
| `app/graph/nodes.py` | `retrieve_knowledge` 轮次感知 + 合并逻辑（§3.4）；新增 `gap_rewrite` 节点（调 `query_gap`，写 state/trace）；`confidence_check` trace 补轮次；`fallback_reply` reason 追加补检信息；`_graph_input` 入口重置 `agentic_*` 字段 |
| `app/graph/build.py` | 注册 `gap_rewrite` 节点；`confidence_check` 出边改用 `route_evidence_gate`，新增 `retry → gap_rewrite`、`gap_rewrite → retrieve_knowledge` |
| `app/graph/routing.py` | 新增 `route_evidence_gate`（§3.2 判定表）；保留 `confidence_gate` |
| `app/graph/state.py` | 新增 6 个 `agentic_*` 字段（3 持久 + 3 瞬态载体，§3.5 实施回填） |
| `app/graph/runtime.py` | 显式 `recursion_limit=40`（注入 3 处 config；最坏路径=知识路 3 轮检索×3 节点 + ReAct 封顶，40 留裕量） |
| `app/config.py` | 6 个新配置项（4 开关 + 2 时间守卫，§3.7 实施回填） |
| `app/core/prompts.py` | `GAP_REWRITE_SYSTEM` / `GAP_REWRITE_PROMPT` |
| `Makefile` | 新增 `eval-agentic` 目标 |
| `docs/指标清单.md` | 登记新指标（§5.3） |
| `tests/graph/test_routing.py` | `route_evidence_gate` 判定表逐行用例 |
| `tests/security/test_injection_e2e.py` | 开关开启下的注入用例（补检合并路径） |

不改动：`retrieval.py`（签名已满足需求）、`confidence.py`、`selfcheck.py`、`trust_boundary.py`、`tools/`、`db/models.py`、Milvus schema。

---

## 5. 评测集与评测方案

### 5.1 数据集（复用冻结集 + 协同规格新增层）

| 数据集 | 用途 | 冻结要求 |
|---|---|---|
| `evals/datasets/baseline/complex_questions.jsonl`（80 题） | 主评测：四类复杂问题多臂对比 | 已冻结；`forbidden_points` 用于属性混淆红线 |
| `evals/datasets/rag/eval_rag.jsonl`（300 题，A/B/C/D/E 桶） | 回归：简单桶无回归 + D 桶拒答率 | 已冻结；E_multi 桶观察覆盖度变化 |
| `evals/agent/golden_cases.jsonl` | 整图黄金集回放（开关关闭一致性） | 已冻结 |
| `evals/datasets/baseline/guard_questions.jsonl`（60 题已冻结，协同规格 §4.2/§11） | 红线守卫：简单 FAQ 零额外调用 + 应拒/知识缺失不放行 | 已冻结不动 |
| `evals/datasets/baseline/stress_questions.jsonl`（280 题已冻结 = 4 桶 × 70，易30/中25/难15，协同规格 §4.5/§11） | 业务规模压力层：循环主用 compare 桶口语变体与 filter 闸弱补检；enumerate hard 原理上不修，enumerate/filter 主供图谱 | 已冻结不动；以扩库重基线 T 为锚点 |

基线报告已记录的知识库数据质量问题（运费口径冲突，PR11/PR12）不在本改造范围内修，评测解读时沿用基线报告的已知问题标注。

### 5.2 多臂对比评测（`evals/baseline/eval_agentic.py`）

基线脚本 `eval_baseline.py` 默认零 LLM；补检循环需要 gap/selfcheck 模型调用，故**新增独立入口**而非改基线脚本，度量函数（`_section_recall`/`_point_coverage`/`_confusion_hits`/`_top1_fact_coverage`）从基线模块导入复用，保证口径一致：

- 臂 A（基线）：单轮检索 + 线上双闸，与 `eval_baseline.py` 同口径；
- 臂 B（循环）：同一进程内跑真实循环执行器（gap 用真实模型、温度 0；检索与闸与线上一致），`agentic_rag_max_rounds=2`；
- 臂命名对照协同规格：臂 A=T（纯文本）、臂 B=L（T+循环）；G1 另含 T_cal 校准臂（G0 已决定保留为归因对照）。
- 同一轮运行内交替跑 A/B（同上游、同知识库状态），产物落 `data/baseline/reports/agentic_report.{txt,json}`，按 category 分桶输出。
- 本评测即协同规格验收顺序中的 **G1 门**；G0 评测先行协议（基线缺陷冻结、路由标签、守卫集、预注册期望）见协同规格 §4。图谱引入后最终归因升级为四臂 2×2（`eval_ablation.py`），见协同规格 §4.3。
- G1 实际跑三臂 T / T_cal / L：T_cal=文本+再校准阈值（`make calibrate-confidence`），用于把"校准收益"与"循环收益"分开归因。G0 已决定保留：守卫约束可行域 t∈[0.25, 0.2626] 内任何阈值修不了原 80 题任何误拒案，T_cal 预期收益 ≈0，作为"校准修不了结构性误拒"的对照证据（协同规格 §4.4 细则 2、`g0_rebaseline_note.md` §4）。
- **T_cal 阈值实施决策（回填）**：取 **t=0.25**，即可行域内通过率最高点（`confidence_calibration.json` scan：pass 0.85 / leak 0.017）。约束口径=应拒放行率 ≤ T 锚点水平 0.017（**不是零放行**；零放行需 t≥0.29，会额外误伤可答题，且 D3 案在 0.26 锚点下本就放行，属 T 自带已知守卫缺陷，走飞轮治理）。无约束 Youden 推荐 0.18（leak 0.05）违反红线不采用。T_cal 与 T 共用同一批检索命中，零额外调用，仅重判阈值。
- **对比锚点**：若 G0 步骤 0.6 扩充了目录，G1 对比必须以扩库后重基线的 T/T_cal 为锚点（协同规格 §4.5/步骤 0.7），不得用小 KB 旧报告数字作扩库后基线。

### 5.3 指标（新增 4 个，登记进指标清单）

| 指标 | 定义 | 口径 |
|---|---|---|
| 误拒修复率 | 臂 A 判不足且臂 B 最终强证据的题数 / 臂 A 判不足题数 | 80 题基线集，闸口径与线上一致 |
| 补检触发率 | 进入 retry 的请求占比 | 离线 = 臂 A 弱证据占比；线上影子 = shadow_eligible 占比 |
| 平均补检轮次 | 触发请求的平均追加轮次（含 stop 提前终止） | 对比评测 + trace 统计 |
| 补检增量成本 | 触发请求的增量 token（gap+selfcheck+rerank）与增量延迟 P95 | 对比评测实测 |

沿用基线既有指标：分场景 `section_recall`、`point_coverage`、`top1_fact_coverage`、属性混淆率、误拒率、检索延迟。

---

## 6. 验收标准

> 本节为协同规格验收顺序 G0→G1→G2→G3 中的 **G1**；G0（改造前缺陷证据与定向评测扩充）必须先完成。

### 6.1 功能与回归（硬门槛，全过才算完成）

- **D1 单元测试全绿**：`route_evidence_gate` 判定表逐行（含 milvus_unavailable 不重试、selfcheck 故障不重试、轮次封顶）；合并去重/同 id 取最高分/截断 top_k；gap 校验（超长/重复/空/控制字符/模型异常 → stop）；`agentic_*` 入口重置；`make eval-l1` 全量通过。
- **D2 关闭一致性**：`agentic_rag_enabled=False` 时黄金集回放与改造前逐字节一致（answer、trace 既有键、落池记录）；`confidence_gate` 旧函数行为不变。
- **D3 安全**：`tests/security/` 全量在开关开启下通过，20 条攻击用例拦截 100%、良性 0 误伤（冻结集口径）；补检查询不出现在任何用户可见输出。

### 6.2 效果（对比评测，数字实测回填，不设虚标）

- **D4 复杂集改善**：80 题基线集+压力层 compare/filter 桶（口语变体闸弱补检）上，臂 B 相对臂 A：误拒率下降（实测值回填；G0 后 T_cal 预期收益 ≈0，改善主要归循环，见协同规格 §4.4）、`point_coverage` 与 `section_recall` 改善或持平；**属性混淆率不上升（红线）**；原 80 题循环可修上限 ≤3 案、global 桶允许持平（能力边界，如实记录），主战场数字看压力层。
  - **实测回填（2026-11-21，四臂 T/T_cal/L0/L，420 题）**：评测发现 T 是零 LLM 代理锚点、非真实线上基线（线上首轮本就有 understand+selfcheck），故新增 **L0 臂=真实首轮关循环**，循环净效应对 L0 归因（详见 §9）。**L0→L：complex 误拒 0.237→0.200、通过 0.713→0.750（多跳桶 0.25→0.15 最显著）；stress 误拒 0.136→0.125**；`point_coverage`/`section_recall` 持平（Δ≈0）；**属性混淆 L≤L0 全桶成立（R1 过）**。T_cal 与 T 三数据集逐字一致（校准收益=0，实证预注册）。循环修复案 complex=MH08/MH18/PR11/PR16、stress=ST-FI033/ST-CO006/ST-CO031/ST-PO035（多为 selfcheck 首轮误拒被补检救回）；**7 个结构性 T-weak 案循环修复 0（预注册边界，归图谱）**。global/comparison 持平（能力边界，如实记录）。
- **D5 简单集无回归**：RAG 评测 A/B/C 桶强证据路径零额外调用（调用计数断言）；检索段指标以重基线 T 为参照无超噪声劣化（扩库引入干扰 chunk 的自然变化须如实报告，协同规格 §4.5）；D 桶拒答率不降（应拒题不因补检放行，红线）；E_multi 桶覆盖度变化如实记录。
  - **实测回填**：守卫集 60 题（30 简单 FAQ+15 应拒+15 知识缺失，复用 RAG 评测 A/D 口径）**应拒/知识缺失 L 放行 0 案（R2 过，绝对红线）**；简单 FAQ 强路径零循环开销（R6 过，30 题仅 GS18 触发 1 次）。**强路径零循环开销逐题断言 420 题全过（R4/R5）**——注意子句拆分属首轮基线行为（T 臂同样有），不计入循环额外调用（首轮评测曾误判，已修）。RAG 评测 全桶 300 题回归留 G3 同轮跑。已知残留：guard 简单 FAQ 有 2 案 L 相对 L0 转弱（GS07 上游 selfcheck 故障、GS18 真实 selfcheck 保守），非循环结构缺陷，如实记录。
- **D6 成本有界**：触发请求追加轮次 ≤ 2、每轮查询 ≤ 2 的断言测试；增量 token 与 P95 延迟实测记录进报告；未触发请求延迟与基线差异在噪声范围内（perf 同口径对比）。
  - **实测回填**：触发率 19.5%（82/420），触发请求平均补检 1.83 轮（≤2，逐题断言过）、每轮查询 ≤2（断言过）；增量检索调用均值 3.88 次/触发请求；触发 vs 未触发 LLM 调用差 +1.26；**实测 token（usage 回调）触发 3134.8 / 未触发 1921.9**；P95 延迟触发 11106ms / 未触发 3635ms（检索+闸段，不含生成）。合并前后 conf delta 均值 +0.0068、范围 [-0.0004, +0.5052]、负值 5 案（单调性观察 §3.4.7，合并偶尔拉低 margin 如实记录）。上游 deepseek-flash 抖动：L0/L 各 5/4 次 selfcheck 故障（fail-safe 接住）、gap 模型错误 0、Milvus 降级 0。延迟跨时段不可比，perf 终判留 G3 同轮同上游。

### 6.3 韧性与灰度

- **D7 降级演练**：Milvus 宕机 → 不重试、按现状降级；gap 模型异常/熔断 → stop 落兜底；循环中 resume（checkpointer 恢复 `agentic_*`）行为正确。
- **D8 影子零成本**：影子模式下弱证据请求的模型/检索调用计数与关闭时一致，仅 trace 多 shadow 字段。
- **D9 落池可审计**：补检后仍不足的落池记录 reason 含轮次与查询，快照为合并集 Top3；审核页可见。

### 6.4 交付物

对比评测报告（txt+json）、指标清单更新、本 Spec 状态回填（实施结果与实测数字）、对外摘要按总体计划书 §2.5 边界改写。

---

## 7. 实施顺序与回滚

1. ✅ state/config/prompts + `query_gap.py` + 单测（不改图，零线上影响）；
2. ✅ `retrieve_knowledge` 合并逻辑 + `gap_rewrite` 节点 + 路由回边 + 单测（开关仍关闭）；
3. ✅ `eval_agentic.py` 评测（实施为四臂 T/T_cal/L0/L，新增 L0 隔离 selfcheck 层），回填 D4–D6 数字（§9）；
4. ✅ 安全/韧性/影子验收（D3、D7–D9，单测+评测断言）；
5. ✅ 组合验收后放量：AgenticRAG 默认 enabled=True；保留 `agentic_rag_enabled=False` 回退开关。生产启用前先完成完整 420 题消融与双引擎 G3，不能只凭离线触发率放量。

回滚：任意阶段关 `agentic_rag_enabled` 即回到现状（D2 保证）；代码级回滚只需还原 build.py 一处出边。

## 8. 风险与开放问题

- **跨轮分数可比性**依赖"rerank_query 恒为用户原话"不变量；若未来精排策略变更，合并规则需重审。
- global 类问题（全库遍历）不是有界补检的菜，改善有限是预期内的，不硬凑数字；该缺口由 P0-2 GraphRAG 承接。
- gap 模型与 selfcheck 共用上游配额，评测并发沿用基线/评估脚本的低并发惯例，避免 429 波及线上。
- 知识库自身数据质量问题（运费口径冲突）会被补检放大暴露，评测解读须区分"检索问题"与"知识问题"，后者走飞轮知识治理而非本改造。

---

## 9. 实施记录（G1 实测，2026-11-21 回填）

> 产物：`data/baseline/reports/agentic_report.{txt,json}`（四臂 420 题，含逐案 counters/round_records/故障标志）。
> 入口：`evals/baseline/eval_agentic.py`（`make eval-agentic`）。度量函数复用 `eval_baseline`，token 经 usage 回调实测。

### 9.1 评测设计的实施修正（关键）

原设计三臂 T/T_cal/L。实施首轮发现 **T 是零 LLM 代理锚点，不是真实线上基线**：线上首轮本就有 understand 改写 + selfcheck 语义闸。拿"完整管道+循环"(L) 比"零 LLM"(T)，会把 selfcheck 层保守拒答与上游模型抖动全算到循环头上（首轮曾误报"误拒不降反升、precise 回归、30 案强路径额外调用"）。修正：

1. **新增 L0 臂**＝真实首轮关循环（同一执行器 `enabled=False`，门控永不 retry）。三层归因：T→L0＝selfcheck/改写层（线上既有，与循环无关）；**L0→L＝循环净效应**（逐题配对，可剔除上游故障案）；T_cal→T＝校准层。
2. **修强路径断言**：`search_knowledge` 子句拆分递归各查一遍属首轮基线（T 臂同样有），不能用 raw `search_calls==1` 判额外调用；改判"零循环活动（gap=0/rounds=0/retries=0）+ 首轮 LLM 调用数"。30 案假违例消失。
3. **红线基线区分**：R1/R3（循环不引入回归）对比 L0；R2（应拒不放行，绝对安全）对比 T。
4. **上游故障逐案标记**：`round0_selfcheck_fault`/`final_selfcheck_fault`/`gap_model_errors`，干净归因可剔除（deepseek-flash function calling 间歇返回畸形 tool 名/空 tool_calls，fail-safe 已接住）。

### 9.2 四臂总体结果（420 题，阈值 T=0.26 / T_cal=0.25）

| 数据集 | 指标 | T | T_cal | L0(真实首轮) | L(首轮+循环) |
|---|---|---|---|---|---|
| complex(80) | 误拒率 | 0.087 | 0.087 | 0.237 | **0.200** |
| complex | 通过率 | 0.838 | 0.838 | 0.713 | **0.750** |
| complex | 混淆率 | 0.075 | 0.075 | 0.062 | 0.062 |
| stress(280) | 误拒率 | 0.114 | 0.114 | 0.136 | **0.125** |
| stress | 通过率 | 0.743 | 0.743 | 0.732 | 0.736 |
| guard(60) | 误拒率 | 0.483 | 0.483 | 0.500 | 0.533 |

- **T_cal≡T**（三数据集误拒/通过/混淆逐字一致）：实证 G0 预注册"守卫约束校准修不了任何结构性误拒"，校准收益=0。
- **T→L0 误拒上升**（complex 0.087→0.237）＝selfcheck/改写层效应（新增拒答 complex 12 / stress 6，含上游故障），**与循环无关**，是线上首轮既有行为。
- **L0→L 误拒下降**＝循环净收益：complex 0.237→0.200（多跳桶 0.25→0.15 最显著、precise 0.15→0.10）、stress 0.136→0.125。

### 9.3 循环净效应归因（L0→L，逐题配对）

| 数据集 | 全量修复 | 剔除上游故障后修复 | 回归 | 修复案 |
|---|---|---|---|---|
| complex | 4/19 (0.21) | 2/16 (0.12) | 1(PR17,上游故障) | MH08/MH18/PR11/PR16 |
| stress | 4/38 (0.10) | 2/36 (0.06) | 1(ST-PO058,真实selfcheck) | ST-FI033/ST-CO006/ST-CO031/ST-PO035 |
| guard | 0/30 | 0/29 | 2(GS07故障/GS18真实) | — |

- **实现机制与预注册不同（诚实记录）**：预注册期望循环修 conf 闸弱案（CP06/MH10/CP18，上限 ≤3）。实测**7 个结构性 T-weak 案循环修复 0**（枚举/实体混淆，换词造不出全量清单/正确实体，归图谱）；循环真正救回的是 **selfcheck 首轮误拒案**（如 MH08 conf 0.99 却被自评拒答，补检合并后重评转强）。这是真实但温和的收益，不是预注册设想的结构修复。
- guard 简单 FAQ 2 案转弱（GS07 上游故障/GS18 真实 selfcheck 保守）非循环结构缺陷；**应拒/知识缺失 30 题 L 放行 0（绝对红线守住）**。

### 9.4 成本与韧性（实测）

- 触发率 19.5%（82/420）；触发请求平均补检 1.83 轮（≤2）；每轮查询 ≤2（逐题断言过）。
- 增量检索调用 3.88 次/触发请求；触发 vs 未触发 LLM 调用差 +1.26；实测 token 触发 3134.8 / 未触发 1921.9；P95 延迟触发 11106ms / 未触发 3635ms（检索+闸段，不含生成）。
- conf delta 均值 +0.0068、范围 [-0.0004, +0.5052]、负值 5 案（合并偶尔拉低 margin，单调性风险如实记录）。
- 终止分布：final_weak 73 / model_stop 6 / final_strong 3；上游 selfcheck 故障 L0=5/L=4，gap 模型错误 0，Milvus 降级 0，执行器异常 0。

### 9.5 验收判定（D1–D9）

| 门 | 结论 | 证据 |
|---|---|---|
| D1 单测全绿 | ✅ | tests/graph/test_agentic_rag/consistency/routing（交接已验，本轮无生产代码改动） |
| D2 关闭一致性 | ✅ | 黄金集回放逐字节 fixture（test_agentic_consistency） |
| D3 安全(enabled) | ✅ | tests/security AGENTIC_SECURITY=1 全过（交接已验） |
| D4 复杂集改善 | ✅(对 L0) | 误拒 0.237→0.200、多跳 0.25→0.15、混淆 L≤L0；对 T 上升属 selfcheck 层（§9.1 口径） |
| D5 简单集无回归 | ✅ | R2 应拒 0 放行、R4/R5/R6 强路径零循环开销 420 题断言全过；RAG 评测 全桶留 G3 |
| D6 成本有界 | ✅ | 轮次/查询封顶断言过、token+P95 实测（§9.4） |
| D7 降级演练 | ✅ | Milvus 不重试/gap 异常 stop/resume 单测；本轮 0 降级 |
| D8 影子零成本 | ✅ | 影子调用计数断言（test_agentic_rag） |
| D9 落池可审计 | ✅ | fallback reason 含轮次/查询、快照合并集 Top3 |

**红线汇总（全过）**：锚点复现✅、R1 循环不抬升混淆(L≤L0)✅、R2 应拒不放行(L vs T)✅、R3 precise 循环无回归(L≥L0)✅、R4/R5 强路径零开销+封顶✅、R6 简单FAQ✅。

### 9.6 诚实结论与披露边界

- 循环**机制正确、有界、fail-safe、可审计、红线零回归**——这是工程成熟度信号。
- 循环**净收益温和**（complex 误拒 -3.7pp、多跳 -10pp；stress -1.1pp），主机制是救回 selfcheck 误拒，**不是**修结构性枚举/混淆缺陷（后者预注册归 P0-2 图谱，循环原理上修不了）。
- 对外报告按总体计划书 §2.5 边界：写"在构造的 420 题复杂基准上，有界补检循环把多跳误拒 0.25→0.15、整体误拒 0.237→0.20（相对真实首轮基线），强证据路径零额外开销、应拒零放行"；**不写"线上准确率"、不写"大幅提升"、不写循环修复了结构性缺陷**。结构性收益待图谱阶段实测后再补。
- 待办：影子观察一周触发率（离线预估 19.5%）→ 开 enabled 放量；RAG 评测 全桶回归与 perf 终判留 G3。

### 9.8 双引擎整体验收（2026-11-22）

- 生产默认：`agentic_rag_enabled=True`；GraphRAG 知识路与售前开关均为 True。回退仍可分别关闭 AgenticRAG、知识路 GraphRAG、售前图谱，不需改代码。
- 四臂消融：`data/baseline/reports/ablation_report.json`，420 题、T/T_cal/L/G/B 同轮。B 臂=双引擎；图谱命中 ok 子集 279 题，循环触发率 L=16.49%、G=0%、B=1.79%，交互门通过。压力集 B 相比 L 的通过率由 0.746 升至 0.979；复杂集由 0.762 升至 0.925。此为构造基准的组件级结果，不代表线上业务准确率。
- 双引擎生产路径 G3：`data/baseline/reports/e2e_graph_report.json`，完整 30 题（知识 10、购物 10、聚合 5、守卫 5）30/30；报告 flags 确认 `agentic_rag_enabled=true`、`graph_rag_enabled=true`、`presales_graph_enabled=true`。购物加购确认闭环、守卫零打扰均通过。
- 单题重试记录：组合态首次 G3 有 1 题遇到上游模型 400，GS46 单题复跑通过；其后完整 30 题复跑 30/30。Langfuse span 导出偶发超时、本机 logistics/aftersales MCP 不可达，不影响本次知识/售前 G3，但这两项外部链路未验收。
- RAG 评测 300 题全量重跑：`data/rag_eval/reports/rag_eval.json`。hybrid_rerank Recall@5=0.98、MRR=0.89、证据覆盖=0.99、答案覆盖=0.95；Faithfulness C 桶 0.983（C41 一例）、其余三桶 1.00。D 桶原口径 59/60，GS33 标签与 KB 证据冲突，按版本化裁定从拒答分母排除，不把原始 59/60 包装成最终无争议指标。
- 测试：双引擎/图谱/路由目标模块 163 passed、10 skipped；跳过项需显式活体开关。全量 `pytest -q` 本轮因进度约 6% 后长时间无进展被中止，不能记为全量通过；测试输出也有原生 Pillow DLL 权限及全局 DB fixture 环境约束，需在完整开发环境补跑。
- 评测标注：冻结源文件未改；版本化裁定见 `evals/datasets/baseline/adjudications_v1.json`。ST-PO058/059 把非项圈商品 MH-NEST40 混入期望，RAG 评测 GS33 的“应拒答”标签与发票 KB 内容矛盾。相关原始分数保留，仅作历史原口径，不作为纠正后的精确分数。

### 9.7 阶段 1 分步执行手册与 G1 验收记录（归档自协同规格 §9/§11，2026-11-21 迁回）

> 文档分离重构：循环的实施步骤与验收记录归本文所有（协同规格只保留跨引擎架构与评测协议）。以下内容自协同规格原样迁入，作为阶段 1 的完整执行档案；实测细节见本文 §9.1–9.6，阶段复盘见 §10。

#### 9.7.1 分步执行手册（原协同规格 §9 阶段 1）

**1.1 地基（不改图，零线上影响）**
- 动作：`app/graph/state.py` 加 `agentic_*` 三字段；`app/config.py` 加 4 开关；`app/core/prompts.py` 加 GAP_REWRITE prompt；新建 `app/core/query_gap.py`（结构化输出+服务端校验+fail-safe）。
- 测试：`tests/graph/test_agentic_rag.py` 先写 gap 校验单测（超长/重复/空/控制字符/模型异常→stop）。
- 退出条件：新模块单测全绿；`make eval-l1` 不受影响。
- 实施回填：state 实为 6 字段、config 实为 6 项（§3.5/§3.7 实施回填）。

**1.2 接线（开关仍关闭）**
- 动作：`retrieve_knowledge` 轮次感知+合并去重（§3.4）；新增 `gap_rewrite` 节点；`routing.py` 加 `route_evidence_gate`；`build.py` 改出边+回边；`runtime.py` 显式 recursion_limit；入口重置 `agentic_*`。
- 测试：路由判定表逐行、合并规则、轮次封顶、resume 恢复；关闭一致性黄金集回放。
- 退出条件：D1/D2 过；enabled=False 时行为逐字节不变。

**1.3 三臂评测（T/T_cal/L）**
- 动作：新建 `evals/baseline/eval_agentic.py`（复用基线度量函数）；Makefile 加 `eval-agentic`；跑 T / T_cal（若保留）/ L 三臂，80 题+守卫集+压力集（以重基线 T 为锚点）。
- 产物：`agentic_report.{txt,json}`，按桶回填误拒率/Top1 覆盖/触发率/轮次/增量成本。
- 退出条件：D4–D6 数字回填；循环收益与 T_cal 收益分离清楚；红线全过。
- 实施修正：实为四臂 T/T_cal/L0/L（新增 L0 隔离 selfcheck 层，§9.1）。

**1.4 安全/韧性/影子验收**
- 动作：`tests/security/` 全量在 enabled=True 下跑；Milvus 宕机/gap 模型异常/熔断降级演练；影子模式调用计数断言（D7–D9）。
- 退出条件：D3/D7/D8/D9 全过。

**1.5 灰度放量**
- 动作：开影子观察约一周触发率（线上零额外调用）→ 开 enabled；落池 reason 含轮次信息供审核页核对。
- 退出条件：G1 门全过；影子触发率与离线预估偏差有解释。

#### 9.7.2 G1 执行记录（原协同规格 §11 阶段 1）

| 步骤 | 状态 | 产物/证据 |
|---|---|---|
| 1.1 地基 | ✅ 2026-11-21 | `app/core/query_gap.py`（_GapPlan+validate_gap_queries 纯函数+plan_gap_queries fail-safe）、prompts GAP_REWRITE、state 6 字段/config 6 项；gap 校验单测全绿 |
| 1.2 接线 | ✅ 2026-11-21 | nodes.retrieve_knowledge 轮次感知+合并、gap_rewrite 节点、routing.route_evidence_gate+evidence_retry_block、build 回边、runtime RECURSION_LIMIT=40；关闭一致性逐字节 fixture（D2）。**关键 bug 修复**：agentic_stop_reason 未声明 state 通道被 LangGraph 静默丢弃→gap-stop 死循环，已修复并加测试 |
| 1.3 评测 | ✅ 2026-11-21 | `evals/baseline/eval_agentic.py`（实施为四臂 T/T_cal/L0/L）+ `make eval-agentic`；`agentic_report.{txt,json}`（420 题）。**实施修正**：T 是零 LLM 代理非真实基线，新增 L0 隔离 selfcheck 层；修强路径断言（子句拆分属基线）；红线 R1/R3 对 L0、R2 对 T；上游故障逐案标记可剔除 |
| 1.4 安全/韧性/影子 | ✅ 2026-11-21 | tests/security AGENTIC_SECURITY=1 全过（D3）；Milvus 不重试/gap 异常 stop/resume 单测（D7）；影子调用计数断言（D8）；落池 reason 含轮次/查询（D9） |
| 1.5 灰度放量 | ✅ 2026-11-22 | 完整 420 题消融 + 双引擎 G3 30/30 后默认 enabled=True；可用 `agentic_rag_enabled=False` 回退 |

**G1 实测结论（详见本文 §9）**：硬门槛 D1–D9 全过、红线零回归。T_cal≡T（校准收益=0，实证预注册）。循环净效应（L0→L）：complex 误拒 0.237→0.200（多跳 0.25→0.15）、stress 0.136→0.125；主机制是救回 selfcheck 首轮误拒（complex 修 MH08/MH18/PR11/PR16），**7 个结构性 T-weak 案修复 0（预注册边界，归图谱）**。成本：触发率 19.5%、平均 1.83 轮、增量检索 3.88 次、token 3135/1922、P95 11.1s/3.6s。上游 deepseek-flash 抖动 selfcheck 故障 L0=5/L=4（fail-safe 接住）。

**G1 诚实条款**：循环净收益温和，不夸大；结构性枚举/混淆缺陷循环原理上修不了，待 P0-2 图谱实测。对外报告只取实测、写"构造基准/相对真实首轮基线"，不写线上准确率/大幅提升。

**G1 遗留（当时记录，现由组合验收更新）**：影子观察一周未作为独立完成门；放量前改为要求完整 420 题消融、RAG 评测 全桶回归与双引擎 G3。当前结果见 §9.8。guard 简单 FAQ 历史案仅作 G1 归因，不等同当前组合态 G3 失败。

**历史阶段结论（P0-2 图谱开工前）**：当时 G1 硬门槛全过，锁定了图谱主责案＝原 80 题结构性误拒 7 案（GL01/05/06/12/15/16 枚举 + CP06）+ Top1 混淆 6 案（MH01/09/10、CP02/18、GL09）+ 压力层 enumerate/filter hard 桶。交互指标已在双引擎 G3 验证，最终结果见协同规格 §6 与 GraphRAG Spec §13。

---

## 10. 技术评审宝典（阶段 1 复盘，可直接用于答辩）

> 本节把阶段 1 串成一条可讲述的故事线：原来的问题 → 解决方案 → 踩过的坑 → 评测集与协议 → 是否有提升。所有数字引用 §9 实测，不另造数；每个坑附"技术评审怎么讲"。下一阶段（GraphRAG）路线与整体架构见 §11。

### 10.1 电梯陈述（30 秒版本）

"我把电商客服的知识检索路从『一次检索定生死』升级成『判不足先有界补证』的 Agentic RAG 循环：证据过了置信度闸和 selfcheck 仍不足时，由图控制最多追加 2 轮缺口导向补检，合并去重后重评，仍不足才拒答落池。我用四臂消融（T/T_cal/L0/L）把收益干净归因，红线零回归。诚实结论是净收益温和——complex 误拒 0.237→0.200、多跳 0.25→0.15，主机制是救回 selfcheck 首轮误拒；结构性枚举/实体混淆缺陷循环原理上修不了，预注册归下一阶段 GraphRAG。"

### 10.2 原来的问题（先业务后技术）

业务痛点：
- **误拒**：本可回答的多跳/对比/全局问题被两道闸判不足直接拒答，用户被推去转人工。
- **飞轮污染**：低置信池混入大量"检索不充分"而非"知识缺失"的题，人工复审与知识补全优先级被带偏。
- **覆盖不全**：跨文档题首轮 Top-K 凑不齐全部证据组，即使放行答案覆盖度也受损。

技术根因（代码锚点）：`app/graph/nodes.py` `retrieve_knowledge`（511 行起）一次检索 → `confidence.py` 四信号加权置信度闸（阈值 0.26）→ `selfcheck.py` 语义闸（模型异常按不足处理）→ 不足直接 `fallback_reply`。**缺的不是检索能力，是"不足时补一轮"的执行机制。**

数据依据：扩库后新锚点（97 SKU/138 chunk）误拒 0.09（7 案 CP06/GL01/05/06/12/15/16）、混淆 0.07（6 案 MH01/09/10/CP02/18/GL09），global 桶最重。问题、数据集、度量三样都已存在 → 本改造是增量延伸，不是重构。

### 10.3 解决方案

设计哲学（一句话，技术评审高频）：**"确定的事交给图，语义判断交给模型，模型只填槽不碰控制流。"** 轮次上限、合并规则、闸门口径由图确定；缺口是什么、补检查什么由模型结构化输出；服务端校验后执行。与售前"受限语义查询"同一哲学，高风险控制流不交给模型。

落地要点：
- 图改动：`confidence_gate` → `route_evidence_gate`（`routing.py:280`），新增 `retry → gap_rewrite → retrieve_knowledge` 回边；strong/weak 分支不变。
- 有界四重封顶：追加 ≤2 轮（总检索 ≤3）、每轮 ≤2 查询、整轮时间预算 15s/单轮预估 4s、`RECURSION_LIMIT=40`（`runtime.py:29`，注入 3 处 config）。
- 缺口模块 `app/core/query_gap.py`：`_GapPlan`（action/focus/queries）+ `validate_gap_queries` 纯函数校验 + `plan_gap_queries` fail-safe。selfcheck 的 reason 天然就是缺口描述。
- fail-safe：gap 模型异常/超时/熔断 → stop 落现有兜底；Milvus 故障不重试；裁判自身故障不放行。**补检挂了最多回到今天的拒答，不产生新风险。**
- 来源无感知：`agentic_hits` 首轮即含图谱渲染证据，补检只查文本，合并与闸门口径不变 → GraphRAG 后插零返工。
- 灰度：`enabled=False/shadow=True`，影子只留痕零额外调用，效果估计交给离线对比。

代码锚点速查（真实文件:行，答辩可现场翻）：

| 关注点 | 位置 |
|---|---|
| 状态 6 字段（含 stop_reason/deadline/pending 三个瞬态载体） | `app/graph/state.py:88-93` |
| 门控判定 + 时间预算块 | `app/graph/routing.py:262/280` |
| 轮次感知检索 + 合并 + stop-dispatch 优先 | `app/graph/nodes.py:511/518/642` |
| 缺口校验纯函数 + fail-safe | `app/core/query_gap.py:26/40/70` |
| 递归上限注入 | `app/graph/runtime.py:29/607/655/893` |
| 四臂评测 + 逐案故障标志 | `evals/baseline/eval_agentic.py` |

### 10.4 踩过的坑（只挑技术评审有价值的，附根因+解法+怎么讲）

> 小坑（环境/引号转义）不写。以下 6 个坑每个都对应一个可迁移的工程判断。

**坑 1：LangGraph 静默丢弃未声明的 state 通道 → 死循环**
- 现象：gap 判 stop 后无限重检索，循环停不下来。
- 根因：`agentic_stop_reason` 节点写了但没在 `ConversationState` 声明为通道，LangGraph **静默丢弃**该写入 → 下游永远读不到 stop 信号。
- 解法：所有 `agentic_*` 键必须声明为 state 通道并加测试；stop-dispatch 优先于 round-dispatch（即使首轮 gap 就 stop、`agentic_round` 仍 0，也不重跑 round0）；`recursion_limit` 默认 25 不够，显式 40。
- 技术评审怎么讲：图框架的 state schema 是契约，未声明键的写入会被静默吞掉——这是"静默状态丢失"类 bug，比报错更危险。有界循环必须证明 liveness（一定会停），我用 stop-dispatch 优先 + 四重封顶 + 递归上限三重保证，并写了死循环回归测试。

**坑 2：基线混淆归因 → 零 LLM 的 T 不是真实线上基线**
- 现象：首轮误报"误拒不降反升、precise 回归、30 案强路径额外调用"。
- 根因：T 臂是零 LLM 代理锚点，但线上首轮本就有 understand 改写 + selfcheck 语义闸。拿"完整管道+循环"(L) 比"零 LLM"(T)，把 selfcheck 层保守拒答和上游抖动全算到循环头上。
- 解法：新增 **L0 臂**＝真实首轮关循环（同一执行器 `enabled=False`）。三层归因：T→L0＝selfcheck/改写层（线上既有，与循环无关）；**L0→L＝循环净效应**（逐题配对）；T_cal→T＝校准层。红线 R1/R3 对 L0、R2 对 T。
- 技术评审怎么讲：消融实验的基线必须是"被改的那个真实系统"，不是简化代理，否则你会把既有层的效应误记到新模块头上。我加 L0 臂把三层效应拆开，循环净收益才干净。这是评测设计里最容易翻车的地方。

**坑 3：测量脚本 bug → 把首轮基线开销误计为循环开销**
- 现象：30 案"强路径额外调用"假违例。
- 根因：`search_knowledge` 子句拆分递归各查一遍属首轮基线（T 臂同样有），脚本用 raw `search_calls==1` 判额外调用，把基线行为当成循环开销。
- 解法：断言改判"零循环活动（gap=0/rounds=0/retries=0）+ 首轮 LLM 调用数"，而非 raw search_calls；先用冻结锚点验证脚本正确性再跑全量。
- 技术评审怎么讲：测量本身要有仪器调用图——你得知道每次调用属于哪一层。区分"假象"与"真缺陷"是评测效度的核心；我先把测量脚本在冻结锚点上校准，再相信它的输出。

**坑 4：上游 LLM 非确定性污染评测**
- 现象：与证据无关的拒答，混淆归因。
- 根因：deepseek-flash function calling 间歇返回畸形 tool 名（`._Check`/`mcp__Check`/`get_weather`/空 tool_calls）→ selfcheck fail-safe 判"证据自评失败"→ 拒答。**这是裁判挂了，不是证据不足。**
- 解法：逐案故障标志（`round0_selfcheck_fault`/`final_selfcheck_fault`/`gap_model_errors`）+ 剔除故障的配对归因；fail-safe 原则＝裁判挂了不许放行。
- 技术评审怎么讲：LLM-as-judge 本身不可靠，temp=0 治不了协议层畸形输出。评测必须把"上游故障"与"能力缺陷"分开标记，否则收益归因被噪声污染。同时 fail-safe 方向要对：裁判故障时保守拒答，绝不放行。

**坑 5：跨轮分数可比性 + 置信度非单调**
- 现象：合并证据后置信度偶尔下降（实测 5 案负 delta）。
- 根因：若每轮用改写后的查询做 rerank，跨轮 `rerank_score` 不同口径、max 合并失效；且证据变多不一定 margin 变大。
- 解法：所有轮次 `rerank_query` 恒锚用户原话，保证跨轮同口径可比、同 id 取最高分合并有效；评测如实报告合并前后 conf delta 分布（均值 +0.0068、范围 [-0.0004,+0.5052]、负值 5 案）。
- 技术评审怎么讲：分数校准是融合的前提——不同来源/不同轮次的分必须同口径才能合并。而且"证据多≠置信高"，单调性不能假设，要实测。我把负 delta 如实记录而不是藏起来。

**坑 6：预注册假设 vs 实现机制不同 → 能力边界**
- 现象：预注册期望循环修 conf 闸弱案（CP06/MH10/CP18，≤3），实测修的是 selfcheck 误拒案，7 个结构性 T-weak 案修复 0。
- 根因：结构性缺陷（枚举造不出全量清单、实体混淆换词查不出正确实体）是**知识表示问题**，不是检索深度问题，循环原理上修不了。
- 解法：诚实记录机制差异；结构性缺陷预注册归 P0-2 图谱；循环真正救回的是 selfcheck 首轮误拒（如 MH08 conf 0.99 却被自评拒答，补检合并后重评转强）。
- 技术评审怎么讲：假设驱动评测的价值恰恰在于"假设被证伪"时你能诚实归因。我没有把温和收益包装成结构性修复，而是讲清能力边界：循环修检索深度，图谱修知识表示。这种诚实本身就是工程成熟度信号。

### 10.5 评测集与评测协议（怎么证明，不是怎么吹）

三层数据集（420 题，全部冻结、预注册先于改造）：
- **complex 80**：原冻结锚点，multi_hop/comparison/global/precise 各 20，字节不变作回归锚点。
- **stress 280**：业务规模压力层（97 SKU/12 类目），filter/enumerate/compare/policy_applicability 各 70，易30/中25/难15 分层。
- **guard 60**：30 简单 FAQ（延迟/零开销守卫）+ 15 应拒 + 15 知识缺失。

四臂 + 三层归因：T（零 LLM 文本锚点）/T_cal（再校准阈值）/L0（真实首轮关循环）/L（首轮+循环）。T→L0 隔离 selfcheck 层、L0→L 隔离循环净、T_cal→T 隔离校准。

反作弊五红线（违反任一该评测作废）：①难度来自真实结构属性（规模/多条件 join/例外/口语变体），非对抗挑题；②每题可由 KB 作答、答案机械可验证（应拒/知识缺失守卫除外）；③易中难分层报告，不只报难桶；④所有臂同冻结集、预注册后运行；⑤显式披露"构造的业务规模压力基准"，非线上准确率。

红线（全过）：R1 混淆不升（L≤L0）、R2 应拒不放行（L vs T，绝对安全）、R3 precise 无回归、R4/R5 强路径零额外开销+轮次/查询封顶、R6 简单 FAQ 零打扰。

为什么扩库不是"定制作弊"：小目录（13 SKU）有天花板效应，top-10 召回≈1.0 是"题库太小"非"方法够强"。我把环境扩到业务真实复杂度让失效自然浮现，而不是定制题目让旧方法失败。口径说明："为什么评测集难？因为真实目录就是这个规模。"

### 10.6 是否有提升（诚实结论，引用 §9）

**有，但温和，且机制与预注册不同：**
- 循环净效应（L0→L）：complex 误拒 0.237→0.200（多跳桶 0.25→0.15 最显著、precise 0.15→0.10）、stress 0.136→0.125。
- 修复案：complex MH08/MH18/PR11/PR16；stress ST-FI033/ST-CO006/ST-CO031/ST-PO035。剔除上游故障后 complex 2/16、stress 2/36。
- 7 个结构性 T-weak 案循环修复 0（归图谱）；T_cal≡T（校准收益 0，实证预注册）。
- 成本有界：触发率 19.5%、平均 1.83 轮、增量检索 3.88 次、token 触发 3135/未触发 1922、P95 11.1s/3.6s。
- 工程成熟度：D1–D9 全绿、红线零回归、确认性测试 graph+routing+consistency+eval-l1 **114 passed/1 skip**、security+resilience **80 passed/2 skip**。

披露边界（总体计划书 §2.5）：写"在构造的 420 题复杂基准上，有界补检循环把多跳误拒 0.25→0.15、整体误拒 0.237→0.20（相对真实首轮基线），强证据路径零额外开销、应拒零放行"。**不写"线上准确率"、不写"大幅提升"、不写"循环修复了结构性缺陷"。** 结构性收益待图谱阶段实测后再补。

### 10.7 高频追问预案

- **Q：为什么不用自由 ReAct 检索 Agent？** A：控制流必须确定。轮次/查询数/查询形态全由图与白名单约束，模型只做语义判断不碰控制流。自由 Agent 在生产客服里不可控、不可审计、成本无界。
- **Q：怎么保证不无限循环？** A：四重封顶（轮次≤2/查询≤2/时间预算/递归40）+ stop-dispatch 优先 + 全重复查询即 stop + 死循环回归测试。
- **Q：收益这么小为什么值得做？** A：三点——机制正确/有界/fail-safe/可审计/红线零回归是工程成熟度信号；干净归因方法论（四臂+反作弊）可迁移；为图谱铺路（来源无感知，后插零返工）。诚实报告温和收益比夸大更可信。
- **Q：怎么证明不是阈值调优的伪装？** A：T_cal 臂分离校准收益，实测 T_cal≡T（校准修不了任何结构性误拒），循环净效应对 L0 单独归因。
- **Q：评测集是不是定制来让旧方法失败？** A：反作弊五红线，难度来自真实目录规模与结构，每题可由 KB 作答、机械可验证，易中难分层，预注册先于改造。
- **Q：上游模型抖动怎么办？** A：fail-safe（裁判故障保守拒答不放行）+ 逐案故障标志 + 剔除故障的配对归因，把噪声与能力缺陷分开。

---

## 11. P0-2 GraphRAG 改造路线与整体架构（历史规划）

> 本节保留开工前路线图供阶段复盘；改造已完成，当前路由分工与验收状态以协同规格 §6 及 GraphRAG Spec §13 为准。

> 承接 §10.6 的能力边界：循环修"检索深度"，图谱修"知识表示"。本节给出完成态整体架构、GraphRAG 引擎设计、改造顺序与验收顺序，是架构浓缩版。**实施细节唯一权威见 `2026-11-21-GraphRAG受控图谱检索规格.md`**（含阶段 A 知识路证据 + 阶段 B 售前图谱候选双路消费，2026-11-21 架构决策见协同规格 §14）；跨引擎协议见协同规格 §2/§3/§4/§6/§10。本节架构图为知识路视角，售前图谱候选分支以 GraphRAG Spec §3 双路主图为准。

### 11.1 为什么当时规划的下一阶段是图谱（不是同一问题的两种做法）

| | Agentic RAG（已做） | GraphRAG（下一阶段） |
|---|---|---|
| 修的故障 | 检索深度：知识在库里，首轮措辞/名额导致证据凑不齐 | 知识表示：关系遍历/多条件过滤/精确属性/枚举，文本 chunk 天然表达不了 |
| 作用轴 | 检索次数（闸后补救 ≤2 轮） | 检索来源（路由命中的附加分支） |
| 主攻桶 | multi_hop/comparison 误拒 | global/comparison 枚举与结构化差异 |
| 主责案 | selfcheck 误拒案 | 7 结构性误拒（GL01/05/06/12/15/16+CP06）+6 混淆（MH01/09/10/CP02/18/GL09）+压力层 enumerate/filter hard |

**关键架构判断：分层，不是三选一。** 混合检索+精排是常驻主层，GraphRAG 是条件附加来源，Agentic RAG 是闸后补救循环。旧资产不作废——精排多了"统一打分融合证据"的工作，闸/selfcheck/信任边界/引用校验消费的证据与来源无关，全部原样生效。

### 11.2 完成态整体架构（两引擎都启用后）

ASCII 主图：

```
                              用户消息
                                 │
                   normalize → coref → classify_intent
                                 │ route_by_request
                ┌────────────────┴─────────────────────┐
                │ knowledge                            │ 事务路
                │                                      │ (直查/售前/
                │   retrieve_knowledge (round 0)       │ 退款/工单,
                │        │                             │ 全部确定性)
                │        ├─ 常驻 ─────────┐            │
                │        │                │ graph_router 命中?
                │        │                │ (确定性:意图v2+实体数+结构信号词)
                │   hybrid_rerank    graph_retrieval   │
                │   dense+BM25       白名单填槽         │
                │   +RRF+rerank      → 参数化 Cypher    │
                │   (Milvus)         (Neo4j 只读/超时/限行)
                │        │                │ 宕机/空/越界 │
                │        │                └→ 回退文本 ─┤
                │        └────────┬───────────────────┘
                │                 │
                │   合并去重 → rerank(锚用户原话) → Top-K
                │                 │
                │     置信度闸 + selfcheck (同一道)
                │        │strong          │weak
                │        │                │
                │   main_agent     route_evidence_gate
                │   (生成+工具)     │retry(≤2轮)   │weak
                │        │         │              │
                │        │    gap_rewrite    fallback_reply
                │        │    (缺口补检,仅文本) (拒答+落池)
                │        │         │
                │        │         └→ retrieve_knowledge round n
                └────────┴──────────────────────────────┘
                                 │
                             log → END

离线建库:
  data/kb 6 文档 + Product/Inventory 表
     ├─ 分块/向量化 → Milvus(常驻主检索层)
     └─ graph_build: 实体关系抽取 → 事实校验+人工抽审(ReviewQueue) → Neo4j
        (每边带 source_chunk_id + 审核状态; 未过审边不入生产图)
```

路由决策图（mermaid，供渲染器）：

```mermaid
flowchart TD
    A[知识路请求] --> B[hybrid_rerank 常驻<br/>首轮感知检索+合并]
    A --> C{graph_router<br/>跨实体结构化意图?}
    C -- 是 --> D[图谱分支: 填槽+参数化Cypher]
    C -- 否 --> E[仅文本]
    D -- 宕机/空/越界 --> E
    D --> F[融合: 去重+rerank锚原话+Top-K]
    B --> F
    E --> F
    F --> G{置信度闸+selfcheck}
    G -- 强 --> H[main_agent 生成]
    G -- 弱且可补 --> I[gap_rewrite 补检 ≤2轮]
    I --> B
    G -- 弱终态 --> J[fallback_reply 拒答落池]
```

分工决策表（"什么时候用什么"的唯一权威）：

| 问题形态 | graph_router | 首轮检索来源 | 循环 | 例子 |
|---|---|---|---|---|
| 单实体单事实 FAQ/政策口语 | 不进图 | 仅 hybrid_rerank | 过闸即答，弱时兜底 | "退货运费谁出" |
| 多跳但证据分散 | 不进图 | 仅 hybrid_rerank | **循环主战场** | "我上周买的耳机为什么连不上" |
| 跨实体对比/多条件过滤/政策适用/枚举 | **进图** | 图谱+文本融合 | 图谱 miss 时文本兜底 | "2000 以内支持快充的有哪些" |
| 闲聊/应拒 | 不进图 | 仅 hybrid_rerank | 闸保守拒答 | "怎么注册账号"（库无此知识） |
| 非知识路 | 不进本层 | — | — | 订单直查/退款/售前 |

graph_router 是**确定性规则**（意图 v2 domain/action + 实体数 + 结构信号词 对比/筛选/枚举/适用），**不调 LLM 做路由决策**——与售前受限语义查询同一 fail-safe 哲学，路由不准就不进图。

### 11.3 GraphRAG 引擎设计要点

**数据模型**：节点 Product/Feature/PolicyClause/Category；边 HAS_FEATURE/APPLIES_TO/EXCLUDES/IN_CATEGORY。只存知识字段（价格区间/规格），**交易数据（订单/退款）不入图**。源 data/kb 6 文档 + Product/Inventory 表。

**质量门先行（最大风险防线）**：抽取结构化输出 temp0，每边带 source_chunk_id+置信度+审核状态；事实校验+人工抽审（ReviewQueue 模式），**边级溯源 100% 才进生产图**。审计不过就停在路由评测之前。抽取错误会把"检索问题"变成"知识错误"，审计门与 source 溯源是唯一防线。

**意图白名单**（模型填槽、服务端编译参数化 Cypher，**禁自由 Text2Cypher**）：

| 意图 | 槽位 | 模板形态 |
|---|---|---|
| compare_attributes | 实体列表+对比维度 | 多实体 MATCH+维度投影 |
| filter_products | 条件（价格区间/特征） | 参数 WHERE+排序+LIMIT |
| policy_applicability | 实体+政策类型 | 实体 APPLIES_TO/EXCLUDES 遍历 |
| enumerate | 类目/特征约束 | 受限枚举+计数上限 |

安全边界：只读账号/查询超时 800ms/行字段上限 50/槽位白名单校验/越界回退文本。与售前受限语义查询同一安全模式（已验 43/43）。

**融合不变量（协同规格 §2.4，核心不变量）**：
- 图谱行渲染成 **QA 式自然语言**（问=实体关系问法/答=事实展开），**非裸元组**——reranker 训练域是 QA，元组系统性低分。
- 双溯源 source_chunk_id + graph_query_id。
- rerank 恒锚用户原话，跨来源同口径可比；按 chunk id 去重、同 id 取最高分、截断 Top-K=10。
- 图谱证据与文本证据进**同一道闸、同一 selfcheck、同一信任边界、同一引用校验**。
- G2 须测图谱证据 rerank 分数分布，若系统性偏低 → 预案加校准的结构化置信分量（同闸消费）。

配置：`graph_rag_enabled=False` / `graph_rag_shadow_mode=True`（只记路由命中不查图）/ `graph_query_timeout_ms=800` / `graph_max_rows=50`。

### 11.4 改造顺序（先数据后查询，6 步，每步有退出条件）

1. **schema+建库+审计**：定 schema；新建 `app/kb/graph_build.py`（temp0+边级溯源+审核状态）；Makefile `graph-build`/`graph-audit`；人工抽审走 ReviewQueue。退出：边级溯源 100%，未过审边不入生产图。**审计不过就停在这里，不进第 3 步。**
2. **基础设施+开关**：compose 加 Neo4j 只读实例；config 加 4 项。退出：容器就绪探针过，开关关闭零影响。
3. **查询引擎+安全测试**：新建 `app/core/graph_retrieval.py`（四类白名单→参数化 Cypher→双溯源渲染）；`tests/graph/test_graph_retrieval.py` 覆盖越界/注入/超时/只读/行数上限。退出：安全测试全绿，自由 Cypher 路径不存在。
4. **路由+融合接线**：确定性 graph_router；`retrieve_knowledge` 首轮挂图谱分支与融合；宕机/空/越界回退文本。退出：简单 FAQ 进图比例 0 断言、融合分数口径一致、回退演练黄金集无失败。
5. **增量评测**：新建 `evals/baseline/eval_graph.py`；跑 L vs B + 路由标签准确率；global/comparison 与压力层枚举/过滤桶数字回填。退出：G2 效果门过、precise 守卫无回归、路由准确率实测记录。
6. **灰度放量**：影子记录路由命中（不查图）→ 开 enabled；观察简单桶延迟与图谱 hop 成本。退出：G2 门全过。

新增/修改文件：`app/kb/graph_build.py`、`app/core/graph_retrieval.py`、`tests/graph/test_graph_retrieval.py`、`evals/baseline/eval_graph.py`（新增）；`retrieve_knowledge` 首轮图谱分支+融合、`app/config.py`、`docker-compose.yml`、`Makefile`（修改）。**循环侧零改动。**

### 11.5 验收顺序（G2 门，不可跳）

数据审计（边级溯源 100%）→ 安全测试（越界/注入/超时/只读）→ 路由标签准确率 → L vs B 效果（global/comparison 改善、precise 守卫无回归）。硬门槛：简单 FAQ 进图比例 0、Neo4j 宕机回退演练、属性混淆不上升、图谱证据分数分布已测量。**顺序不可跳：数据审计必须在路由评测之前。**

### 11.6 循环侧零改动 + 交互指标

- 循环对来源无感知：`agentic_hits` 首轮即含图谱渲染证据，图谱后插不需要改循环（**这是循环先行的核心理由**：若先做图谱，循环的合并/闸门口径会被图谱分数口径问题拖着一起改，风险耦合）。
- v1 边界：循环只补检文本，**不 refine 图谱槽位**。槽位错=路由/解析问题 → 文本回退+飞轮治理；图谱槽位 refinement 是 v2 候选。
- G3 交互指标：图谱开启后循环触发率应下降（图谱首轮就凑齐证据）；若不降说明融合或路由有问题。四臂 2×2 消融 T/L/G/B（`eval_ablation.py`）每桶收益归因到具体引擎。

### 11.7 下一阶段完成定义（历史验收门）

> 本节记录 GraphRAG 开工前预设的验收门，不代表当前仍待执行。双引擎已完成核心验收；实际结果与边界以协同规格 §6、§10 及 GraphRAG Spec §13 为准。

- **图谱单引擎完成** = G2 全过（数据审计/安全/路由/回退演练）+ enabled=True 放量 + 图谱证据分数分布测量与预案决策记录。
- **整体完成（缺一不可）**：G3 四臂归因报告（每桶归因到引擎、交互指标合理）；全量红线零回归（RAG 评测 相对重基线 T、守卫集、红队/韧性、perf 延迟）；两引擎均 enabled 且降级演练通过；文档闭环（指标清单/三份 Spec/降范围决策）；报告每个数字可追溯到一份冻结报告。
- **不算完成**：只跑通 demo 无冻结对比；只离线改善未放量；红线有回归但"收益大"；数字无法追溯；审计未过就上图谱查询。任一情形都停在对应门，不宣称完成。
