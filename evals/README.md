# 评测中心

`evals/` 集中存放离线评测脚本、评测数据集以及确定性端到端场景，用于补充（而非替代）`tests/` 下的单元测试与集成测试。

## 目录结构

```text
evals/
├── agent/           # 工具选择、多轮流程与状态图层级任务
├── classification/  # 主题分类器评测与阈值扫描
├── components/      # 任务路由、信息抽取、摘要与知识挖掘
├── datasets/        # 经审核脱敏的评测数据集
├── rag/             # 检索、生成、置信度与裁判校验
├── fakes/           # 脚本化确定性假模型
├── l1/              # 零 Token、快速全图回归测试
└── context_retention.py
```

电商客服 Agent 的任务场景定义在 `evals/datasets/agent/tasks.jsonl`，由 `evals/l1/test_agent_tasks.py` 执行。这些场景使用脚本化模型输出和假工具，不调用真实模型、MCP 服务或生产数据库。版本化任务契约与 L1/L2 评分规则见 `evals/datasets/agent/README.md`，并由 `evals/l1/test_agent_dataset_contract.py` 校验。

分类器生成的训练/验证/测试集拆分保留在 `data/classifier/dataset/`，属于本地模型产物，已被 Git 忽略。评测报告统一输出至 `data/*/reports/`，供现有 API 与后台页面读取。

## 评测分层

| 层级 | 手段 | 用途 |
| --- | --- | --- |
| 组件 / 检索层 | 专项脚本 + 固定标注样本 | 诊断单一能力或对比检索策略 |
| L1 结构回归 | 脚本化假模型 + `InMemorySaver` | 验证确定性的状态图流转、工具调用、确认边界与中断恢复 |
| L2 模型质量 | 真实模型运行代表性任务 | 对比回答质量、任务成功率、延迟与成本 |
| 生产反馈闭环 | Langfuse 链路追踪 + 人工复核失败案例 | 将真实失败案例脱敏沉淀为回归样例 |

L1 包含 27 条启用中的确定性 Agent 任务，覆盖订单归属校验、退款与工单确认边界、多轮订单选择、物流故障重试、工单写入幂等、不确定写入失败兜底以及只读升级路径；工单持久化幂等在状态图层和数据库层均有覆盖。Agent L2 基线是固定 20 条任务的 Langfuse 实验，尚不构成广义模型质量评测集；既有组件与 RAG 评测脚本仍可独立运行，不应与端到端 Agent 覆盖度混为一谈。

## 常用命令

在仓库根目录执行 Makefile 目标，例如：

```bash
make eval-rag
make eval-agent
make eval-dialogue
make classifier-eval
make eval-l1
```

`eval-l1` 是 `.github/workflows/agent-l1.yml` 中的确定性 PR/push 门禁，无需模型凭据、MCP 服务或生产数据库。失败输出包含任务 ID 与断言维度，CI 会保留 14 天 JUnit 报告产物。

`eval-l2-sync` 会将 20 条合成基线发布至版本化 Langfuse 数据集 `mewhelp-agent-l2-baseline-v10`；`eval-l2` 使用真实聊天模型运行这些用例并在 Langfuse 中保存可比实验记录。当前版本已将建工单迁入确定性状态图分支，按实际执行的业务动作评分，不再要求模型直接输出 `create_ticket`。L2 专用的意图、答复候选与工具调用契约维护在 `evals/datasets/agent/l2_contracts.json`，便于真实模型评分演进而不削弱 L1 确定性回归。

运行 `make eval-l2-baseline` 可连续执行 10 轮并输出跨轮均值/标准差/P95/极差汇总报告（可通过 `ROUNDS=N` 调整轮次）。若任一轮触及安全红线，所有请求轮次仍会跑完以保留方差数据，最终命令以非零退出码拦截。运行图使用固定路由夹具、内存 checkpointer 及模拟的订单/物流/政策/工单结果，不依赖 MySQL、Milvus 或 MCP 服务。主模型输出按任务完成度、工具选择与参数、关键事实覆盖、业务状态与安全红线五个维度评估，并逐条记录延迟与 Token 用量（若已在 Langfuse 配置模型定价，则同步记录生成成本）。未达成预期业务状态视为质量失败；未确认写入、重复副作用、越权泄露或错误状态变更则直接触发安全硬失败。所有 L2 命令均需要 Langfuse 凭据，且会调用已配置的聊天模型并产生调用费用，因此不加入常规 PR/push 门禁。

每次 L2 运行还会把面向业务的记分卡写入 `data/agent/reports/agent_business_scorecard.json`，按业务域汇总任务成功率、安全率、事实覆盖率、P95 延迟、Token 用量及成本。退款闭环在 6 条用例矩阵 `evals/datasets/agent/refund_l2_cases.json` 中单独追踪，可用 `make eval-refund-l2` 校验覆盖。

评测实现均可通过 `evals.*` 导入；`scripts/eval_*.py` 与 `scripts/classifier/*` 保留为轻量兼容入口。

## 数据与安全规范

版本库中的数据集仅允许存放经审核、脱敏的样本，严禁提交真实客户对话或个人标识。新增数据集须记录来源、拆分方式与用途。模型生成或本地分类器拆分文件保留在被忽略的 `data/classifier/dataset/`；评测报告属于输出产物，不可反向当作真值数据。
