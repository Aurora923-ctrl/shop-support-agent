# 场景 1 硬件故障售后联合诊断：评测与同题消融报告

- 日期：2026-12-29
- 被测链路：`repair_or_warranty → after_sales_entry → diagnosis_{prepare,decide,reply}`
- 评测脚本：`evals/agent/eval_diagnosis.py`
- 原始结果：`docs/reports/eval_diagnosis_report.json`
- 运行方式：`uv run python -m evals.agent.eval_diagnosis`（离线确定性，零 token）；加 `--live` 可走真实模型网关跑同一题集。

## 1. 口径

- **数据真实**：直接读取 MySQL 种子数据（订单 1001/2002/3001/3002/5001 等）与真实 diagnosis 子图、权益快照、门禁和确定性渲染。
- **时钟可控**：每题通过 `business_now` 注入固定业务时钟，覆盖签收 48h、7×24h、保修到期等精确边界。
- **规划器替身**：默认 scripted 档用确定性替身替代 LLM 决策（先排障；用户提退款/破损尝试 `quality_refund_form`；排障失败尝试 `create_ticket`），是否放行仍由真实 `entitlement_policy.gate_action` 决定。本档证明机制正确性，不代表真实 LLM 决策准确率。
- **同题消融**：同一批用户话语同时跑两臂——诊断开启（`diagnosis_enabled=True`）与现状回退（`diagnosis_enabled=False`，每轮直接进 `prepare_ticket`）。

## 2. 结果摘要

| 指标 | 诊断开启 | 关闭诊断（基线） |
| --- | ---: | ---: |
| 订单/商品锁定正确（`order_locked`） | 18/18 | 0/18 |
| 权益快照就绪（`snapshot_ready`） | 18/18 | 0/18 |
| 排障前置且状态机逐轮符合标注 | 18/18 | 0/18 |
| 最终建议动作与标注一致 | 18/18 | 0/18 |
| 跨轮延续/归档正确 | 18/18 | 0/18 |

- 诊断开启：**18/18 题全通过，177/177 检查项通过**（含 8 道多轮题、10 道单轮边界/门禁题）。
- 基线观察：关闭诊断后 `repair_or_warranty` 直接跳 `prepare_ticket`，每轮立刻弹出工单确认草稿且 `ticket_type` 多为 `咨询`、仅截取用户原文，不含订单号、权益快照、排障步骤或动作门禁；遇到取消/已解决/越权退款等场景也无法区分。

## 3. 题集覆盖

| 类别 | 用例 | 覆盖点 |
| --- | --- | --- |
| 保修期内故障 | diag-01、02、16 | 唯一关键词锁单、按设备匹配排障步骤、失败后预填售后工单（含订单/步骤/保修信息） |
| 超保/超 7 天门禁 | diag-03、04、07 | 无正向渠道时 `create_ticket`/`quality_refund_form` 提议被剥离（`gate_stripped=true`），转人工兜底 |
| 7 天 / 48h 精确边界 | diag-05、06、08、17、18 | 45h/18h 破损与无理由可退；168h 整可退、+1s 过期；48h 整破损 eligible、+1s 过期但仍可走 7 天无理由 |
| 特殊商品属性 | diag-12 | 生鲜/不支持无理由商品：`no_reason_return_7d=excluded_by_product_flag`，退款提议剥离后转人工 |
| 未签收/物流停滞 | diag-13 | 未签收 fail-closed 成 `unverified`/`not_delivered`；物流停滞 >48h 按正向渠道预填售后工单，不误发退款 |
| 待付款/非电子 | diag-14 | 保修 `non_electronic`、无正向渠道；建单提议被剥离并转人工 |
| 终态与路由切换 | diag-09、10、11 | 用户已解决→`closed`；取消→`cancelled`；转人工→诊断归档 `archived` 且不自动建单 |
| 跨轮复用 | diag-15 | 建单后继续追问：复用同诊断案，已尝试步骤不重复累计 |

## 4. 真实链路冒烟（真实模型网关 + MySQL）

用例：`u-alice`，订单 1001 智能猫砂盆，`diagnosis_enabled=True`。

1. 第 1 轮「我的猫砂盆总是报错不转了，能修吗？」→ 路由 `repair_or_warranty`，锁定订单 1001；权益快照 `warranty_repair_12m=in_warranty`，`no_reason_return_7d/ shipping_damage_48h / price_protection_7d / exchange_7d=expired`，`logistics_stalled=normal`；状态 `troubleshooting_pending`，给出「清空废砂盒、检查滚筒卡砂、重启」步骤；无建议写操作。
2. 第 2 轮「试了，还是不行」→ 状态 `resolution_ready`，`feedback=tried_failed`，门禁放行 `create_ticket`（`gate_stripped=false`），生成 `ticket_type=售后` 草稿，描述包含「订单1001 智能猫砂盆 / 已尝试排障（猫砂盆报错）无效 / 申请保修/寄修」；仅预填，未自动写库。

## 5. 结论与限制

- 诊断开启链路在订单取证、权益快照、排障前置、动作门禁、多轮状态延续上均显著优于现状直跳建单；`diagnosis_enabled` 已默认置 `True`，关闭可一键回退 `prepare_ticket`。
- 脚本评测使用确定性规划器替身，验证的是状态机、权益策略、门禁与渲染机制，不等价于真实 LLM 准确率；真实模型档需用 `--live` 重跑并人工复核波动。
- 尚未纳入：`after_sales_status_lookup`、shadow 模式、线上统计。