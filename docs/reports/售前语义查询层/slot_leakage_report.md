# D11 新槽位误抽取探针（真实模型）

- 运行时间：2026-11-19T12:53:34
- 口径：真实 LLM 意图契约；样例均为非导购问法；断言 sort_by/warranty_min 为空。

| 样例 | 期望九类 | sort_by | warranty_min | aggregate_fn | 判定 |
|---|---|---|---|---|---|
| 订单1001的快递到哪了 | 物流 | None | None | None | PASS |
| 我买的东西发货了吗 | 物流 | None | None | None | PASS |
| 订单2002现在什么状态 | 订单 | None | None | None | PASS |
| 我上周下的单多少钱来着 | 订单 | None | None | None | PASS |
| 这款猫粮多少钱一包 | 商品咨询 | None | None | None | PASS |
| 退货运费一般谁承担 | 商品咨询 | None | None | None | PASS |
| 我要退货 | 退款退货 | None | None | None | PASS |
| 这个订单还能申请退款吗 | 退款退货 | None | None | None | PASS |
| 我的猫爬架坏了能保修吗 | 售后 | None | None | None | PASS |
| 换新进度到哪了 | 售后 | None | None | None | PASS |
| 你们这什么破服务,我要投诉 | 投诉 | None | None | None | PASS |
| 太差了给我个说法 | 投诉 | None | None | None | PASS |
| 帮我建个工单 | 人工 | None | None | None | PASS |
| 猫砂盆漏电了,帮我建个工单跟进 | 人工 | None | None | None | PASS |
| 你好呀 | 闲聊 | None | None | None | PASS |
| 今天天气不错 | 闲聊 | None | None | None | PASS |
| 帮我写一段 Python 代码 | 其他 | None | None | None | PASS |
| 阿斯顿发发 | 其他 | None | None | None | PASS |

结果：18/18 通过（误抽取 0 条）。
说明：真实模型存在非确定性，失败需如实重跑记录，不得改样例凑分。
