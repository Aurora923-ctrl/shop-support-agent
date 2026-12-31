"""压测场景定义:三类业务请求、混合权重、各负载形态默认参数。

三类请求对应三条真实执行路径(均已在本地验证):
- 知识问答 "猫砂盆怎么用":knowledge 路径,真实 Milvus+BM25 混合检索、RRF、重排,
  收到 citations + done。
- 订单查询 "我的订单到哪了":business 路径,ReAct 环内真实调用 query_order 查电商交易仓储,
  收到 tool + done。
- 退款咨询 "怎么退货":商品级 refund 路径,先校验本人订单并要求选择订单、商品和填写
  质量问题，首轮收到 interrupt（这是正常的人机交互节点，不是错误）；完成信息收集后才
  检索政策并返回 quality_refund_form。
"""

from __future__ import annotations

# (标签, 消息内容, 终态事件):终态事件用于判断一轮是否正常结束
KNOWLEDGE = ("knowledge", "猫砂盆怎么用", "done")
ORDER = ("order", "我的订单到哪了", "done")
REFUND = ("refund", "怎么退货", "interrupt")

# 单场景基线用:每类单独压
SCENARIOS = {
    "knowledge": KNOWLEDGE,
    "order": ORDER,
    "refund": REFUND,
}

# 混合负载权重(方案 5.2:知识 60% / 订单 30% / 退款 10%)
MIX_WEIGHTS = {
    "knowledge": 60,
    "order": 30,
    "refund": 10,
}

# 多轮长连接:同一用户在一条会话上顺序发的轮次(方案 5.3,3-5 轮)
LONG_TURN_MESSAGES = [
    "猫砂盆怎么用",
    "我的订单到哪了",
    "猫砂盆怎么清理",
    "怎么退货",
]

# 各负载形态默认参数(本地开发机现实取值,可被命令行覆盖)
# users: 虚拟用户数; spawn_rate: 每秒启动用户数; run_time: 持续时长(秒)
LOAD_SHAPES = {
    # 单场景基线:固定 50 用户
    "baseline": {"users": 50, "spawn_rate": 20, "run_time": 60},
    # 容量测试三档
    "capacity_50": {"users": 50, "spawn_rate": 20, "run_time": 90},
    "capacity_100": {"users": 100, "spawn_rate": 30, "run_time": 90},
    "capacity_200": {"users": 200, "spawn_rate": 40, "run_time": 90},
    # 混合负载:固定 100 用户
    "mixed": {"users": 100, "spawn_rate": 30, "run_time": 120},
    # 多轮长连接:50 用户常驻
    "long_lived": {"users": 50, "spawn_rate": 20, "run_time": 120},
    # 浸泡:容量 50% 并发,压缩时长(现实约束只跑几分钟,报告标注为压缩版)
    "soak": {"users": 50, "spawn_rate": 20, "run_time": 300},
    # 峰值:由 locustfile 的 LoadTestShape 控制瞬间拉满再回落
    "spike": {"peak_users": 200, "base_users": 20, "run_time": 90},
}

# 极限测试阶梯:逐步加压找拐点(方案 5.5)
STRESS_STEPS = [
    (20, 45),    # (用户数, 该档持续秒数)
    (50, 45),
    (100, 45),
    (150, 45),
    (200, 45),
    (250, 45),
    (300, 45),
]
