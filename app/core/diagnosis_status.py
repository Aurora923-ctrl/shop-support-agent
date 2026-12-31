"""售后联合诊断的流程状态词表（独立命名空间，不读写 ticket_*/refund_*/presales_*）。"""

IDLE = "idle"
GATHERING = "gathering"
AWAITING_ORDER = "awaiting_order"
TROUBLESHOOTING_PENDING = "troubleshooting_pending"
TROUBLESHOOTING_FAILED = "troubleshooting_failed"
RESOLUTION_READY = "resolution_ready"
HANDED_OFF = "handed_off"
CLOSED = "closed"
CANCELLED = "cancelled"
ARCHIVED = "archived"
FAILED = "failed"

# 活跃态：多轮补充、报告排障结果、回答追问或点击动作卡前，路由需要把本轮留在 repair_or_warranty。
ACTIVE_STATUSES = frozenset({
    AWAITING_ORDER, TROUBLESHOOTING_PENDING, TROUBLESHOOTING_FAILED, RESOLUTION_READY,
})

# 终态：下一轮不继承本案；再次进入 repair_or_warranty 时新建诊断帧。
TERMINAL_STATUSES = frozenset({
    CLOSED, CANCELLED, ARCHIVED, FAILED, HANDED_OFF,
})
