"""Evaluate the production context task router on a small frozen sample.
Run with: uv run python -m evals.components.eval_intent
"""
import asyncio

from app.core.route_classifier import classify
from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup

SAMPLES = [
    ("订单1001的快递到哪了", "logistics_status_lookup"),
    ("我买的东西发货了吗", "logistics_status_lookup"),
    ("订单2002现在什么状态", "order_status_lookup"),
    ("我上周下的单多少钱来着", "order_status_lookup"),
    ("这款猫粮多少钱一包", "product_recommendation"),
    ("退货运费一般谁承担", "policy_search"),
    ("我要退货", "refund_application_prepare"),
    ("这个订单还能申请退款吗", "refund_application_prepare"),
    ("我的猫爬架坏了能保修吗", "repair_or_warranty"),
    ("换新进度到哪了", "after_sales_status_lookup"),
    ("你们这什么破服务,我要投诉", "complaint"),
    ("太差了给我个说法", "complaint"),
    ("帮我建个工单", "create_ticket"),
    ("猫砂盆漏电了,帮我建个工单跟进", "create_ticket"),
    ("你好呀", "chitchat"), ("今天天气不错", "chitchat"),
    ("帮我写一段 Python 代码", "clarify"), ("阿斯顿发发", "clarify"),
]

VALID_TASKS = {
    "order_status_lookup", "logistics_status_lookup", "ticket_status_lookup",
    "create_ticket", "transfer_human", "complaint", "refund_status_lookup",
    "policy_search", "refund_application_prepare", "after_sales_status_lookup",
    "repair_or_warranty", "add_to_cart",
    "product_knowledge", "product_recommendation", "business_fallback",
    "chitchat", "clarify",
}


async def main():
    passed = invalid = 0
    for query, expected in SAMPLES:
        result = await classify(query)
        task = result.execution_route
        passed += task == expected
        invalid += task not in VALID_TASKS
        print(f"{'PASS' if task == expected else 'FAIL'} {query!r} -> {task}; expected={expected}")

    history = "用户:订单1001的快递到哪了\n客服:已发货,深圳分拨中心\n用户:那我想退了\n客服:好的,帮您看下退款\n"
    result = await classify("那它现在到哪了", history)
    print(f"多轮指代：{result.execution_route}（期望 logistics_status_lookup）")
    print(f"任务判对 {passed}/{len(SAMPLES)}；非法任务 ID {invalid} 条")


async def _with_gateway():
    await gateway_startup()
    try:
        await main()
    finally:
        await gateway_shutdown()


if __name__ == "__main__":
    asyncio.run(_with_gateway())
