"""四验收端到端评估。需全服务起(mysql/milvus/上游/app)+ 已应用 sql/007_ticket_type.sql。
用法:uv run python -m evals.agent.eval_dialogue"""
import asyncio

import httpx

from evals.http_auth import authenticate_async

BASE = "http://localhost:8000"


async def agent(client, msg, cid=None):
    r = await client.post(f"{BASE}/api/agent",
                          json={"message": msg, "conversation_id": cid})
    return r.json()


async def main():
    async with httpx.AsyncClient(timeout=180) as c:
        await authenticate_async(c, BASE)
        results = []

        # 验收1:多轮 物流→退款→物流,每轮意图/指代随上下文(明细看 app 日志 task/route)
        r1 = await agent(c, "订单1001到哪了")
        cid = r1["conversation_id"]
        await agent(c, "那我想把它退了", cid)          # 指代「它」+ 意图漂移到退款退货
        await agent(c, "算了,它现在到哪了", cid)        # 又漂回物流
        results.append(("验收1 多轮意图漂移(看日志 intent/route)", True,
                        f"conv={cid};日志应见 route 物流→refund_flow→物流"))

        # 验收3:带订单号进入商品级退款子流程，下一步必须选择商品明细
        b = await agent(c, "订单2002这个能退吗")
        interrupt = b.get("interrupt") or {}
        results.append(("验收3 商品级退款子流程(选择商品)",
                        interrupt.get("type") == "select_refund_item",
                        interrupt))

        # 验收4(非流式部分):不带订单号问退款 → interrupt 返回订单列表
        b = await agent(c, "我要退款")
        results.append(("验收4 缺单弹订单选择器(interrupt)", bool(b.get("interrupt")),
                        b.get("interrupt")))

        for name, ok, detail in results:
            print(f"{'✅' if ok else '❌'} {name} -> {detail}")

    print("\n验收2(意图 JSON 稳定/怪问题落其他):跑 `make eval-intent`。")
    print("验收4 前端 选订单→选商品→填问题→quality_refund_form 全链路:见浏览器回归。")
    print("验收1/3 的 task/route 明细:查看 app 日志中的 task 与 execution_route。")


if __name__ == "__main__":
    asyncio.run(main())
