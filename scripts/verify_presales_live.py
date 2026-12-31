"""售前真实模型端到端验证：登录 → 推荐 → 点按钮加购 → 确认 → 查库。"""
import json
import asyncio

import httpx
import asyncmy

from app.config import settings

BASE = "http://localhost:8000"


def parse_sse(text):
    events, deltas = [], []
    for line in text.split("\n"):
        if line.startswith("data: ") and "[DONE]" not in line:
            try:
                d = json.loads(line[6:])
            except Exception:
                continue
            if "delta" in d:
                deltas.append(d["delta"])
            elif d.get("event"):
                events.append(d)
    return "".join(deltas), events


async def main():
    c = httpx.Client(base_url=BASE, timeout=180,
                     headers={"Origin": BASE})
    r = c.post("/api/auth/login", json={
        "username": settings.auth_customer_username,
        "password": settings.auth_customer_password})
    print("login:", r.status_code)
    csrf = r.json()["csrf_token"]
    h = {"X-CSRF-Token": csrf}

    # 第一轮：推荐咨询（库内猫砂盆 899/1099，预算 1500 保证有候选）
    r = c.post("/api/chat", json={"message": "1500元以内有什么猫砂盆推荐"}, headers=h)
    answer, events = parse_sse(r.text)
    print("== 第一轮回答 ==")
    print(answer[:500])
    actions = [e for e in events if e.get("event") == "actions"]
    done = [e for e in events if e.get("event") == "done"]
    print("actions:", json.dumps(actions, ensure_ascii=False)[:300])
    cid = done[0]["conversation_id"]

    # 第二轮：模拟前端按钮点击
    r = c.post("/api/chat", json={"message": "帮我把刚才推荐的加入购物车",
                                  "conversation_id": cid}, headers=h)
    answer2, events2 = parse_sse(r.text)
    intr = [e for e in events2 if e.get("event") == "interrupt"]
    print("== 第二轮（加购） ==")
    if intr:
        print("interrupt kind:", intr[0].get("kind"))
        print("preview:", json.dumps(intr[0].get("preview"), ensure_ascii=False)[:400])
    else:
        print("无 interrupt，回答:", answer2[:300])
        print("events:", json.dumps(events2, ensure_ascii=False)[:400])
        return

    # 第三轮：确认
    r = c.post("/api/actions/resume", json={"conversation_id": cid, "confirmed": True}, headers=h)
    print("resume status:", r.status_code)
    if r.status_code != 200:
        print("resume body:", r.text[:500])
        return
    print("resume raw SSE:", r.text[:1200])
    answer3, events3 = parse_sse(r.text)
    print("== 确认后回答 ==")
    print(answer3[:300])

    # 查库
    conn = await asyncmy.connect(host="127.0.0.1", port=3306, user="root",
                                 password="root", db="mewhelp", charset="utf8mb4")
    cur = conn.cursor()
    await cur.execute("SELECT cart_no, user_id, total_amount, idempotency_key FROM cart_drafts ORDER BY cart_id DESC LIMIT 3")
    for row in await cur.fetchall():
        print("cart:", row)
    await cur.execute("SELECT product_id, product_name_snapshot, unit_price, quantity FROM cart_items ORDER BY id DESC LIMIT 5")
    for row in await cur.fetchall():
        print("item:", row)
    conn.close()


asyncio.run(main())
