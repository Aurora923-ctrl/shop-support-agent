"""电商客服压测入口(locust)。

用法(在项目根执行):
  # 单场景基线(用 --tags 选一类),-u/-r/-t 控制并发与时长
  uv run locust -f perf/locustfile.py --headless --host http://127.0.0.1:8000 \
      --tags knowledge -u 50 -r 20 -t 60s --csv perf/reports/knowledge
  # 混合负载
  uv run locust -f perf/locustfile.py --headless --host http://127.0.0.1:8000 \
      --tags mixed -u 100 -r 30 -t 120s --csv perf/reports/mixed
  # 多轮长连接
  uv run locust -f perf/locustfile.py --headless --host http://127.0.0.1:8000 \
      --tags long -u 50 -r 20 -t 120s --csv perf/reports/long
  # 极限阶梯 / 峰值(用 --shape 接管加压曲线)
  uv run locust -f perf/locustfile.py --headless --host http://127.0.0.1:8000 \
      --shape stress --tags mixed --csv perf/reports/stress
  uv run locust -f perf/locustfile.py --headless --host http://127.0.0.1:8000 \
      --shape spike --tags mixed --csv perf/reports/spike
"""

from __future__ import annotations

import json
import random
import time

from locust import HttpUser, LoadTestShape, between, events, tag, task
from locust.exception import StopUser

import scenarios

# --------------------------------------------------------------------------- #
# 自定义命令行参数:加压曲线
# --------------------------------------------------------------------------- #
@events.init_command_line_parser.add_listener
def _add_args(parser):
    parser.add_argument(
        "--shape",
        type=str,
        default="",
        choices=["", "stress", "spike"],
        help="加压曲线:空=固定用户(默认);stress=阶梯极限;spike=峰值突刺",
    )


class EcommerceUser(HttpUser):
    wait_time = between(2, 5)

    def on_start(self):
        # 登录拿 csrf;会话 cookie 由 HttpSession(requests.Session)自动保存
        with self.client.post(
            "/api/auth/login",
            json={"username": "demo-customer", "password": "123456"},
            headers={"origin": self.host},
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"login failed {resp.status_code}")
                raise StopUser()
            self.csrf = resp.json()["csrf_token"]
            resp.success()

    def _chat(self, label: str, message: str, expected: str,
              conversation_id=None) -> tuple[bool, float | None, int | None]:
        """发一轮 SSE 请求,返回 (是否正常, TTFT 毫秒, 会话 id)。"""
        body: dict = {"message": message}
        if conversation_id is not None:
            body["conversation_id"] = conversation_id

        t0 = time.perf_counter()
        ttft = None
        terminal = None
        cid = conversation_id

        with self.client.post(
            "/api/chat",
            json=body,
            headers={"origin": self.host, "x-csrf-token": self.csrf},
            stream=True,
            catch_response=True,
            name=f"/api/chat [{label}]",
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return False, None, cid

            for raw in resp.iter_lines():
                if not raw:
                    continue
                line = raw if isinstance(raw, str) else raw.decode("utf-8")
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if "delta" in data and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                ev = data.get("event")
                if ev in ("done", "interrupt"):
                    terminal = ev
                    cid = data.get("conversation_id", cid)

            # stream 模式下 locust 原生计时只到响应头,这里改成完整端到端时长
            # (从发请求到读完终态),让 POST 行的 P50/P95/P99 真正代表一轮对话
            e2e = (time.perf_counter() - t0) * 1000.0
            resp.request_meta["response_time"] = e2e
            ok = terminal == expected
            if ok:
                resp.success()
            else:
                resp.failure(f"expected {expected}, got {terminal}")

        # TTFT 单独作为一类指标上报,locust 会统计其延迟分布并写入 CSV
        if ttft is not None:
            self.environment.events.request.fire(
                request_type="TTFT",
                name=f"ttft [{label}]",
                response_time=ttft,
                response_length=0,
                exception=None,
                context={},
            )
        return ok, ttft, cid

    # ---------------- 单场景基线(用 --tags 精确选择) ---------------- #
    @task
    @tag("knowledge")
    def t_knowledge(self):
        label, msg, term = scenarios.KNOWLEDGE
        self._chat(label, msg, term)

    @task
    @tag("order")
    def t_order(self):
        label, msg, term = scenarios.ORDER
        self._chat(label, msg, term)

    @task
    @tag("refund")
    def t_refund(self):
        label, msg, term = scenarios.REFUND
        self._chat(label, msg, term)

    # ---------------- 混合负载 ---------------- #
    @task
    @tag("mixed")
    def t_mixed(self):
        keys = list(scenarios.MIX_WEIGHTS.keys())
        weights = list(scenarios.MIX_WEIGHTS.values())
        key = random.choices(keys, weights=weights, k=1)[0]
        label, msg, term = scenarios.SCENARIOS[key]
        self._chat(label, msg, term)

    # ---------------- 多轮长连接 ---------------- #
    @task
    @tag("long")
    def t_long(self):
        cid = None
        turns = scenarios.LONG_TURN_MESSAGES
        for i, msg in enumerate(turns):
            expected = "interrupt" if msg == "怎么退货" else "done"
            ok, _, cid = self._chat(f"long-{i}", msg, expected, cid)
            if not ok:
                return
            if i < len(turns) - 1:
                self.wait()  # 模拟用户阅读停顿,保持会话常驻


# --------------------------------------------------------------------------- #
# 加压曲线:统一在 LoadTestShape 里控制(固定/阶梯/峰值)
# --------------------------------------------------------------------------- #
class PerfShape(LoadTestShape):
    def tick(self):
        opts = self.runner.environment.parsed_options
        shape = opts.shape
        run = self.get_run_time()

        if shape == "stress":
            elapsed = 0
            for users, duration in scenarios.STRESS_STEPS:
                if run < elapsed + duration:
                    return users, 30, [EcommerceUser]
                elapsed += duration
            return None  # 阶梯走完,停止

        if shape == "spike":
            peak = scenarios.LOAD_SHAPES["spike"]
            base, peak_n = peak["base_users"], peak["peak_users"]
            if run < 15:                                  # 低负载基线
                return base, 20, [EcommerceUser]
            if run < 25:                                  # 10 秒内瞬间拉到峰值
                return peak_n, 200, [EcommerceUser]
            if run < 60:                                  # 快速回落到低负载
                return base, 50, [EcommerceUser]
            return None

        # 默认:固定用户数,跑满命令行 -t 时长
        users = opts.num_users
        if run >= opts.run_time:
            return None
        return users, opts.spawn_rate, [EcommerceUser]
