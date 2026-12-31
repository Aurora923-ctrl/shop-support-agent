"""Headless UI acceptance with API fixtures; no customer data or payment writes.

Run: uv run --with playwright python scripts/verify_refund_ui.py
Uses an already installed Chromium under the local Playwright browser cache.
Backend behavior is verified separately by the refund/database/security tests.
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]


class QuietHandler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        if path.startswith("/static/"):
            path = path[len("/static"):]
        return super().translate_path(path)

    def log_message(self, *_):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(
        QuietHandler, directory=str(ROOT / "app/static")))
    Thread(target=server.serve_forever, daemon=True).start()
    executable = os.environ.get("REFUND_TEST_CHROMIUM")
    if not executable:
        candidates = sorted((Path(os.environ["LOCALAPPDATA"]) / "ms-playwright").glob(
            "chromium-*/chrome-win*/chrome.exe"))
        if candidates:
            executable = str(candidates[-1])
    state = {"pending": None, "resumes": []}
    errors = []

    def api(route):
        path = route.request.url.split("/api/", 1)[1]
        body = None
        if path == "auth/me":
            body = {"user_id": "u1", "role": "admin", "csrf_token": "test-csrf"}
        elif path == "conversations":
            body = {"items": [{"id": 7, "preview": "退款验收会话"}]}
        elif path == "conversations/7/messages":
            body = {"items": [], "handoff": None, "pending_interrupt": state["pending"]}
        elif path == "actions/resume":
            state["resumes"].append(route.request.post_data_json)
            text = "已取消本次操作" if state["resumes"][-1].get("cancel") else "所选案件等待您补充凭证"
            frames = [{"delta": text}, {"event": "done", "conversation_id": 7}]
            route.fulfill(content_type="text/event-stream", body="".join(
                "data: " + json.dumps(frame, ensure_ascii=False) + "\n\n" for frame in frames) + "data: [DONE]\n\n")
            return
        elif path == "admin/overview":
            body = {"modules": []}
        elif path == "admin/refund-cases/RC-UNKNOWN":
            body = {"case_id": "RC-UNKNOWN", "status": "refund_pending", "description": "无法启动",
                "operation": {"operation_id": "OP-ORIGINAL", "status": "unknown"},
                "evidence": []}
        if body is None:
            route.fulfill(status=404, json={"detail": "unmocked API " + path})
        else:
            route.fulfill(json=body)

    try:
        with sync_playwright() as runtime:
            browser = runtime.chromium.launch(headless=True, executable_path=executable)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/api/**", api)
            url = f"http://127.0.0.1:{server.server_port}"
            scenarios = [
                {"kind": "select_order", "orders": [{"order_id": "OWN-1", "product": "饮水机"}]},
                {"kind": "select_refund_item", "items": [{"order_item_id": 1, "product_name": "饮水机", "quantity": 1, "line_amount": "150.00"}]},
                {"kind": "describe_refund_issue", "item": {"product_name": "饮水机"}, "prefill": "底部漏水"},
                {"kind": "select_refund_case", "cases": [{"case_id": "RC-OWN", "product_name": "饮水机"}]},
            ]
            for pending in scenarios:
                state["pending"] = pending
                page.goto(url)
                page.locator(".conv-item").click()
                cancel = page.get_by_role("button", name="取消本次操作", exact=True)
                cancel.wait_for()
                if pending["kind"] == "describe_refund_issue":
                    assert page.get_by_role("textbox", name="质量问题描述").input_value() == "底部漏水"
                cancel.click()
                page.get_by_text("已取消本次操作", exact=True).wait_for()
                assert state["resumes"][-1] == {"conversation_id": 7, "cancel": True}
            # Reload the conversation, then select the intended case rather than the latest case.
            state["pending"] = scenarios[-1]
            page.reload()
            page.locator(".conv-item").click()
            page.get_by_role("button", name="饮水机 · RC-OWN").click()
            page.get_by_text("所选案件等待您补充凭证", exact=True).wait_for()
            assert state["resumes"][-1] == {"conversation_id": 7, "refund_case_id": "RC-OWN"}
            page.goto(url + "/admin.html")
            page.locator("#refundCaseId").fill("RC-UNKNOWN")
            page.locator("#refundLookup").evaluate("form => form.requestSubmit()")
            page.get_by_text("平台结果尚未确认；客户可在原案件中查询同一退款操作。", exact=True).wait_for()
            assert page.get_by_role("button", name="记录说明并查询原退款").count() == 0
            assert not errors, errors
            output = ROOT / ".cache/refund-ui-acceptance.png"
            output.parent.mkdir(exist_ok=True)
            page.screenshot(path=str(output), full_page=True)
            browser.close()
        print("PASS: four interrupt cancellations, restored case selection, read-only pending result view; no browser script errors")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
