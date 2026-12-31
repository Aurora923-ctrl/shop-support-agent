import os

# Windows 本机 OpenBLAS 默认按 CPU 核数预分配线程池内存，内存碎片化时会
# "Memory allocation still failed after 10 retries" 静默崩溃（pytest 无报错退出）。
# 在任何 numpy/OpenBLAS 被导入前限制为单线程；用 setdefault 不覆盖外部显式配置。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pathlib

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.gateway import shutdown as gateway_shutdown, startup as gateway_startup
from app.auth.dependencies import Principal, get_current_principal, require_admin, require_csrf, require_customer

_DDL_FILES = [
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "002_auth_users.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "001_core_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "007_ticket_type.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "013_ticket_idempotency.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "027_ticket_material_snapshot.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "003_knowledge_chunks_ddl.sql",
    # 挖知识加人工闸:给 qa_extraction_staging 的 status 补 approved/rejected 两个终态
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "005_knowledge_staging_review.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "006_rag_eval_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "008_conversation_summary_ddl.sql",
    # 分层上下文:conversations 记录层1 锚点
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "009_conversation_layers.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "010_tool_audit_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "011_review_queue_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "012_topic_classifications_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "014_auth_conversations.sql",
    # 电商交易域六张真实表,取代 random mock
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "015_ecommerce_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "018_refund_authorization.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "019_refund_rule_fields.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "020_refund_verification.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "021_message_partial_status.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "022_refund_case.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "023_refund_evidence_analysis.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "024_human_handoff.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "025_handoff_summary.sql",
    # 售前意向单两表（购物车草稿，不接支付）
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "026_presales_cart_ddl.sql",
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "028_refund_analysis_removal.sql",
    # 跨会话长期记忆两表（用户画像 + 情节台账）
    pathlib.Path(__file__).resolve().parent.parent / "sql" / "029_long_term_memory.sql",
]
# 删除顺序:先子表后父表;knowledge_chunks 自引用 FK 靠 FOREIGN_KEY_CHECKS=0 兜
# low_confidence_questions 有 FK 指向 review_queue,排它前面
# topic_classifications 有 FK 指向 low_confidence_questions,必须排它前面先删
# 交易域先删引用表(logistics_events/order_items),再删 orders/inventory/products
_TABLES = ["handoff_audits", "handoff_tasks", "refund_operations", "refund_decisions", "refund_fact_snapshots",
           "refund_state_transitions", "refund_cases", "mock_refund_receipts",
           "refund_evidence", "logistics_events", "order_items", "cart_items", "cart_drafts", "orders", "inventory", "product_numeric_specs", "product_features", "product_categories", "products",
           "faith_cases", "topic_classifications", "low_confidence_questions", "review_queue", "eval_runs",
           "messages", "refund_authorizations", "tickets", "tool_audit_logs",
           "user_memory_episodes", "user_memory_profiles",
           "conversations", "users",
           "qa_extraction_staging", "knowledge_chunks"]

_TEST_URL = settings.test_database_url
_DB_NAME = _TEST_URL.rsplit("/", 1)[1]
_SERVER_URL = _TEST_URL.rsplit("/", 1)[0]


def _split_sql(sql: str) -> list[str]:
    """按分号切语句,但跳过单引号字符串内的分号(部分 DDL 的 COMMENT 文案里出现 ; 和 :)。"""
    stmts, buf, in_str = [], [], False
    for ch in sql:
        if ch == "'":
            in_str = not in_str   # DDL 注释文案无转义引号,简单开关够用
        if ch == ";" and not in_str:
            stmts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    stmts.append("".join(buf))
    return stmts


def _create_table_stmts() -> list[str]:
    # 先去掉整行注释(-- ...),否则注释里的分号会把语句切错
    stmts: list[str] = []
    for ddl in _DDL_FILES:
        raw = ddl.read_text(encoding="utf-8")
        sql = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("--"))
        # 起有 ALTER TABLE(给既有表加列);文件列表顺序保证先 CREATE 后 ALTER
        for s in _split_sql(sql):
            s = s.strip()
            if not s:
                continue
            if s.upper().startswith(("CREATE TABLE", "ALTER TABLE")):
                stmts.append(s)
            elif "CREATE TABLE" in s.upper() or "ALTER TABLE" in s.upper():
                # 切分保险:语句含 CREATE/ALTER 却不以其开头 = 字符串内分号/引号切错,炸响别静默
                raise ValueError(f"DDL 切分异常({ddl.name}): {s[:80]!r}")
    return stmts


@pytest_asyncio.fixture(autouse=True)
async def _gateway_lifecycle():
    """测试环境在当前事件循环内初始化网关(生产走 FastAPI lifespan),保证直接调
    get_chat_model / embed_texts / rerank 的用例能拿到共享 client。shutdown 幂等,
    tests/gateway 里自行控制生命周期的用例不受影响。"""
    await gateway_startup()
    yield
    await gateway_shutdown()


@pytest.fixture(autouse=True)
def _no_langfuse(monkeypatch):
    """测试一律关闭 Langfuse——.env 若配了三变量,graph 测试里的 tag_task
    会把意图事件真发到本地 Langfuse(0-token 垃圾 trace 污染成本账,实测踩坑)。
    test_observability 里要开的用例自行 monkeypatch 覆盖,不受影响。"""
    monkeypatch.setattr("app.config.settings.langfuse_public_key", "")


@pytest.fixture(autouse=True)
def _legacy_api_auth(request, monkeypatch):
    """Keep business tests focused on handlers; security tests exercise production dependencies."""
    if "security" in request.node.path.parts:
        yield
        return

    from app.main import app

    principal = Principal(
        user_id="u1", username="test-u1", role="admin", session_id_hash="test"
    )
    app.dependency_overrides[get_current_principal] = lambda: principal
    app.dependency_overrides[require_customer] = lambda: principal
    app.dependency_overrides[require_admin] = lambda: principal
    app.dependency_overrides[require_csrf] = lambda: None
    yield
    app.dependency_overrides.pop(get_current_principal, None)
    app.dependency_overrides.pop(require_customer, None)
    app.dependency_overrides.pop(require_admin, None)
    app.dependency_overrides.pop(require_csrf, None)


@pytest_asyncio.fixture()
async def _test_engine():
    """function 级:确保测试库存在 + 重建核心业务与知识库表。engine 在当前 event loop 创建/销毁,避免跨 loop。"""
    admin = create_async_engine(_SERVER_URL, isolation_level="AUTOCOMMIT")
    async with admin.connect() as conn:
        await conn.execute(
            text(f"CREATE DATABASE IF NOT EXISTS {_DB_NAME} CHARACTER SET utf8mb4")
        )
    await admin.dispose()

    engine = create_async_engine(_TEST_URL, pool_pre_ping=True)
    async with engine.begin() as conn:
        await conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))
        for t in _TABLES:
            await conn.execute(text(f"DROP TABLE IF EXISTS {t}"))
        await conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))
        for stmt in _create_table_stmts():
            # exec_driver_sql:原样执行,不做 :name 绑定参数解析
            # (eval_runs 的 COMMENT 里有 JSON 示例 {"recall_at_k":0.82},text() 会把 :0 当参数)
            await conn.exec_driver_sql(stmt)
        await conn.exec_driver_sql(
            "INSERT INTO users (id, username, password_hash, role, is_active) "
            "VALUES ('u1', 'test-u1', '!test-only!', 'customer', TRUE), "
            "('u_seg', 'test-u-seg', '!test-only!', 'customer', TRUE), "
            "('someone-else', 'test-someone-else', '!test-only!', 'customer', TRUE)"
        )
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture()
async def db_session_factory(_test_engine, monkeypatch):
    """把 app.db.base.async_session 指向测试库,并返回该工厂供测试直接开 session。

    repository 内部通过 app.db.base.async_session(模块属性)访问,故 monkeypatch 生效;
    测试要自建 session 时用本 fixture 的返回值,勿在测试模块顶层 from-import async_session。
    """
    factory = async_sessionmaker(_test_engine, expire_on_commit=False)
    monkeypatch.setattr("app.db.base.async_session", factory)
    return factory


@pytest_asyncio.fixture()
async def db_clean():
    """占位:表由 _test_engine 每个测试重建,无需额外清理。保留以兼容测试签名。"""
    yield


@pytest.fixture()
def client():
    """返回 FastAPI TestClient 用于 API 测试(包含 actions 路由)。"""
    from app.auth.dependencies import Principal, get_current_principal
    from app.api.actions import router as actions_router
    test_app = FastAPI()
    test_app.include_router(actions_router)
    test_app.dependency_overrides[get_current_principal] = lambda: Principal(
        user_id="u1", username="test-u1", role="customer", session_id_hash="test"
    )
    return TestClient(test_app)
