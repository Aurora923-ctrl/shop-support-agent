"""容器启动前置：确保 LangGraph checkpointer 库存在，并幂等补齐 tickets 写入保障列。

saver 只建表、不建库。全新数据卷由 ``sql/00-create-checkpointer-db.sql``
在首启时建库；已有数据卷不会重放 initdb，由本脚本在应用入口兜底，
保证 ``docker compose up`` 在两种路径下都能一键成功。

同理，``sql/013_ticket_idempotency.sql`` 只在空数据卷首启执行；历史数据卷
遗漏该迁移会导致真实建单报 Unknown column，故在本入口用 information_schema
幂等判断后补列、补唯一键，已存在则安全跳过。

``sql/027_ticket_material_snapshot.sql`` 同样在新卷初始化时运行；旧卷由本入口
幂等补齐快照与负载摘要列，历史工单保持 NULL，不伪造历史确认材料。

"""
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import settings


async def ensure_checkpointer_database() -> None:
    """连接到 MySQL 服务端（不指定库），幂等创建 checkpointer 库。"""
    url = settings.checkpointer_url
    # checkpointer URL 用 mysql:// 给 asyncmy；SQLAlchemy 异步引擎需要 mysql+asyncmy://
    if url.startswith("mysql://"):
        url = "mysql+asyncmy://" + url[len("mysql://"):]
    slash = url.rfind("/")
    database = url[slash + 1:].split("?", 1)[0]
    server_url = url[:slash]

    engine = create_async_engine(server_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(f"CREATE DATABASE IF NOT EXISTS `{database}` CHARACTER SET utf8mb4")
            )
    finally:
        await engine.dispose()


async def ensure_ticket_idempotency_column() -> None:
    """存量库幂等补齐 tickets.idempotency_key 与唯一键；列/键已存在则跳过。"""
    engine = create_async_engine(settings.database_url)
    try:
        async with engine.begin() as conn:
            col = await conn.execute(text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = DATABASE() AND table_name = 'tickets' "
                "AND column_name = 'idempotency_key'"))
            if col.first() is None:
                await conn.execute(text(
                    "ALTER TABLE tickets ADD COLUMN idempotency_key VARCHAR(128) NULL "
                    "COMMENT '服务端生成的建单操作键,重复操作返回原工单'"))

            key = await conn.execute(text(
                "SELECT 1 FROM information_schema.table_constraints "
                "WHERE table_schema = DATABASE() AND table_name = 'tickets' "
                "AND constraint_name = 'uk_tickets_idempotency_key'"))
            if key.first() is None:
                await conn.execute(text(
                    "ALTER TABLE tickets ADD UNIQUE KEY uk_tickets_idempotency_key "
                    "(idempotency_key)"))

            for column, ddl in (
                ("material_snapshot", "JSON NULL COMMENT '用户确认时的工单材料快照'"),
                ("payload_hash", "CHAR(64) NULL COMMENT '规范化工单负载摘要'"),
            ):
                exists = await conn.execute(text(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_schema = DATABASE() AND table_name = 'tickets' "
                    "AND column_name = :column"), {"column": column})
                if exists.first() is None:
                    await conn.execute(text(
                        f"ALTER TABLE tickets ADD COLUMN {column} {ddl}"))
    finally:
        await engine.dispose()


async def main() -> None:
    await ensure_checkpointer_database()
    await ensure_ticket_idempotency_column()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
