-- =============================================================
-- checkpointer 独立库初始化
-- 文件名以 00 前缀排在 001 迁移之前，首启空卷时自动执行。
-- saver 启动时只建表、不建库，故库必须先存在，否则应用启动即失败。
-- 不手动指定 COLLATE：使用 MySQL 8 默认的 utf8mb4_0900_ai_ci，
-- 避免与 asyncmy 连接默认排序规则冲突（1267 collation 冲突）。
-- 已有数据卷不重放 initdb 时，由 scripts/container_init.py 兜底。
-- =============================================================
CREATE DATABASE IF NOT EXISTS mewhelp_checkpoints CHARACTER SET utf8mb4;
