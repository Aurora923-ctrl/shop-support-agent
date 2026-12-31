-- =============================================================
-- · 分层上下文 · 建表 DDL
-- conversations.summary 与 summary_upto_msg_id 是唯一摘要存储及覆盖边界；
-- 新增层 1 起点列，不再单独保存分段摘要表。
--
-- 层的边界靠消息 id 表达,不搬数据:
--   id ≤ summary_upto_msg_id          已进摘要
--   summary_upto < id ≤ layer1_from   层 2,渲染成半压形态
--   id > layer1_from                  层 1,原样
--
-- =============================================================

SET NAMES utf8mb4;

ALTER TABLE conversations
  ADD COLUMN layer1_from_msg_id BIGINT UNSIGNED NULL
    COMMENT '层1(原文)起点;此 id 之后原样,之前渲染成半压形态'
    AFTER summary_upto_msg_id;

