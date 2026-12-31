-- =============================================================
-- · 扩展 low_confidence_questions.source 枚举值
-- 修复：Milvus 降级 (milvus_unavailable) 与售前缺口飞轮
-- (presales_no_candidate / presales_query_rejected) 写入低置信池时
-- 因 ENUM 越界触发 MySQL 1265 DataError 的问题。
-- =============================================================

SET NAMES utf8mb4;

ALTER TABLE low_confidence_questions
  MODIFY COLUMN source ENUM(
    'retrieval_low_conf',
    'self_check',
    'user_feedback',
    'milvus_unavailable',
    'presales_no_candidate',
    'presales_query_rejected'
  ) NOT NULL COMMENT '入池入口:检索证据低 / 生成自评不足 / 用户反馈未解决 / Milvus降级 / 售前无候选 / 售前查询拦截';
