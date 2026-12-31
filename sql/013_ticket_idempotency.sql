-- 同一客服回合重复执行建单时,复用原工单
-- 本文件保持简单 ALTER，供空数据卷 initdb（表为新建，安全）与测试建表（每次 DROP 重建）使用。
-- 存量数据卷不会重放 initdb，其幂等补列由应用入口 scripts/container_init.py 基于
-- information_schema 判断后执行，避免在历史库重放本文件时报 Duplicate column。

ALTER TABLE tickets
  ADD COLUMN idempotency_key VARCHAR(128) NULL COMMENT '服务端生成的建单操作键,重复操作返回原工单';

ALTER TABLE tickets
  ADD UNIQUE KEY uk_tickets_idempotency_key (idempotency_key);
