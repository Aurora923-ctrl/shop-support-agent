-- freeze the confirmed ticket payload in the same row and transaction.
-- Existing tickets remain readable; historical snapshot/hash are intentionally NULL.
ALTER TABLE tickets
  ADD COLUMN material_snapshot JSON NULL COMMENT '用户确认时的工单材料快照',
  ADD COLUMN payload_hash CHAR(64) NULL COMMENT '规范化工单负载摘要';
