ALTER TABLE products
  ADD COLUMN policy_attributes_verified BOOLEAN NOT NULL DEFAULT FALSE
  COMMENT '商品退款属性是否已由运营核验';

-- 只为仓库内置演示商品写入已核验属性；生产新增商品默认保持 FALSE，
-- 必须经过运营数据流程核验后才允许自动通过无理由退货规则。
UPDATE products
SET
  is_custom = FALSE,
  is_fresh = product_id IN ('P1003', 'P1004'),
  no_no_reason_return = product_id IN ('P1003', 'P1004'),
  policy_attributes_verified = TRUE
WHERE product_id IN ('P1001', 'P1002', 'P1003', 'P1004',
                     'P1005', 'P1006', 'P1007', 'P1008');

CREATE TABLE refund_evidence (
  id VARCHAR(64) NOT NULL,
  user_id VARCHAR(64) NOT NULL,
  conversation_id BIGINT UNSIGNED NOT NULL,
  order_id VARCHAR(32) NOT NULL,
  storage_path VARCHAR(512) NOT NULL,
  media_type VARCHAR(128) NOT NULL,
  byte_size BIGINT UNSIGNED NOT NULL,
  sha256 CHAR(64) NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_refund_evidence_owner_order (user_id, order_id),
  CONSTRAINT fk_refund_evidence_user FOREIGN KEY (user_id) REFERENCES users (id),
  CONSTRAINT fk_refund_evidence_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id),
  CONSTRAINT fk_refund_evidence_order FOREIGN KEY (order_id) REFERENCES orders (order_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='退款申请凭证索引';

ALTER TABLE tool_audit_logs
  MODIFY COLUMN status ENUM('成功','失败','超时','校验拦下','权限拒绝','规则拒绝') NOT NULL;
