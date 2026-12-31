CREATE TABLE refund_authorizations (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  token_hash CHAR(64) NOT NULL,
  user_id VARCHAR(64) NOT NULL,
  conversation_id BIGINT UNSIGNED NOT NULL,
  order_id VARCHAR(32) NOT NULL,
  expires_at DATETIME NOT NULL,
  consumed_at DATETIME NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_refund_authorizations_token_hash (token_hash),
  KEY idx_refund_authorizations_expiry (expires_at),
  CONSTRAINT fk_refund_authorizations_user
    FOREIGN KEY (user_id) REFERENCES users (id),
  CONSTRAINT fk_refund_authorizations_conversation
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='一次性退款提交授权';
