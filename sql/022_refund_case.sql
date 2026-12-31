-- Apply once after 021_message_partial_status.sql. Additive migration; legacy order refunds stay intact.
CREATE TABLE refund_cases (
  case_id VARCHAR(64) NOT NULL PRIMARY KEY,
  user_id VARCHAR(64) NOT NULL,
  conversation_id BIGINT UNSIGNED NOT NULL,
  order_id VARCHAR(32) NOT NULL,
  order_item_id BIGINT UNSIGNED NOT NULL,
  active_order_item_id BIGINT UNSIGNED NULL,
  case_idempotency_key VARCHAR(128) NOT NULL,
  reason_code VARCHAR(64) NOT NULL,
  description VARCHAR(1000) NOT NULL,
  claimed_amount DECIMAL(10,2) NOT NULL,
  approved_amount DECIMAL(10,2) NULL,
  quantity INT NOT NULL,
  status VARCHAR(32) NOT NULL,
  current_decision_id VARCHAR(64) NULL,
  review_ticket_no VARCHAR(32) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  UNIQUE KEY uk_refund_active_item (active_order_item_id),
  UNIQUE KEY uk_refund_case_command (case_idempotency_key),
  KEY idx_refund_case_item (order_item_id),
  FOREIGN KEY (user_id) REFERENCES users(id),
  FOREIGN KEY (conversation_id) REFERENCES conversations(id),
  FOREIGN KEY (order_id) REFERENCES orders(order_id),
  FOREIGN KEY (order_item_id) REFERENCES order_items(id),
  FOREIGN KEY (review_ticket_no) REFERENCES tickets(ticket_no)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE refund_fact_snapshots (
  snapshot_id VARCHAR(64) NOT NULL PRIMARY KEY,
  case_id VARCHAR(64) NOT NULL,
  facts JSON NOT NULL,
  captured_at DATETIME NOT NULL,
  KEY idx_refund_snapshot_case (case_id),
  FOREIGN KEY (case_id) REFERENCES refund_cases(case_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE refund_decisions (
  decision_id VARCHAR(64) NOT NULL PRIMARY KEY,
  case_id VARCHAR(64) NOT NULL,
  snapshot_id VARCHAR(64) NOT NULL,
  decision VARCHAR(32) NOT NULL,
  reason_code VARCHAR(64) NOT NULL,
  policy_version VARCHAR(64) NOT NULL,
  policy JSON NOT NULL,
  result JSON NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_refund_decision_case (case_id),
  FOREIGN KEY (case_id) REFERENCES refund_cases(case_id),
  FOREIGN KEY (snapshot_id) REFERENCES refund_fact_snapshots(snapshot_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE refund_state_transitions (
  transition_id VARCHAR(64) NOT NULL PRIMARY KEY,
  case_id VARCHAR(64) NOT NULL,
  from_status VARCHAR(32) NULL,
  to_status VARCHAR(32) NOT NULL,
  reason_code VARCHAR(1000) NOT NULL,
  operator_type VARCHAR(16) NOT NULL,
  operator_id VARCHAR(64) NULL,
  decision_id VARCHAR(64) NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_refund_transition_case (case_id),
  FOREIGN KEY (case_id) REFERENCES refund_cases(case_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE refund_operations (
  operation_id VARCHAR(64) NOT NULL PRIMARY KEY,
  case_id VARCHAR(64) NOT NULL,
  idempotency_key VARCHAR(128) NOT NULL,
  request_payload_hash CHAR(64) NOT NULL,
  request_payload JSON NOT NULL,
  provider VARCHAR(32) NOT NULL,
  status VARCHAR(16) NOT NULL,
  last_error TEXT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  UNIQUE KEY uk_refund_operation_case (case_id),
  UNIQUE KEY uk_refund_operation_command (idempotency_key),
  FOREIGN KEY (case_id) REFERENCES refund_cases(case_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE mock_refund_receipts (
  idempotency_key VARCHAR(128) NOT NULL PRIMARY KEY,
  payload_hash CHAR(64) NOT NULL,
  status VARCHAR(16) NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

ALTER TABLE refund_authorizations
  ADD COLUMN case_id VARCHAR(64) NULL,
  ADD COLUMN purpose VARCHAR(16) NULL,
  ADD COLUMN decision_id VARCHAR(64) NULL,
  ADD COLUMN payload_hash CHAR(64) NULL,
  ADD KEY idx_refund_authorization_case (case_id);

ALTER TABLE refund_evidence
  ADD COLUMN case_id VARCHAR(64) NULL,
  ADD KEY idx_refund_evidence_case (case_id);
