-- reliable human handoff
SET NAMES utf8mb4;

ALTER TABLE users
  MODIFY COLUMN role ENUM('customer','admin','support') NOT NULL;

ALTER TABLE conversations
  ADD COLUMN control_mode ENUM('bot','queued','human','closed') NOT NULL DEFAULT 'bot',
  ADD COLUMN control_version BIGINT NOT NULL DEFAULT 0;

ALTER TABLE messages
  ADD COLUMN sender_type ENUM('customer','agent','human','system') NOT NULL DEFAULT 'customer',
  ADD COLUMN sender_user_id VARCHAR(64) NULL,
  ADD COLUMN client_message_id VARCHAR(128) NULL,
  ADD COLUMN payload_hash VARCHAR(64) NULL,
  ADD COLUMN run_id VARCHAR(64) NULL,
  ADD KEY idx_messages_conversation_id_id (conversation_id, id),
  ADD UNIQUE KEY uk_messages_client_message (conversation_id, sender_user_id, client_message_id);

CREATE TABLE handoff_tasks (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL,
  customer_id VARCHAR(64) NOT NULL,
  status ENUM('queued','assigned','resolved','closed_unresolved','cancelled')
    NOT NULL DEFAULT 'queued',
  version BIGINT NOT NULL DEFAULT 0,
  reason_code VARCHAR(64) NOT NULL,
  origin_message_id BIGINT UNSIGNED NULL,
  assignee_id VARCHAR(64) NULL,
  requested_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  claimed_at DATETIME NULL,
  closed_at DATETIME NULL,
  failure_audit_refs JSON NULL,
  context_sources JSON NULL,
  context_upto_message_id BIGINT UNSIGNED NULL,
  context_summary TEXT NULL,
  summary_status ENUM('missing','ready','failed') NOT NULL DEFAULT 'missing',
  resolution_code VARCHAR(64) NULL,
  resolution_note TEXT NULL,
  close_payload_hash VARCHAR(64) NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uk_handoff_tasks_conversation (conversation_id),
  KEY idx_handoff_tasks_status_requested (status, requested_at),
  CONSTRAINT fk_handoff_tasks_conversation
    FOREIGN KEY (conversation_id) REFERENCES conversations (id),
  CONSTRAINT fk_handoff_tasks_customer
    FOREIGN KEY (customer_id) REFERENCES users (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人工接管任务';

CREATE TABLE handoff_audits (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  handoff_id BIGINT UNSIGNED NOT NULL,
  actor_type VARCHAR(16) NOT NULL,
  actor_id VARCHAR(64) NULL,
  action VARCHAR(64) NOT NULL,
  from_status VARCHAR(32) NULL,
  to_status VARCHAR(32) NULL,
  detail JSON NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_handoff_audits_handoff (handoff_id, id),
  CONSTRAINT fk_handoff_audits_task
    FOREIGN KEY (handoff_id) REFERENCES handoff_tasks (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人工接管审计';
