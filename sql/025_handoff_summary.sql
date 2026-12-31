-- handoff summary metadata added after the initial human handoff schema
SET NAMES utf8mb4;

ALTER TABLE handoff_tasks
  ADD COLUMN summary_generation_id VARCHAR(64) NULL,
  ADD COLUMN summary_upto_message_id BIGINT UNSIGNED NULL,
  ADD COLUMN summary_model VARCHAR(128) NULL,
  ADD COLUMN summary_prompt_version VARCHAR(64) NULL,
  ADD COLUMN summary_error_code VARCHAR(64) NULL;
