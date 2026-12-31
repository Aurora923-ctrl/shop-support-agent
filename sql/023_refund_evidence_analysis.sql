-- Apply after 022_refund_case.sql. Optional VLM observations are stored on the existing evidence row.
ALTER TABLE refund_evidence
  ADD COLUMN analysis_result JSON NULL,
  ADD COLUMN analysis_model VARCHAR(128) NULL,
  ADD COLUMN analysis_prompt_version VARCHAR(64) NULL,
  ADD COLUMN analyzed_at DATETIME NULL;
