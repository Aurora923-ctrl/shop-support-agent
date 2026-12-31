-- Retire optional refund image analysis and case-material assistant.
-- Apply once to existing databases after 023_refund_evidence_analysis.sql.
DROP TABLE IF EXISTS refund_materials;

ALTER TABLE refund_evidence
  DROP COLUMN analysis_result,
  DROP COLUMN analysis_model,
  DROP COLUMN analysis_prompt_version,
  DROP COLUMN analyzed_at;
