-- Remove retired schema after deploying code that uses refund_cases and
-- conversations.summary as the only refund and conversation-summary sources.
-- Demo seed/history rows in these tables are intentionally not migrated.
DROP TABLE IF EXISTS refund_appeals;
DROP TABLE IF EXISTS faq;
DROP TABLE IF EXISTS refund_records;
DROP TABLE IF EXISTS conversation_summaries;
