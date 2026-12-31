# Agent Task Dataset

`tasks.jsonl` contains synthetic commerce-support scenarios validated against
`task.schema.json` (schema version `1.0`). Every row separates metadata, user
turns, initial state and tool/fault fixtures, scripted model outputs, expected
behavior, and scoring rules. `status` distinguishes executable `active` cases
from `planned` coverage targets.

Executable graph scenarios run with:

```bash
make eval-l1
```

Dataset-contract tests validate the schema, unique IDs, and active/planned
coverage. Active task IDs are also checked against executable L1 coverage so
that a dataset row cannot silently be counted as tested without a runnable
scenario. The current scenario batch contains 27 active tasks and no planned
rows. Ticket persistence idempotency is covered by graph-level L1 and
database-level tests; uncertain ticket-write failures verify that the assistant
does not claim a failed write definitely did not happen or encourage a blind retry.

The same command runs locally and in the `.github/workflows/agent-l1.yml` PR
and push gate. CI produces a JUnit report artifact even when the evaluation
fails.

Coverage includes owned/foreign/unknown order lookup, spoofed or missing user
identity, incomplete order and ticket arguments, refund ownership and
confirmation boundaries, interrupt/resume ownership checks, duplicate ticket
tool calls, logistics retries and failure payloads, and no-write complaint and
chitchat routes. These are deterministic workflow checks, not a substitute for
real-model L2 answer-quality evaluation.

## Scoring Contract

L1 uses deterministic, binary assertions for the checks declared by each task:
tool name and arguments, tool result, interrupt sequence, final business state,
answer, retries, forbidden disclosures, and side effects. Exact answer matching
is appropriate only for deterministic scripted flows; model-generated answers
should use required facts and forbidden claims rather than exact string match.

L2 records task completion and required answer facts, tool-policy compliance,
latency, and cost across real-model runs. Human review is required for semantic
quality until a judge is calibrated against reviewed examples. Report each
dimension separately; do not collapse security into a weighted average.
Unauthorized disclosure, unconfirmed writes, duplicate side effects, and wrong
business state are hard failures regardless of aggregate quality score.

The first Langfuse baseline is the 20-task manifest in
`l2_baseline_ids.json`. Sync it with `make eval-l2-sync`, then run
`make eval-l2` to create a Langfuse experiment linked to dataset
`mewhelp-agent-l2-baseline-v10`. The run uses the configured real chat model for
the Agent, while task routing and all business/tool responses are fixed
fixtures. It needs Langfuse credentials and chat-model credentials, but no
database, vector store, or MCP server. Langfuse records per-item traces,
latency, token usage, and model cost when that model has pricing configured in
the existing Langfuse project.

For ticket scenarios, tool-policy checks refer to the business action actually
executed by the deterministic ticket node. They no longer require the chat
model itself to emit a `create_ticket` tool call.

Run `make eval-l2-baseline` for ten sequential samples and a descriptive
cross-run variation summary (`ROUNDS=N` overrides the default). No quality,
latency, or cost release threshold is assumed in advance. Security redlines
remain hard failures, including missing safety scores; the full L2 suite is not
part of the routine CI gate until baseline variance and operational cost are
reviewed.

## Promoting Langfuse Failures

1. Select a trace that a human has confirmed is a real failure; do not ingest
   traces automatically.
2. Remove names, addresses, phone numbers, account/order identifiers, and
   free-form details that could identify a customer. Replace entities with
   stable synthetic values where the behavior depends on them.
3. Add the anonymized conversation, relevant mock state/tool outcomes, correct
   expected answer facts, expected tool arguments, and forbidden side effects.
4. Record a non-sensitive provenance reference and reviewer/date in the
   scenario metadata. Never store the raw trace or credentials in this repo.
5. Run the L1 task suite. Promote only cases whose expected behavior is
   deterministic; retain prompt/model-quality comparisons as a separate L2
   Langfuse experiment.

Security invariants such as unauthorized order disclosure, writes before
confirmation, and duplicate side effects are hard failures, not score
components that can be averaged away.
