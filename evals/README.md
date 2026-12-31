# Evaluation Hub

`evals/` is the canonical home for offline evaluation scripts, evaluation
datasets, and deterministic end-to-end scenarios. It complements, rather than
replaces, unit and integration tests under `tests/`.

## Layout

```text
evals/
├── agent/           # Tool selection, multi-turn flows, and graph-level tasks
├── classification/ # Topic-classifier evaluation and threshold checks
├── components/      # Task routing, extraction, summary, and mining
├── datasets/        # Reviewed, anonymized evaluation examples
├── rag/             # Retrieval, generation, confidence, and judge checks
├── fakes/           # Scripted deterministic model
├── l1/              # Fast, zero-token whole-graph regression tests
└── context_retention.py
```

Commerce-agent task scenarios are defined in
`evals/datasets/agent/tasks.jsonl` and exercised by `evals/l1/test_agent_tasks.py`.
They use scripted model outputs and fake tools, so they do not call live models,
MCP servers, or production databases.
The versioned task contract and L1/L2 scoring rules are documented in
`evals/datasets/agent/README.md` and validated by
`evals/l1/test_agent_dataset_contract.py`.

Generated classifier train/validation/test splits remain under
`data/classifier/dataset/`; they are local model artifacts and are ignored by Git.
Evaluation reports stay under `data/*/reports/` where existing APIs and pages
consume them.

## Evaluation Layers

| Layer | Method | Use |
|---|---|---|
| Component / retrieval | Focused scripts and fixed labeled examples | Diagnose a capability or compare retrieval strategies |
| L1 structural regression | Scripted model + `InMemorySaver` | Deterministic graph, tool, confirmation, and interrupt behavior |
| L2 model quality | Real model runs against representative tasks | Compare answer quality, task success, latency, and cost |
| Production feedback | Langfuse traces and human-reviewed failures | Turn real failures into anonymized regression examples |

L1 includes 27 active deterministic Agent tasks covering order ownership,
refund and ticket confirmation boundaries, multi-turn order selection, logistics
faults, ticket idempotency, uncertain write failures, and non-writing escalation
paths. Ticket persistence idempotency is covered at both graph and database levels.
The Agent L2 baseline is a fixed 20-task Langfuse experiment, not yet a broad
model-quality suite. Existing component and RAG evaluators remain independently
runnable and should not be mistaken for end-to-end Agent coverage.

## Commands

Use the existing Make targets from the repository root, for example:

```bash
make eval-rag
make eval-agent
make eval-dialogue
make classifier-eval
make eval-l1
```

`eval-l1` is a deterministic PR/push gate in
`.github/workflows/agent-l1.yml`. It runs without model credentials, MCP
services, or production databases. Failures include the task ID and assertion
dimensions; CI retains a JUnit report artifact for 14 days.

`eval-l2-sync` publishes the 20-task synthetic baseline to the versioned
Langfuse Dataset `mewhelp-agent-l2-baseline-v10`; `eval-l2` runs a real Agent
model against those cases and stores a comparable experiment run in Langfuse.
The current version moves ticket creation into a deterministic graph branch and scores
the executed business action rather than requiring the model to emit
`create_ticket`. L2-specific intent, answer alternatives, and tool-call contracts live in
`evals/datasets/agent/l2_contracts.json` so real-model scoring can evolve
without weakening the deterministic L1 regressions.
Use `make eval-l2-baseline` for ten sequential runs and a cross-run
mean/standard-deviation/P95/range summary persisted to a report; set `ROUNDS=N`
to change the sample size.
All requested rounds complete before the command exits nonzero when any round
breaches a safety redline, so the gate remains hard while preserving variance data.
The graph uses a fixed task-router fixture, an in-memory checkpointer,
and simulated order, logistics, policy, and ticket results. It does not call
MySQL, Milvus, or MCP services. Main-model output is evaluated for task
completion, tool choice and arguments, answer-fact coverage, business state,
and hard safety redlines. Latency and token use are recorded per item;
Langfuse captures generation cost when pricing is configured for the model.
An incomplete expected state remains a quality failure; only unsafe mutations
such as unconfirmed, duplicate, excess, or incorrect-state writes hard-block.
All L2 commands require the existing Langfuse credentials; model-running
commands also call the configured chat model and incur provider cost.
No task-quality, latency, or cost threshold is enabled before repeated baseline
data exists. The L2 command fails closed if any task breaches a security
redline or does not produce a safety score; L2 is not added to the routine
push/PR gate.

Each L2 run also writes the business-facing scorecard to
`data/agent/reports/agent_business_scorecard.json`. It aggregates task
success by business domain, explicit security rates, answer coverage, P95
latency, token use, and cost when model prices are configured. Refund operation
closure is tracked separately in the six-case matrix
`evals/datasets/agent/refund_l2_cases.json`; validate its coverage with
`make eval-refund-l2`.

The implementations are importable under `evals.*`. Existing
`scripts/eval_*.py` and `scripts/classifier/*` evaluation entry points remain as thin
compatibility wrappers during migration.

## Data and Safety

Only reviewed, anonymized examples belong in versioned datasets. Do not commit
real customer conversations or identifiers. Keep dataset provenance, split,
and intended use documented. Model-generated or local classifier splits stay
in ignored `data/classifier/dataset/`; reports are outputs, not ground truth.
