# MemTrace

MemTrace probes how memory systems retain, update, and retrieve the same
knowledge points across multiple time windows of long conversations.

This anonymized release is flattened to the current benchmark state: it ships
the benchmark index, per-user sessions, and runnable evaluation code. Generated
results, figures/tables, historical patch files, old benchmark snapshots, local
logs, private configs, paper drafts, and large intermediate artifacts are
intentionally excluded.

## Contents

```text
MemTrace/
├── memtrace_data/
│   ├── memtrace_index.json          # current benchmark index
│   └── user_XX_sessions.json        # per-user sessions, users 00-19
├── prepare_all_users.py
├── generate_questions.py
├── validate_benchmark_design.py
├── run_probes_universal.py
├── score_probes.py
├── visualize_perspective.py
├── generate_qtype_tables.py
├── plot_retention_curves.py
├── run_phased.sh
├── run_all.sh
└── requirements.txt
```

## Benchmark Summary

| Item | Count |
|---|---:|
| Users | 20 |
| Knowledge points | 835 |
| Base probes | 5,677 |
| Question rows | 15,422 |
| Windows per user | 8 |

Main reporting splits generated results by `current`, `historical`, and
`trajectory`. Generated outputs such as `results/`, `figures/`, and
`analysis_results/` are not committed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set only the API keys needed for the systems you run:

```bash
export OPENAI_API_KEY=<your-openai-api-key>
export GOOGLE_API_KEY=<your-google-api-key>
export QWEN_API_KEY=<your-qwen-api-key>
export MIRIX_API_KEY=<your-mirix-api-key>
```

You may also place these variables in a local `.env` file. Do not commit `.env`.

## Quick Start

Validate the benchmark:

```bash
python validate_benchmark_design.py \
  --index memtrace_data/memtrace_index.json \
  --sessions-dir memtrace_data/
```

The anonymized release should validate as `Readiness: ready`. The validator may
also report dynamic coverage notes for KPs whose updates occur in or before the
earliest reportable window; those rows are valid for state-retention evaluation
but should not be interpreted as immediate pre/post transition probes.

Run one system on one user:

```bash
python run_probes_universal.py \
  --index memtrace_data/memtrace_index.json \
  --system bm25 \
  --sessions-dir memtrace_data/ \
  --output-dir results/bm25/ \
  --users 0
```

Score generated responses:

```bash
python score_probes.py --results-dir results/bm25/ --workers 4
```

After running and scoring systems, regenerate report tables and figures:

```bash
python visualize_perspective.py \
  --results-dir results/ \
  --output-dir figures/

python generate_qtype_tables.py \
  --results-dir results/ \
  --output-dir figures/

python plot_retention_curves.py \
  --results-dir results/ \
  --index memtrace_data/memtrace_index.json \
  --output-dir figures/curves/
```

Batch execution wrappers are also provided:

```bash
bash run_phased.sh smoke bm25
bash run_phased.sh run --group rag
bash run_phased.sh score
```

If you want automatic conda activation, set `CONDA_BASE` and optionally
`MEMTRACE_CONDA_ENV` before invoking the shell wrappers.

## Supported Systems

MemTrace includes adapters for long-context models, RAG baselines, external
memory systems, and agentic memory systems. Adapter names are registered in
`SYSTEM_CONFIGS` in `run_probes_universal.py`.

Common adapter names:

```text
gpt5nano, gemini, qwen35,
bm25, denseemb, qwen3emb, hipporag,
mem0, simplemem, remem, amem,
mirix, memt
```

Some systems require local services, external packages, or vendor credentials.
The runners skip unavailable systems during batch execution.

## Adding A System

Implement a `BaseSystemAdapter` in `run_probes_universal.py` and register it in
`SYSTEM_CONFIGS`:

```python
class MySystemAdapter(BaseSystemAdapter):
    def name(self) -> str:
        return "my_system"

    def ingest(self, sessions: list[dict], up_to_session: int):
        ...

    def probe(self, question: str) -> str:
        ...

    def reset(self):
        ...
```

## Excluded From This Release

- `.env`, `.env.*`, IDE settings, and assistant-local settings
- machine-specific launch/recovery scripts
- generated `results/`, figures/tables, analysis outputs, logs, runtime directories,
  embedding caches, vector stores, and raw trajectories
- paper source/PDF files
- internal audits, reviewer-calibration notes, and draft strategy documents
