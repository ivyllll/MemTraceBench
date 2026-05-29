#!/usr/bin/env bash
#
# MemTrace — Full Batch Runner
# Run all implemented systems × 20 users with cleaned data
#
# Usage:
#   bash run_all.sh                    # Run all systems
#   bash run_all.sh gemini gpt5nano    # Run specific systems only
#   bash run_all.sh --dry-run          # Show what would run without executing
#
# Prerequisites:
#   - Set required env vars (OPENAI_API_KEY, GOOGLE_API_KEY, etc.)
#   - For qwen35:   start a compatible local vLLM service
#   - For qwen3emb: start a compatible local embedding service
#   - For mirix:    set MIRIX_API_KEY and MIRIX_API_URL
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Activate conda environment if CONDA_BASE is provided.
CONDA_BASE="${CONDA_BASE:-}"
if [[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${MEMTRACE_CONDA_ENV:-memtrace}"
fi

# Load environment variables (API keys etc.)
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}"

# ── Config ──
INDEX="memtrace_data/memtrace_index.json"
SESSIONS_DIR="memtrace_data"
OUTPUT_BASE="results"
LOG_DIR="logs"
USERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19"

# ── All implemented systems grouped by paradigm (14 total) ──
# A. Long-Context (3)
LONGCONTEXT_SYSTEMS="gemini gpt5nano qwen35"
# B. RAG (3)
RAG_SYSTEMS="bm25 qwen3emb hipporag"
# C. External Memory (5)
EXTMEM_SYSTEMS="mem0 simplemem remem amem"
# D. Agentic (3)
AGENTIC_SYSTEMS="mirix mirixproxy memt"
# E. Extra baselines
EXTRA_SYSTEMS="denseemb"

ALL_SYSTEMS="$LONGCONTEXT_SYSTEMS $RAG_SYSTEMS $EXTMEM_SYSTEMS $AGENTIC_SYSTEMS $EXTRA_SYSTEMS"

# ── Parse args ──
DRY_RUN=false
SELECTED_SYSTEMS=""

for arg in "$@"; do
    if [[ "$arg" == "--dry-run" ]]; then
        DRY_RUN=true
    else
        SELECTED_SYSTEMS="$SELECTED_SYSTEMS $arg"
    fi
done

if [[ -z "$SELECTED_SYSTEMS" ]]; then
    SELECTED_SYSTEMS="$ALL_SYSTEMS"
fi

# ── Service dependency check ──
check_service() {
    local system="$1"
    case "$system" in
        gemini)
            if [[ -z "${GOOGLE_API_KEY:-}" ]]; then
                echo "  SKIP $system: GOOGLE_API_KEY not set"
                return 1
            fi
            ;;
        gpt5nano|bm25|mem0|denseemb|simplemem|mirixproxy|hipporag|remem|amem)
            if [[ -z "${OPENAI_API_KEY:-}" ]]; then
                echo "  SKIP $system: OPENAI_API_KEY not set"
                return 1
            fi
            ;;
        qwen35)
            if [[ -z "${QWEN_API_KEY:-}" ]]; then
                echo "  SKIP $system: QWEN_API_KEY not set"
                return 1
            fi
            # Check vLLM service
            if ! curl -s --max-time 3 http://localhost:8000/health >/dev/null 2>&1; then
                echo "  SKIP $system: vLLM service not running (localhost:8000)"
                return 1
            fi
            ;;
        qwen3emb)
            # Check embedding service
            if ! curl -s --max-time 3 http://localhost:8000/health >/dev/null 2>&1; then
                echo "  SKIP $system: Qwen3 embedding service not running (localhost:8000)"
                return 1
            fi
            ;;
        mirix)
            if [[ -z "${MIRIX_API_KEY:-}" ]]; then
                echo "  SKIP $system: MIRIX_API_KEY not set"
                return 1
            fi
            if [[ -z "${OPENAI_API_KEY:-}" ]]; then
                echo "  SKIP $system: OPENAI_API_KEY not set"
                return 1
            fi
            ;;
        memt)
            if [[ -z "${OPENAI_API_KEY:-}" ]]; then
                echo "  SKIP $system: OPENAI_API_KEY not set"
                return 1
            fi
            # Check ChromaDB server
            if ! curl -s --max-time 3 http://${MEMTRACE_MEMT_CHROMA_HOST:-localhost}:${MEMTRACE_MEMT_CHROMA_PORT:-8070}/api/v1/heartbeat >/dev/null 2>&1; then
                echo "  SKIP $system: ChromaDB server not running (port ${MEMTRACE_MEMT_CHROMA_PORT:-8070})"
                return 1
            fi
            ;;
    esac
    return 0
}

# ── Main ──
echo "============================================================"
echo "MemTrace — Full Batch Probe Runner"
echo "============================================================"
echo "Index:      $INDEX"
echo "Sessions:   $SESSIONS_DIR"
echo "Output:     $OUTPUT_BASE/<system>/"
echo "Users:      $USERS"
echo "Systems:    $SELECTED_SYSTEMS"
echo "Dry run:    $DRY_RUN"
echo "============================================================"
echo ""

mkdir -p "$LOG_DIR"

SKIPPED=""
SUCCEEDED=""
FAILED=""

for system in $SELECTED_SYSTEMS; do
    echo "──────────────────────────────────────────────────────────────"
    echo "[$system] Checking prerequisites..."

    if ! check_service "$system"; then
        SKIPPED="$SKIPPED $system"
        continue
    fi

    OUTPUT_DIR="$OUTPUT_BASE/$system"
    LOG_FILE="$LOG_DIR/${system}_$(date +%Y%m%d_%H%M%S).log"

    echo "[$system] Output: $OUTPUT_DIR/"
    echo "[$system] Log:    $LOG_FILE"

    CMD="python run_probes_universal.py \
        --index $INDEX \
        --system $system \
        --sessions-dir $SESSIONS_DIR \
        --output-dir $OUTPUT_DIR \
        --users $USERS"

    if $DRY_RUN; then
        echo "[$system] DRY RUN: $CMD"
        echo ""
        continue
    fi

    echo "[$system] Starting at $(date '+%Y-%m-%d %H:%M:%S')..."
    if $CMD 2>&1 | tee "$LOG_FILE"; then
        echo "[$system] DONE at $(date '+%Y-%m-%d %H:%M:%S')"
        SUCCEEDED="$SUCCEEDED $system"
    else
        echo "[$system] FAILED at $(date '+%Y-%m-%d %H:%M:%S') — see $LOG_FILE"
        FAILED="$FAILED $system"
    fi
    echo ""
done

# ── Summary ──
echo ""
echo "============================================================"
echo "BATCH RUN SUMMARY"
echo "============================================================"
if [[ -n "$SUCCEEDED" ]]; then
    echo "  SUCCEEDED:$SUCCEEDED"
fi
if [[ -n "$SKIPPED" ]]; then
    echo "  SKIPPED:  $SKIPPED"
fi
if [[ -n "$FAILED" ]]; then
    echo "  FAILED:   $FAILED"
fi
echo ""
echo "Results in: $OUTPUT_BASE/"
echo "Next step:  python score_probes.py --results-dir $OUTPUT_BASE/<system>/ --workers 4"
echo "============================================================"
