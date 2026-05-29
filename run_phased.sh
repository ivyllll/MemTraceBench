#!/usr/bin/env bash
#
# MemTrace — Phased Execution Strategy
#
# Three phases:
#   Phase 0: Smoke test — 1 user on each system (validate adapters)
#   Phase 1: Core 12 — all 20 users on validated systems
#   Phase 2: Score   — run scoring on completed results
#
# Usage:
#   bash run_phased.sh smoke                     # Phase 0: quick validation
#   bash run_phased.sh smoke gemini mem0 amem    # Smoke test specific systems
#   bash run_phased.sh run                       # Phase 1: full run
#   bash run_phased.sh run --group longcontext   # Run one paradigm group
#   bash run_phased.sh run --group rag
#   bash run_phased.sh run --group extmem
#   bash run_phased.sh run --group agentic
#   bash run_phased.sh score                     # Phase 2: score all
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

# Alias: accept GEMINI_API_KEY as GOOGLE_API_KEY
export GOOGLE_API_KEY="${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}"

INDEX="memtrace_data/memtrace_index.json"
SESSIONS_DIR="memtrace_data"
OUTPUT_BASE="results"
LOG_DIR="logs"
ALL_USERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19"
SMOKE_USER="0"

# ── System groups (by paradigm) ──
# Ordered by cost: cheapest first within each group
GROUP_LONGCONTEXT="gpt5nano gemini qwen35"
GROUP_RAG="bm25 qwen3emb hipporag"
GROUP_EXTMEM="mem0 simplemem remem amem"
GROUP_AGENTIC="mirixproxy mirix memt"
# denseemb is an extra baseline, include in RAG group
GROUP_EXTRA="denseemb"

ALL_SYSTEMS="$GROUP_LONGCONTEXT $GROUP_RAG $GROUP_EXTMEM $GROUP_AGENTIC $GROUP_EXTRA"

# ── Helpers ──
timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

check_service() {
    local system="$1"
    case "$system" in
        gemini)
            [[ -n "${GOOGLE_API_KEY:-}" ]] || { echo "  SKIP $system: GOOGLE_API_KEY not set"; return 1; }
            ;;
        gpt5nano|bm25|mem0|denseemb|simplemem|mirixproxy|hipporag|remem|amem)
            [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "  SKIP $system: OPENAI_API_KEY not set"; return 1; }
            ;;
        qwen35)
            [[ -n "${QWEN_API_KEY:-}" ]] || { echo "  SKIP $system: QWEN_API_KEY not set"; return 1; }
            curl -s --max-time 3 http://localhost:8000/health >/dev/null 2>&1 || { echo "  SKIP $system: vLLM not running"; return 1; }
            ;;
        qwen3emb)
            curl -s --max-time 3 http://localhost:8000/health >/dev/null 2>&1 || { echo "  SKIP $system: embedding service not running"; return 1; }
            ;;
        mirix)
            [[ -n "${MIRIX_API_KEY:-}" ]] || { echo "  SKIP $system: MIRIX_API_KEY not set"; return 1; }
            [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "  SKIP $system: OPENAI_API_KEY not set"; return 1; }
            ;;
        memt)
            [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "  SKIP $system: OPENAI_API_KEY not set"; return 1; }
            # Try v2 API first (chromadb>=1.0), fallback to v1
            { curl -s --max-time 3 "http://${MEMTRACE_MEMT_CHROMA_HOST:-localhost}:${MEMTRACE_MEMT_CHROMA_PORT:-8070}/api/v2/heartbeat" >/dev/null 2>&1 \
              || curl -s --max-time 3 "http://${MEMTRACE_MEMT_CHROMA_HOST:-localhost}:${MEMTRACE_MEMT_CHROMA_PORT:-8070}/api/v1/heartbeat" >/dev/null 2>&1; } \
                || { echo "  SKIP $system: ChromaDB not running (port ${MEMTRACE_MEMT_CHROMA_PORT:-8070})"; return 1; }
            ;;
    esac
    return 0
}

run_system() {
    local system="$1"
    local users="$2"
    local phase="$3"

    local output_dir="$OUTPUT_BASE/$system"
    local log_file="$LOG_DIR/${system}_${phase}_$(date +%Y%m%d_%H%M%S).log"

    echo "[$system] Output: $output_dir/ | Log: $log_file"
    echo "[$system] Users: $users | Started: $(timestamp)"

    mkdir -p "$output_dir" "$LOG_DIR"

    if python run_probes_universal.py \
        --index "$INDEX" \
        --system "$system" \
        --sessions-dir "$SESSIONS_DIR" \
        --output-dir "$output_dir" \
        --users "$users" 2>&1 | tee "$log_file"; then
        echo "[$system] DONE at $(timestamp)"
        return 0
    else
        echo "[$system] FAILED at $(timestamp) — check $log_file"
        return 1
    fi
}

validate_smoke() {
    local system="$1"
    local result_file="$OUTPUT_BASE/$system/${system}_user_00.json"

    if [[ ! -f "$result_file" ]]; then
        echo "  FAIL: $result_file not found"
        return 1
    fi

    # Check: has probes, no excessive errors
    local total errors
    total=$(python -c "
import json
with open('$result_file') as f:
    d = json.load(f)
print(len(d.get('probes', [])))
" 2>/dev/null || echo "0")

    errors=$(python -c "
import json
with open('$result_file') as f:
    d = json.load(f)
errs = [p for p in d.get('probes', []) if str(p.get('response','')).startswith('[ERROR:')]
print(len(errs))
" 2>/dev/null || echo "$total")

    if [[ "$total" -eq 0 ]]; then
        echo "  FAIL: 0 probes generated"
        return 1
    fi

    local error_rate
    error_rate=$(python -c "print(f'{$errors/$total*100:.1f}')" 2>/dev/null || echo "100")
    echo "  Result: $total probes, $errors errors ($error_rate%)"

    if (( errors * 100 / total > 20 )); then
        echo "  WARN: error rate >20% — investigate before full run"
        return 1
    fi

    echo "  PASS"
    return 0
}

# ── Phase: Smoke Test ──
do_smoke() {
    local systems="${*:-$ALL_SYSTEMS}"
    echo "============================================================"
    echo "PHASE 0: Smoke Test (user $SMOKE_USER only)"
    echo "============================================================"
    echo ""

    local passed="" failed="" skipped=""

    for system in $systems; do
        echo "──────────────────────────────────────────────────────────────"
        echo "[$system] Smoke test..."
        if ! check_service "$system"; then
            skipped="$skipped $system"
            continue
        fi

        if run_system "$system" "$SMOKE_USER" "smoke"; then
            if validate_smoke "$system"; then
                passed="$passed $system"
            else
                failed="$failed $system"
            fi
        else
            failed="$failed $system"
        fi
        echo ""
    done

    echo ""
    echo "============================================================"
    echo "SMOKE TEST RESULTS"
    echo "============================================================"
    [[ -n "$passed" ]]  && echo "  PASSED: $passed"
    [[ -n "$failed" ]]  && echo "  FAILED: $failed"
    [[ -n "$skipped" ]] && echo "  SKIPPED:$skipped"
    echo ""
    echo "Systems that passed smoke test are safe for full run."
    echo "Next: bash run_phased.sh run"
    echo "============================================================"
}

# ── Phase: Full Run ──
do_run() {
    local group=""
    local systems=""

    # Parse args
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --group)
                group="$2"
                shift 2
                ;;
            *)
                systems="$systems $1"
                shift
                ;;
        esac
    done

    # Resolve group to systems
    if [[ -n "$group" && -z "$systems" ]]; then
        case "$group" in
            longcontext) systems="$GROUP_LONGCONTEXT" ;;
            rag)         systems="$GROUP_RAG $GROUP_EXTRA" ;;
            extmem)      systems="$GROUP_EXTMEM" ;;
            agentic)     systems="$GROUP_AGENTIC" ;;
            *)           echo "Unknown group: $group"; exit 1 ;;
        esac
    fi

    if [[ -z "$systems" ]]; then
        systems="$ALL_SYSTEMS"
    fi

    echo "============================================================"
    echo "PHASE 1: Full Run (20 users)"
    echo "Systems: $systems"
    echo "============================================================"
    echo ""

    local succeeded="" failed="" skipped=""

    for system in $systems; do
        echo "──────────────────────────────────────────────────────────────"
        if ! check_service "$system"; then
            skipped="$skipped $system"
            continue
        fi

        # Warn if smoke test hasn't been run
        local smoke_result="$OUTPUT_BASE/$system/${system}_user_00.json"
        if [[ ! -f "$smoke_result" ]]; then
            echo "  WARN: No smoke test result for $system — running anyway"
        fi

        if run_system "$system" "$ALL_USERS" "full"; then
            succeeded="$succeeded $system"
        else
            failed="$failed $system"
        fi
        echo ""
    done

    echo ""
    echo "============================================================"
    echo "FULL RUN SUMMARY"
    echo "============================================================"
    [[ -n "$succeeded" ]] && echo "  SUCCEEDED:$succeeded"
    [[ -n "$failed" ]]    && echo "  FAILED:   $failed"
    [[ -n "$skipped" ]]   && echo "  SKIPPED:  $skipped"
    echo ""
    echo "Next: bash run_phased.sh score"
    echo "============================================================"
}

# ── Phase: Score ──
do_score() {
    echo "============================================================"
    echo "PHASE 2: Scoring"
    echo "============================================================"

    for system_dir in "$OUTPUT_BASE"/*/; do
        local system_name
        system_name=$(basename "$system_dir")
        local n_files
        n_files=$(ls "$system_dir"/*.json 2>/dev/null | wc -l)

        if [[ "$n_files" -eq 0 ]]; then
            echo "  SKIP $system_name: no result files"
            continue
        fi

        echo "  Scoring $system_name ($n_files files)..."
        python score_probes.py \
            --results-dir "$system_dir" \
            --output "$OUTPUT_BASE/scores_${system_name}.json" \
            --workers 4 2>&1 | tail -3
    done
}

# ── Entry point ──
case "${1:-help}" in
    smoke)
        shift
        do_smoke "$@"
        ;;
    run)
        shift
        do_run "$@"
        ;;
    score)
        do_score
        ;;
    *)
        echo "Usage:"
        echo "  bash run_phased.sh smoke [system ...]     Phase 0: validate adapters on user 0"
        echo "  bash run_phased.sh run [--group GROUP]    Phase 1: full 20-user run"
        echo "  bash run_phased.sh run system1 system2    Phase 1: specific systems"
        echo "  bash run_phased.sh score                  Phase 2: score all results"
        echo ""
        echo "Groups: longcontext, rag, extmem, agentic"
        ;;
esac
