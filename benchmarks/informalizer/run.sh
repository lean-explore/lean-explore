#!/usr/bin/env bash
# Runs the informalization benchmark. See benchmarks/informalizer/README.md.
#
# Required:
#   DATABASE  lean_explore.db of data version 20260714_172516
#   QUERIES   lean-explore-bench queries (needed for search/full modes)
# Optional:
#   OPENROUTER_API_KEY_FILE  optional UTF-8 text file containing only the API key
#   RUN_MODE  generation (API comparison only), search (+ local search), or full
#             (+ paid judge and round trip); default full
#   MATHLIB   Mathlib checkout at the pinned commit with its cache, for the round trip
#   WORK      output directory (default benchmarks/informalizer/work)
#   CONFIRM   set to "yes" to send paid requests; without it the script stops
#             after the dry runs and the cost estimate
#   MODELS    generation models, from "deepseek terra" (default both)
#   EFFORTS   reasoning efforts (default "none", which turns reasoning off; "low",
#             "high" and so on set it; "default" sends no setting, and both models
#             then reason)
#   DEVICE    device for the embedding model (default: picked by sentence-transformers)
#   WORKERS   Lean servers for the round trip (default 4)
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
HERE=benchmarks/informalizer
PACKAGE=benchmarks.informalizer
WORK=${WORK:-$HERE/work}
DATABASE=${DATABASE:?set DATABASE to lean_explore.db of data version 20260714_172516}
RUN_MODE=${RUN_MODE:-full}
case "$RUN_MODE" in
  generation|search|full) ;;
  *) echo "Unknown RUN_MODE $RUN_MODE: use generation, search or full." >&2; exit 1 ;;
esac
if [[ "$RUN_MODE" != generation ]]; then
  : "${QUERIES:?set QUERIES to the lean-explore-bench queries directory}"
fi
[[ -f "$DATABASE" ]] || { echo "Database not found: $DATABASE" >&2; exit 1; }
FILES=$HERE/files.json
INPUTS=$WORK/inputs
RUNS=$WORK/runs
RESULTS=$WORK/results
DRY=$WORK/dry
PLANNER=$WORK/bin/lean-informal
PYTHON=${PYTHON:-python}
read -r -a MODEL_LIST <<< "${MODELS:-deepseek terra}"
read -r -a EFFORT_LIST <<< "${EFFORTS:-none}"

declare -A MODEL=([deepseek]=deepseek/deepseek-v4.1-flash [terra]=openai/gpt-6.1-terra)
# The Terra models on OpenRouter accept no temperature.
declare -A TEMPERATURE=([deepseek]=0.3 [terra]=none)
for model in "${MODEL_LIST[@]}"; do
  if [[ -z "${MODEL[$model]:-}" ]]; then
    echo "Unknown model $model: use deepseek or terra." >&2
    exit 1
  fi
done

# Labels have the form <model>-<effort>/<arm>, which the scorers pair up. The review
# sheet shows the runs of the first effort only.
RUN_FLAGS=()
REVIEW_FLAGS=()
for model in "${MODEL_LIST[@]}"; do
  for effort in "${EFFORT_LIST[@]}"; do
    for arm in current per-file; do
      RUN_FLAGS+=(--run "$model-$effort/$arm=$RUNS/$model-$effort/$arm")
      if [[ "$effort" == "${EFFORT_LIST[0]}" ]]; then
        REVIEW_FLAGS+=(--run "$model-$effort/$arm=$RUNS/$model-$effort/$arm")
      fi
    done
  done
done

echo "== Mode: $RUN_MODE; models: ${MODEL_LIST[*]}; efforts: ${EFFORT_LIST[*]}"
export CARGO_TARGET_DIR
CARGO_TARGET_DIR=$(realpath -m "${CARGO_TARGET_DIR:-src/lean_explore/parser/target}")
echo "== Building the planner"
mkdir -p "$WORK/bin"
(cd src/lean_explore/parser && cargo build --release -p lean-informal)
cp "$CARGO_TARGET_DIR/release/lean-informal" "$PLANNER"

echo "== Exporting the inputs"
if [[ ! -f "$INPUTS/manifest.json" ]]; then
  "$PYTHON" -m $PACKAGE.export_inputs --database "$DATABASE" --files "$FILES" --out "$INPUTS"
fi
mkdir -p "$RESULTS"
"$PLANNER" statements --sources "$INPUTS/sources" --targets "$INPUTS/targets.jsonl" \
  --out "$RESULTS/statements.jsonl"

if [[ "$RUN_MODE" != generation ]]; then
  "$PYTHON" -m $PACKAGE.preflight --inputs "$INPUTS" --queries "$QUERIES"
fi

echo "== Dry runs"
# Tokens are counted with the embedding model's tokenizer, which search downloads anyway.
DRY_FLAGS=(--dry-run --tokenizer Qwen/Qwen3-Embedding-0.6B)
"$PYTHON" -m $PACKAGE.arm_current --inputs "$INPUTS" --out "$DRY/current" "${DRY_FLAGS[@]}"
"$PYTHON" -m $PACKAGE.arm_per_file --inputs "$INPUTS" --out "$DRY/per-file" \
  --planner "$PLANNER" "${DRY_FLAGS[@]}"
STAGE_FLAGS=()
if [[ "$RUN_MODE" == full ]]; then
  "$PYTHON" -m $PACKAGE.judge --inputs "$INPUTS" --files "$FILES" \
    --statements "$RESULTS/statements.jsonl" "${RUN_FLAGS[@]}" --out "$DRY/judge" \
    "${DRY_FLAGS[@]}"
  "$PYTHON" -m $PACKAGE.round_trip --inputs "$INPUTS" --files "$FILES" \
    --statements "$RESULTS/statements.jsonl" "${RUN_FLAGS[@]}" --out "$DRY/round-trip" \
    "${DRY_FLAGS[@]}"
  STAGE_FLAGS=(--stage judge="$DRY/judge/estimate.json"
    --stage round-trip="$DRY/round-trip/estimate.json")
fi
MODEL_IDS=()
for model in "${MODEL_LIST[@]}"; do MODEL_IDS+=("${MODEL[$model]}"); done
"$PYTHON" -m $PACKAGE.estimate_cost --models "${MODEL_IDS[@]}" --efforts "${EFFORT_LIST[@]}" \
  --tokenizer Qwen/Qwen3-Embedding-0.6B \
  --generation current="$DRY/current/estimate.json" \
  --generation per-file="$DRY/per-file/estimate.json" \
  "${STAGE_FLAGS[@]}" --out "$DRY/cost.md"
cat "$DRY/cost.md"

if [[ "${CONFIRM:-}" != "yes" ]]; then
  echo "Dry runs done. Set CONFIRM=yes to send the requests priced above."
  exit 0
fi
if [[ -z "${OPENROUTER_API_KEY:-}" && -z "${OPENROUTER_API_KEY_FILE:-}" ]]; then
  echo "Set OPENROUTER_API_KEY or OPENROUTER_API_KEY_FILE." >&2
  exit 1
fi

echo "== Generation"
for model in "${MODEL_LIST[@]}"; do
  for effort in "${EFFORT_LIST[@]}"; do
    flags=(--model "${MODEL[$model]}" --temperature "${TEMPERATURE[$model]}")
    if [[ "$effort" != "default" ]]; then flags+=(--reasoning-effort "$effort"); fi
    out=$RUNS/$model-$effort
    "$PYTHON" -m $PACKAGE.arm_current --inputs "$INPUTS" --out "$out/current" "${flags[@]}"
    "$PYTHON" -m $PACKAGE.arm_per_file --inputs "$INPUTS" --out "$out/per-file" \
      --planner "$PLANNER" "${flags[@]}"
  done
done

echo "== Cost"
"$PYTHON" -m $PACKAGE.score_cost --inputs "$INPUTS" --files "$FILES" "${RUN_FLAGS[@]}" \
  --out "$RESULTS/cost"

if [[ "$RUN_MODE" == generation ]]; then
  echo "Done. Generation costs are in $RESULTS/cost/cost.md."
  exit 0
fi

echo "== Search"
"$PYTHON" -m $PACKAGE.score_search --database "$DATABASE" --inputs "$INPUTS" \
  --queries "$QUERIES" "${RUN_FLAGS[@]}" --out "$RESULTS/search" \
  ${DEVICE:+--device "$DEVICE"}

if [[ "$RUN_MODE" == search ]]; then
  echo "Done. Read $RESULTS/cost/cost.md and $RESULTS/search/search.md."
  exit 0
fi

echo "== Judge"
"$PYTHON" -m $PACKAGE.judge --inputs "$INPUTS" --files "$FILES" \
  --statements "$RESULTS/statements.jsonl" "${RUN_FLAGS[@]}" --out "$RESULTS/judge"

echo "== Review sheet"
"$PYTHON" -m $PACKAGE.review_sheet --inputs "$INPUTS" --files "$FILES" \
  --statements "$RESULTS/statements.jsonl" "${REVIEW_FLAGS[@]}" --out "$RESULTS/review"

echo "== Round trip"
round_trip=(--inputs "$INPUTS" --files "$FILES" --statements "$RESULTS/statements.jsonl"
  "${RUN_FLAGS[@]}" --out "$RESULTS/round-trip")
if [[ -n "${MATHLIB:-}" ]]; then
  "$PYTHON" -m $PACKAGE.round_trip "${round_trip[@]}" --mathlib "$MATHLIB" \
    --workers "${WORKERS:-4}"
else
  "$PYTHON" -m $PACKAGE.round_trip "${round_trip[@]}" --skip-lean
  echo "MATHLIB is not set: candidates written, Lean checks skipped."
fi

echo "Done. Fill in $RESULTS/review/grades.csv, then run:"
echo "  $PYTHON -m $PACKAGE.calibrate --review $RESULTS/review --judge $RESULTS/judge --out $RESULTS/calibration"
