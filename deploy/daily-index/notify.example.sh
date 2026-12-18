#!/usr/bin/env bash
# Report the outcome of an index run. The run sets LEAN_EXPLORE_INDEX_STAGE (build or publish), LEAN_EXPLORE_INDEX_STATUS (success or failure) and LEAN_EXPLORE_INDEX_SUMMARY.
# Replace the body with a mail or chat call. It must finish within a minute and never prompt.
set -euo pipefail
logger --tag lean-explore-index "${LEAN_EXPLORE_INDEX_STAGE} ${LEAN_EXPLORE_INDEX_STATUS}: ${LEAN_EXPLORE_INDEX_SUMMARY}"
