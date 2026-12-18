#!/usr/bin/env bash
# Report the outcome of an index run. The run sets LEAN_EXPLORE_INDEX_STAGE (build, publish or rollback), LEAN_EXPLORE_INDEX_STATUS (success, held or failure) and LEAN_EXPLORE_INDEX_SUMMARY.
# The units' OnFailure= handler calls it with a unit name as its argument when a run ended without reporting, as after a kill.
# It runs with PATH, HOME, USER, LANG and TZ only; anything else it needs, such as a webhook address, belongs in this file or one it reads.
# Replace the body with a mail or chat call. It must finish within a minute and never prompt.
set -euo pipefail
if [[ -z "${LEAN_EXPLORE_INDEX_SUMMARY:-}" || "${LEAN_EXPLORE_INDEX_STAGE:-}" == *.service ]]; then
  # Called for a failed unit. With exit status 1 or 3 the run has reported itself.
  code="$(systemctl show --property=ExecMainStatus --value "${1:-}" 2>/dev/null || true)"
  if [[ "${code}" == "1" || "${code}" == "3" ]]; then exit 0; fi
fi
stage="${LEAN_EXPLORE_INDEX_STAGE:-${1:-unit}}"
status="${LEAN_EXPLORE_INDEX_STATUS:-failure}"
summary="${LEAN_EXPLORE_INDEX_SUMMARY:-the unit failed; see its journal}"
logger --tag lean-explore-index "${stage} ${status}: ${summary}"
