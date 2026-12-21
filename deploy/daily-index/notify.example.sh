#!/usr/bin/env bash
# Report the outcome of an index run. The run sets LEAN_EXPLORE_INDEX_STAGE (build, publish or rollback), LEAN_EXPLORE_INDEX_STATUS (success, degraded, held or failure) and LEAN_EXPLORE_INDEX_SUMMARY.
# The units' OnFailure= handler calls it with a unit name as its argument when a unit failed. It stays silent when the run has reported itself, and when it told of the same exit status of that unit in the last 20 hours.
# It runs with PATH, HOME, USER, LANG and TZ only; anything else it needs, such as a webhook address, belongs in this file or one it reads.
# Replace the "logger" line with a mail or chat call. It must finish within a minute, never prompt, and fail when nothing was sent: the run then ends with a status that makes the handler speak.
set -euo pipefail

unit="${1:-}"
stamp="${STATE_DIRECTORY:-/var/lib/lean-explore-index}/${unit}.told"
if [[ -n "${unit}" ]]; then
  # "1" is an exit, as opposed to a signal; statuses 3 and 5 mean that the run told a person.
  outcome="$(systemctl show --property=ExecMainCode --value "${unit}" 2>/dev/null || true) $(systemctl show --property=ExecMainStatus --value "${unit}" 2>/dev/null || true)"
  if [[ "${outcome}" == "1 3" || "${outcome}" == "1 5" ]]; then exit 0; fi
  if [[ -n "$(find "${stamp}" -mmin -1200 2>/dev/null)" && "$(cat "${stamp}")" == "${outcome}" ]]; then exit 0; fi
fi

stage="${LEAN_EXPLORE_INDEX_STAGE:-${unit:-unit}}"
status="${LEAN_EXPLORE_INDEX_STATUS:-failure}"
summary="${LEAN_EXPLORE_INDEX_SUMMARY:-the unit failed; see its journal}"
logger --tag lean-explore-index "${stage} ${status}: ${summary}"

if [[ -n "${unit}" ]]; then echo "${outcome}" > "${stamp}"; fi
