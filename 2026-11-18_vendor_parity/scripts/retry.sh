#!/bin/bash
# Re-run a guarded stage until it exits 0 (token counts and answers persist, so each try resumes). Usage: retry.sh <cmd...>
for i in $(seq 1 12); do
  "$@" && exit 0
  echo "== try $i failed; retrying in 20s"; sleep 20
done
exit 1
