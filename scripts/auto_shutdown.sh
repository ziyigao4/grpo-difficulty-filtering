#!/bin/bash
# Usage: bash scripts/auto_shutdown.sh <process-pattern> [deadline, e.g. "2026-11-28 06:00 UTC"]
# Stops the machine once no process matches <pattern>, or at the deadline, whichever comes first.
# Requires instance shutdown behaviour = "stop" (EC2 default) so the disk is kept.
PATTERN=${1:?pattern, e.g. eval_all.sh}
DEADLINE=$(date -d "${2:-+48 hours}" +%s)
while pgrep -f "$PATTERN" >/dev/null && [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 300; done
echo "$(date) auto-shutdown (pattern '$PATTERN' gone or deadline reached)" >> ~/auto_shutdown.log
sudo shutdown -h now
