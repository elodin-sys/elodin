#!/usr/bin/env bash
# Kill agent-user processes orphaned for hours, which the pre-exit hook missed. Fails if it found any.
set -euo pipefail

min_age_hours="${STRAY_MIN_AGE_HOURS:-6}"

strays=()
while read -r pid ppid age comm; do
    # The agent itself is also a child of init.
    (( ppid == 1 && age >= min_age_hours * 3600 )) && [[ "$comm" != buildkite-agent ]] && strays+=("$pid")
done < <(ps -o pid=,ppid=,etimes=,comm= -u "$(id -u)")

if (( ${#strays[@]} == 0 )); then
    echo "No processes orphaned for over ${min_age_hours} hours"
    exit 0
fi

echo "Killing ${#strays[@]} process(es) orphaned for over ${min_age_hours} hours:"
ps -o pid,etime,args -p "$(IFS=,; echo "${strays[*]}")" | cut -c1-200
kill -TERM "${strays[@]}" 2>/dev/null || true
sleep 2
kill -KILL "${strays[@]}" 2>/dev/null || true
exit 1
