#!/usr/bin/env bash
# Follow a job's log in a new tab of the front Terminal window (macOS), so a person can watch it live.
#
#   scripts/watch-log.sh NAME          the pod's trainer/logs/NAME.log, over SSH ($POD, as in pod.sh)
#   scripts/watch-log.sh --local PATH  a log file on this Mac
#
# scripts/pod.sh start calls this for every job it starts; WATCH=0 turns that off. Opening a tab
# needs Terminal to be allowed to control System Events (System Settings > Privacy & Security >
# Accessibility); without it the log opens in a new window instead.
set -euo pipefail
cd "$(dirname "$0")/.."

[ "$(uname)" = Darwin ] || exit 0
if [ "${1:-}" = "--local" ]; then
  command="tail -n 50 -F $(printf %q "$(cd "$(dirname "$2")" && pwd)/$(basename "$2")")"
  title="$(basename "$2")"
else
  name="${1:?usage: scripts/watch-log.sh NAME | --local PATH}"
  read -r -a TARGET <<<"${POD:?set POD to the SSH address of the pod, as for scripts/pod.sh}"
  # Retry while the log file doesn't exist yet or the connection drops; -F follows it once it appears.
  command="while true; do ssh -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new ${TARGET[*]} 'tail -n 50 -F /workspace/scratch/trainer/logs/$name.log'; echo '[disconnected, retrying in 5 s]'; sleep 5; done"
  title="$name"
fi
command="printf '\\\\e]1;%s\\\\a' $(printf %q "$title"); clear; $command"

escaped=${command//\\/\\\\}
escaped=${escaped//\"/\\\"}
osascript >/dev/null <<EOF
tell application "Terminal"
  activate
  if (count of windows) is 0 then
    do script "$escaped"
  else
    try
      tell application "System Events" to keystroke "t" using command down
      delay 0.4
      do script "$escaped" in front window
    on error
      do script "$escaped"
    end try
  end if
end tell
EOF
echo "watching $title in Terminal"
