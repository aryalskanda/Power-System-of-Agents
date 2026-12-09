#!/usr/bin/env bash
# One cycle of the unattended free Gemini run. Called over and over by
# autorun_loop.sh, which launchd keeps alive from login to logout
# (~/Library/LaunchAgents/com.power-agents.autorun.plist).
#
# Every case ends in "try again later", never in "give up":
#   * finished runs in results/runs.jsonl are skipped, so it always resumes;
#   * API unavailable (network, overload): nothing is recorded, retry in 10 min;
#   * free daily quota used up: wait until it resets (midnight Pacific time);
#   * bad/expired key or removed model, missing key, or no progress for many
#     cycles: a pop-up with a sound asks for help (at most every 6 h per problem),
#     and it keeps retrying, so fixing the problem is enough to continue;
#   * when everything is finished: runs analyze.py, writes results/DONE and says so.
# While a cycle is working the Mac is kept from idle sleep (closing the lid still
# sleeps it; everything pauses and continues on wake).
#
# Key:      security add-generic-password -U -a "$USER" -s power-agents-gemini -w 'KEY'
# Progress: tail -f experiments/results/autorun.log
cd "$(dirname "$0")/.." || exit 1
R=experiments/results
mkdir -p "$R"
LOG="$R/autorun.log"
LOCK="$R/.autorun.lock"
PY=.venv/bin/python
now() { date +%s; }
log() { echo "=== $(date '+%F %T') $*" >> "$LOG"; }

# alert KIND MESSAGE: pop-up + sound, at most once per 6 h per KIND; never blocks.
alert() {
  local kind=$1 msg=$2 f="$R/.alerted_$1"
  if [ -f "$f" ] && [ $(( $(now) - $(cat "$f") )) -lt 21600 ]; then return; fi
  now > "$f"
  log "ALERT ($kind): $msg"
  (
    afplay /System/Library/Sounds/Sosumi.aiff 2>/dev/null
    choice=$(osascript -e 'on run argv' \
      -e 'display alert "Power-System-of-Agents benchmark" message (item 1 of argv) buttons {"Open log", "Retry now", "OK"} default button "OK" giving up after 86400' \
      -e 'return button returned of result' -e 'end run' "$msg" 2>/dev/null)
    case "$choice" in
      *"Retry now"*) rm -f "$R/.cooldown" "$f" ;;
      *"Open log"*) open -a TextEdit "$LOG" ;;
    esac
  ) &
}

[ -f "$R/DONE" ] && exit 0
if [ -f "$R/.cooldown" ] && [ "$(now)" -lt "$(cat "$R/.cooldown")" ]; then exit 0; fi

if ! mkdir "$LOCK" 2>/dev/null; then
  pid=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then exit 0; fi  # already running
  rm -rf "$LOCK"; mkdir "$LOCK" 2>/dev/null || exit 0                # stale lock
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

GEMINI_API_KEY=$(security find-generic-password -s power-agents-gemini -w 2>/dev/null)
if [ -z "$GEMINI_API_KEY" ]; then
  alert key "No Gemini API key found in the Keychain. In Terminal run:
security add-generic-password -U -a \"\$USER\" -s power-agents-gemini -w 'YOUR_KEY'
It will continue on its own within a few minutes."
  echo $(( $(now) + 600 )) > "$R/.cooldown"
  exit 0
fi
export GEMINI_API_KEY PYTHONUNBUFFERED=1

ARGS=(--provider gemini --model gemini-3.5-flash-lite --judge-model gemini-3.1-flash-lite
      --reps 3 --workers 1 --rpm 8)
before=$(wc -l < "$R/runs.jsonl" 2>/dev/null || echo 0)

log "start"
# clean runs first, then the fault-injection runs; caffeinate -i stops idle sleep meanwhile
caffeinate -i "$PY" experiments/run_experiments.py "${ARGS[@]}" --no-faults >> "$LOG" 2>&1 \
  && caffeinate -i "$PY" experiments/run_experiments.py "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?
after=$(wc -l < "$R/runs.jsonl" 2>/dev/null || echo 0)

case $rc in
  0)
    if "$PY" experiments/analyze.py >> "$LOG" 2>&1; then
      touch "$R/DONE"
      log "ALL DONE: $after runs in runs.jsonl; paper files in results/latex/"
      alert done "Finished! All $after runs are in experiments/results/runs.jsonl and the paper files are in experiments/results/latex/. Tell Claude it's done."
    else
      log "all runs done but analyze.py failed; retrying in 10 min"
      echo $(( $(now) + 600 )) > "$R/.cooldown"
    fi
    ;;
  75)  # network down / overloaded / per-minute limits
    log "API unavailable (network or overload); next try in 10 min"
    echo $(( $(now) + 600 )) > "$R/.cooldown"
    ;;
  76)  # free daily quota used up: wait until it resets at midnight Pacific
    until_ts=$("$PY" -c 'import datetime as d, zoneinfo as z
t = d.datetime.now(z.ZoneInfo("America/Los_Angeles"))
print(int((t + d.timedelta(days=1)).replace(hour=0, minute=10, second=0, microsecond=0).timestamp()))')
    echo "$until_ts" > "$R/.cooldown"
    log "daily free quota used up ($after runs so far); resuming at $(date -r "$until_ts" '+%F %T')"
    ;;
  77)  # key rejected or model gone: needs the user
    alert auth "Google rejected the API key or the model (see the log). If the key expired or was replaced, store the new one in Terminal:
security add-generic-password -U -a \"\$USER\" -s power-agents-gemini -w 'NEW_KEY'
Then press Retry now. It also retries by itself every 30 minutes."
    echo $(( $(now) + 1800 )) > "$R/.cooldown"
    ;;
  *)   # some runs failed for other reasons (3) or a crash: retry soon
    log "cycle ended with code $rc; retrying in 5 min"
    echo $(( $(now) + 300 )) > "$R/.cooldown"
    ;;
esac

# Catch-all: many cycles in a row without a single new run (not counting waits for
# the daily quota) means something is wrong that waiting will not fix.
if [ "$after" -gt "$before" ] || [ $rc -eq 0 ] || [ $rc -eq 76 ]; then
  echo 0 > "$R/.stalled"
  rm -f "$R/.alerted_stall"
else
  n=$(( $(cat "$R/.stalled" 2>/dev/null || echo 0) + 1 ))
  echo $n > "$R/.stalled"
  if [ $n -ge 12 ]; then
    alert stall "No new runs for $n attempts in a row. Something may need attention: press Open log, or ask Claude to look at experiments/results/autorun.log. It keeps retrying on its own meanwhile."
  fi
fi
exit 0
