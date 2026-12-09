#!/usr/bin/env bash
# Runs experiments/autorun.sh every 2 minutes until the benchmark is finished.
# launchd starts this at login and restarts it if it ever dies
# (~/Library/LaunchAgents/com.power-agents.autorun.plist). It pauses while the
# Mac sleeps and carries on when it wakes.
#
# Stop it for good:
#   launchctl bootout gui/$(id -u)/com.power-agents.autorun
#   rm ~/Library/LaunchAgents/com.power-agents.autorun.plist
cd "$(dirname "$0")/.." || exit 1
while [ ! -f experiments/results/DONE ]; do
  bash experiments/autorun.sh
  sleep 120
done
exit 0  # finished: launchd does not restart a clean exit
