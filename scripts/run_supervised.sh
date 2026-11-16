#!/bin/zsh
# Runs a resumable command (perl.train.tinker_grpo, perl.train.tinker_eval) and restarts it after a failure, e.g. a
# Tinker request timing out after the laptop slept or changed network. Each restart resumes from the run's latest
# checkpoint. Keeps the Mac from idle-sleeping; a manual sleep still pauses the run until it wakes.
#   scripts/run_supervised.sh <log file> <command...>
log=$1; shift
max_restarts=${MAX_RESTARTS:-8}
for attempt in $(seq 0 $max_restarts); do
  echo "=== attempt $attempt $(date) ===" >> "$log"
  caffeinate -is "$@" >> "$log" 2>&1 && { echo "=== exited cleanly $(date) ===" >> "$log"; exit 0; }
  echo "=== exited with $? $(date); restarting in 60 s ===" >> "$log"
  sleep 60
done
echo "=== gave up after $max_restarts restarts $(date) ===" >> "$log"
exit 1
