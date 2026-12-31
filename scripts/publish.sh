#!/usr/bin/env bash
# Publish a snapshot and both copies of its history in the same commit.
set -euo pipefail
monitor=$1
case "$monitor" in
  gold) file=data.json ;;
  silver|dislocation) file="$monitor.json" ;;
  *) exit 2 ;;
esac
archive="history/$monitor.json"
options=()
# On migration, include published sessions since the branch was created.
if [[ ! -f "$archive" ]] || ! git show "HEAD:$file" | python -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("session") else 1)'; then
  options=(--backfill HEAD)
fi
python scripts/history.py "$monitor" "${options[@]}"
cp "$file" "public/$file"
git add -- "$file" "public/$file" "$archive" "public/$archive"
if git diff --cached --quiet; then exit 0; fi
git config user.name "github-actions[bot]"
git config user.email "github-actions[bot]@users.noreply.github.com"
git commit -m "Update $monitor data and session history"
# A simultaneous refresh of a different monitor can advance the branch.
for attempt in 1 2 3; do
  git pull --rebase origin "$GITHUB_REF_NAME"
  if git push origin "HEAD:refs/heads/$GITHUB_REF_NAME"; then exit 0; fi
  sleep "$attempt"
done
exit 1
