#!/usr/bin/env bash
set -eo pipefail

[[ -n "$1" ]] || { echo "Usage: $0 <iterations>"; exit 1; }

PROMPT="${PROMPT_FILE:-ralph/prompt.md}"
PROMISE="${COMPLETION_PROMISE:-<promise>NO MORE TASKS</promise>}"
SANDBOX="${CODEX_SANDBOX:-danger-full-access}"

[[ -f "$PROMPT" ]] || { echo "Prompt file not found: $PROMPT"; exit 1; }

issues() {
  find .scratch -path '*/issues/*.md' -type f 2>/dev/null |
    sort |
    while read -r file; do
      head -40 "$file" | grep -q '^Status:[[:space:]]*ready-for-agent' || continue
      echo "Path: $file"
      cat "$file"
      echo
      echo "---"
    done
}

for ((i=1; i<=$1; i++)); do
  tmp="$(mktemp)"
  trap 'rm -f "$tmp"' EXIT

  commits="$(git log -n 5 --format='%H%n%ad%n%B---' --date=short 2>/dev/null || echo 'No commits found')"
  local_issues="$(issues || echo 'No AFK-ready local markdown issues found')"

  {
    echo "Previous commits:"
    echo "$commits"
    echo
    echo "Local markdown issues:"
    echo "$local_issues"
    echo
    echo "Runner instruction: when there are no more tasks, include exactly \`$PROMISE\`."
    echo
    cat "$PROMPT"
  } | codex exec \
      --cd . \
      --sandbox "$SANDBOX" \
      --skip-git-repo-check \
      --output-last-message "$tmp" \
      -

  result="$(cat "$tmp" 2>/dev/null || true)"

  [[ "$result" == *"$PROMISE"* ]] && {
    echo "AFK complete after $i iteration(s)."
    exit 0
  }

  rm -f "$tmp"
  trap - EXIT
done
