#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
cd "$ROOT"

PROMPT_FILE="${PROMPT_FILE:-ralph/prompt.md}"
ISSUE_LIMIT="${ISSUE_LIMIT:-20}"
CODEX_SKIP_GIT_REPO_CHECK="${CODEX_SKIP_GIT_REPO_CHECK:-1}"

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Missing required command: $1" >&2
        exit 1
    fi
}

require_cmd codex

if [[ ! -f "$PROMPT_FILE" ]]; then
    echo "Prompt file not found: $PROMPT_FILE" >&2
    exit 1
fi

local_issues() {
    if [[ ! -d ".scratch" ]]; then
        echo "No local markdown issues found"
        return
    fi

    local count=0
    local file status title

    while IFS= read -r -d '' file; do
        status="$(
            awk '
                NR > 40 { exit }
                /^Status:[[:space:]]*/ {
                    sub(/^Status:[[:space:]]*/, "")
                    print
                    exit
                }
            ' "$file"
        )"

        [[ "$status" == "ready-for-agent" ]] || continue

        title="$(
            awk '
                /^# / {
                    sub(/^# /, "")
                    print
                    exit
                }
            ' "$file"
        )"
        [[ -n "$title" ]] || title="$(basename "$file" .md)"

        if ((count > 0)); then
            printf '\n\n---\n\n'
        fi

        printf 'Path: %s\n' "$file"
        printf 'Title: %s\n' "$title"
        printf 'Status: %s\n\n' "$status"
        cat "$file"

        count=$((count + 1))
        if ((count >= ISSUE_LIMIT)); then
            break
        fi
    done < <(find .scratch -path '*/issues/*.md' -type f -print0 | sort -z)

    if ((count == 0)); then
        echo "No AFK-ready local markdown issues found"
    fi
}

issues="$(local_issues)"

codex_args=(--cd "$ROOT")
if [[ "$CODEX_SKIP_GIT_REPO_CHECK" == "1" ]]; then
    codex_args+=(--skip-git-repo-check)
fi

{
    printf 'Local markdown issues:\n%s\n\n' "$issues"
    cat "$PROMPT_FILE"
} | codex exec "${codex_args[@]}" -
