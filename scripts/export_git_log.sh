#!/usr/bin/env bash
# Export the commit history (hash, author, timestamp, message) to docs/COMMIT_LOG.md.
# Run this as the last step before submission, then commit the file:
#   bash scripts/export_git_log.sh && git add docs/COMMIT_LOG.md && git commit -m "Update commit log"
# (A file cannot contain the hash of the commit that adds it, so the newest
#  "Update commit log" commit is the only one not listed; see `git log` for it.)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=docs/COMMIT_LOG.md
{
  echo "# Commit log"
  echo
  echo "Generated $(date -u '+%Y-%m-%d %H:%M:%S UTC') from branch \`$(git rev-parse --abbrev-ref HEAD)\`."
  echo
  echo "| # | Commit hash | Author date (UTC) | Committer date (UTC) | Author | Message |"
  echo "|---|-------------|-------------------|----------------------|--------|---------|"
  git log --reverse --date=format-local:'%Y-%m-%d %H:%M:%S' \
      --pretty=format:'%H%x09%ad%x09%cd%x09%an%x09%s' | TZ=UTC awk -F'\t' '{
        gsub(/\|/, "\\|", $5);
        printf("| %d | `%s` | %s | %s | %s | %s |\n", NR, $1, $2, $3, $4, $5) }'
  echo
  echo "Reproduce this table with:"
  echo
  echo '```bash'
  echo "git log --reverse --date=iso-strict --pretty=format:'%H  %ad  %an  %s'"
  echo '```'
} > "$OUT"
echo "Wrote $OUT"
