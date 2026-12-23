#!/usr/bin/env bash
# Wait for CI and Lint to finish on a commit, and fail unless both passed.
#
# Usage: require_green_ci.sh OWNER/REPO COMMIT [MINUTES]
#
# The release workflow runs this before it publishes. Version 1.5.0 reached
# PyPI 24 minutes before the full test run of its commit had finished.
# Needs `gh` with read access to the repository's actions.
set -euo pipefail

repo="$1"
commit="$2"
minutes="${3:-90}"
deadline=$(( $(date +%s) + minutes * 60 ))

for workflow in ci.yml lint.yml; do
  while true; do
    # The newest run of the push to main; a pull request's run tested
    # another commit.
    run="$(gh api "repos/${repo}/actions/workflows/${workflow}/runs?head_sha=${commit}&event=push&branch=main&per_page=1" \
      --jq '.workflow_runs[0] | "\(.status // "missing") \(.conclusion // "none") \(.html_url // "")"')"
    read -r status conclusion url <<< "${run}"
    if [ "${status}" = "completed" ]; then
      if [ "${conclusion}" = "success" ]; then
        echo "OK: ${workflow} passed on ${commit}. ${url}"
        break
      fi
      echo "ERROR: ${workflow} ended with '${conclusion}' on ${commit}. ${url}"
      echo "Nothing was published. Re-run it, and this job once it passes."
      exit 1
    fi
    if [ "$(date +%s)" -ge "${deadline}" ]; then
      echo "ERROR: no finished ${workflow} run for ${commit} on main after ${minutes} minutes (${status})."
      echo "Nothing was published. Tag a commit that is on main."
      exit 1
    fi
    echo "Waiting for ${workflow} on ${commit} (${status})..."
    sleep 30
  done
done
