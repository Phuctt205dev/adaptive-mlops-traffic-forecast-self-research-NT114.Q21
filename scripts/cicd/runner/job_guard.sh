#!/bin/bash
# The runner calls this before every job; a non-zero exit stops the job before its first step.
# The repository is public and this runner holds cluster access, so code that is not on the
# protected master branch (pull requests, other branches) must never run here.
if [ "$GITHUB_REPOSITORY" = "$TRAFFIC_REPOSITORY" ] && [ "$GITHUB_REF" = refs/heads/master ]; then
  case "$GITHUB_EVENT_NAME" in push | workflow_dispatch) exit 0 ;; esac
fi
echo "::error title=Refused by this runner::Only pushes to master and manual runs on master may use the deploy runner."
exit 1
