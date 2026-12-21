## Summary

<!-- What this pull request does, in two or three short sentences. -->

## Linked issue

Fixes #

<!-- Put the number of the issue this PR closes after "Fixes #". Bugs are tracked as issues, not roadmap nodes. Delete the line if no issue applies. -->

## Kind

<!-- Tick one box and delete the other. Release-train policy: node PRs merge into the current train, train PRs merge into the integration branch. -->

- [ ] Node PR into the current `release/<version>` train: before merge into the train, the fast checks must be green (`Test the decision script`, `Test the affected-models script` and `Affected models` in the Checks workflow). CI may run more.
- [ ] Train PR into `main`, the integration branch: the full suite must be green on the train head (each `checks (<model>)` job for emperor, consul and ncm, and the `CI gate` job).

## Changes

<!-- One bullet per change. -->

## Validation

<!-- Node PR: the fast checks must be green before merge into the train: the Checks workflow jobs "Test the decision script", "Test the affected-models script" and "Affected models". CI may run more. -->

<!-- Train PR: the full suite must be green on the train head: each "checks (<model>)" job and the "CI gate" job. Today this full run happens on pushes to train/**, which checks.yml treats as the merge evidence. -->

<!-- List the checks that ran and their result. -->

<!-- Checks not run, and why: name each one and the reason. -->

## Risk and rollback

<!-- What could break, and how to undo this change (revert commit, config switch, or data step). -->

## Checklist

- [ ] Base is the current `release/<version>` train branch for a node PR, or `main` for a train PR
- [ ] Affected docs are updated, or the PR says why none need it
- [ ] No secrets, tokens, keys or private paths are in the diff or the description
- [ ] If this is a security PR, the description names the OS coverage it needs and the result on each
