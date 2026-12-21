## Summary

What this pull request does, in two or three short sentences.

## Linked issue

Fixes #

## Kind

Choose one and delete the other.

- [ ] Node PR. Base is the release train branch (`release/0.1.0`). Runs cheap CI only: lint, format, typecheck and docs.
- [ ] Train PR. Base is the integration branch. Bundles the node PRs and runs the expensive suites.

## Changes

- 

## Validation

Node PR: list the cheap CI checks that ran and their result.

Train PR: list the expensive suites that ran (full tests, platform matrix, security checks) and their result.

Checks not run, and why:

## Risk and rollback

What could break, and how to undo this change (revert commit, config switch, or data step).

## Checklist

- [ ] Base is the release train branch for a node PR, or the integration branch for a train PR
- [ ] Affected docs are updated, or the PR says why none need it
- [ ] No secrets, tokens, keys or private paths are in the diff or the description
- [ ] If this is a security PR, the description names the OS coverage it needs (Windows, Linux and macOS as the repository requires) and the result on each
