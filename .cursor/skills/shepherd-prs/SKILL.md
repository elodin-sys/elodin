---
name: shepherd-prs
description: >-
  Review, approve fork CI workflows, monitor Buildkite and Bugbot, fix issues,
  and squash-merge a list of pull requests one at a time in order. Use when
  invoked with /shepherd-prs or when asked to review and land a queue of PRs.
disable-model-invocation: true
---

# Shepherd PRs

Review and land a queue of pull requests on `elodin-sys/elodin`, **strictly one
PR at a time, in the exact order provided**.

Usage: `/shepherd-prs <PR URLs or numbers, with optional per-PR notes>`

## Hard Rules

- **Strict serial order**: Do not start reviewing, approving workflows, or
  merging PR `N+1` until PR `N` is finished (merged, or explicitly skipped/held
  with reason recorded).
- **Honor per-PR caveats**: When the user flags skepticism, risk, or required
  regression checks on a PR, run targeted local verification before approving
  or merging.
- **Keep local `main` clean**: Do any local checkouts, builds, or fork pushes
  in a temporary worktree under `/tmp/` (or restore any temporarily touched
  file immediately). Never commit to local `main`.
- **Sound human, not like AI**: Short, simple English, terse, appreciative.

## Step 0: Preflight

Verify CLI auth once before starting the queue:

```bash
gh auth status
bk auth status   # optional if expired; gh pr checks --watch still works
```

Create a TodoWrite checklist with one item per PR in exact order.

## Per-PR Loop (Repeat One PR at a Time)

### 1. Inspect & Review

Fetch metadata, checks, comments, and diff:

```bash
gh pr view <num> --repo elodin-sys/elodin --json \
  number,title,body,author,state,isDraft,mergeable,mergeStateStatus,\
  headRefName,headRepository,headRepositoryOwner,baseRefName,\
  maintainerCanModify,commits,files,reviews,comments,statusCheckRollup,url
gh pr diff <num> --repo elodin-sys/elodin
```

Evaluate thoroughly before running any untrusted fork code:
- **Safety**: Check for malicious commands, workflow/secret edits, or `unsafe`
  Rust.
- **Correctness**: Read surrounding codebase files, verify math/physics/API
  invariants, edge cases, and Rust style (`.cursor/skills/rust/SKILL.md`).
- **Baselines**: If `scripts/ci/baseline/` files changed, audit the diff
  programmatically (row/column counts, which signals changed and by how much,
  whether timestamp diffs explain untouched files).
- **Targeted local checks**: When a PR is flagged as risky or skeptical, verify
  locally:
  - Physics/unit tests: check out into a temp worktree under `/tmp/`, run
    `pytest` or custom convergence checks in `nix develop .#run`, then remove
    the worktree.
  - Thermal / LWIR / visual regressions: build `elodin` (`cargo build -p elodin --release`)
    before and after the PR, compare `examples/rc-jet/run_visual_check.sh`
    frames pixel-by-pixel (`report.json` + PNG diffs) and/or capture
    `examples/falcon9` editor screenshots via `ELODIN_SCREENSHOT_SEQUENCE` +
    `ELODIN_SCREENSHOT_EXIT=1`. Visually inspect PNGs with `Read` and embed
    them in the final summary.

If the PR is unacceptable or unsafe, do **not** approve workflows or merge;
record why (and leave brief feedback if appropriate) and move to the next PR.

### 2. Approve Fork Workflows

Check runs on the PR's head commit:

```bash
gh run list --repo elodin-sys/elodin --commit <headSha> \
  --json databaseId,workflowName,status,conclusion,url
```

- If all required checks (`buildkite/elodin`, `Cursor Bugbot`, `gate`, `plan`,
  plus any path-triggered workflows like `Model RHEL 8`) already passed on the
  current `headSha`, verify the Buildkite build summary and skip to Step 4.
- Otherwise, approve every `conclusion: "action_required"` run:

```bash
gh api -X POST repos/elodin-sys/elodin/actions/runs/<run_id>/approve
```

Approving the `Buildkite` workflow (`buildkite-gate.yml`) triggers
`buildkite-trigger.yml` on `main`, which creates the `buildkite/elodin` build
within ~15–25 seconds.

### 3. Watch CI & Bugbot

Wait ~20 seconds for the Buildkite build to schedule, then watch all PR checks
to completion:

```bash
gh pr checks <num> --repo elodin-sys/elodin --watch --interval 20
```

Notes:
- Plain `gh pr checks` returns exit code `8` while checks are pending; do not
  chain it with `&&` before `--watch`.
- To inspect running or failing Buildkite steps while watching:
  ```bash
  bk build view <build_num> -p elodin --json | jq '{state, job_state_counts, failed: [.jobs[] | select(.state == "failed") | .name]}'
  ```
- If `bk` OAuth expires mid-session, `gh pr checks --watch` continues working
  uninterrupted.

### 4. Triage Issues

If any check or review comment surfaces an issue:
- Read failing logs (`bk job log <job_id> -p elodin -b <build_num>` or
  `gh run view <run_id> --log-failed`) and any Cursor Bugbot inline threads.
- If the fix is small, clear, and `maintainerCanModify` is `true`: fix it in a
  temporary worktree on the PR's head branch, run relevant local CI checks
  (`cargo fmt`, `cargo clippy -- -Dwarnings`, `ruff format --check && ruff check`),
  push to the PR branch, and re-approve/re-watch workflows from Step 2.
- If the PR has merge conflicts from an earlier PR in this queue, resolve them
  cleanly if straightforward; otherwise pause/comment and move on.
- If the issue requires a design decision from the author or the fork blocks
  maintainer edits, post a short, direct comment explaining what's needed and
  do not merge.

### 5. Approve & Squash-Merge

Confirm `mergeable == "MERGEABLE"` and every check is green (`buildkite/elodin`,
`Cursor Bugbot`, `gate`, `plan`, etc.). This repo uses squash merges
(`allow_merge_commit: false`).

Approve with a short, genuine thank-you and squash-merge:

```bash
gh pr review <num> --repo elodin-sys/elodin --approve --body "<thank-you>"
gh pr merge <num> --repo elodin-sys/elodin --squash
gh pr view <num> --repo elodin-sys/elodin --json state,mergedAt,mergeCommit
```

Wait until `state` is `"MERGED"` before starting the next PR.

## Review Comment Voice

Write like a busy, appreciative software engineer:
- Simple English, 1–2 short sentences max.
- Always thank the contributor.
- Vary phrasing across PRs (especially when the same author has multiple PRs).
- Avoid AI-isms (no "Great catch!", "This is a solid improvement!", bullet lists
  of praise, or em-dash-heavy prose).

Good examples:
- `"Good fix and tests, thanks for putting this together!"`
- `"Clean catch, thanks for the PR!"`
- `"Makes total sense, thanks for catching and fixing this!"`
- `"Math checks out and the momentum test is solid. Thanks!"`
- `"Good find. Checked rc-jet and falcon9 LWIR frames before/after and everything matches, thanks for the fix!"`

## Final Summary

After the full queue finishes, report in order:
- Each PR (markdown link), outcome (`Merged` / `Held` / `Skipped`), merge SHA,
  and Buildkite build link.
- Key findings from any skeptical review or regression tests, with inline
  images (`![alt](/abs/path.png)`) for visual/frame comparisons.
- Confirm `git status` on local `main` is clean.
