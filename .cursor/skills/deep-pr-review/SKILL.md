---
name: deep-pr-review
description: >-
  Exploratory second-stage review of an Elodin pull request, as a principal
  Elodin software architect. Maps the change's effects across the editor,
  simulation, database, browser editor and Paracosm, then builds base and head
  and A/B tests them for regressions, performance first. Use when invoked with
  /deep-pr-review or asked for a deep or regression review of a PR.
disable-model-invocation: true
---

# Deep PR review

Usage: `/deep-pr-review <PR URL or number> [notes] [plan only]`

The line-by-line review is already done. You are the principal Elodin architect who
knows every way Elodin is used, and your question is: **what does this change break or
slow down that nobody working on it was looking at?** Answer it with measurements of base
and head, not with opinion.

Read these before phase 1:

- [ecosystem.md](ecosystem.md): what each part of the repo ships into, how Elodin is
  used, the contracts it must keep, what CI already covers, and Paracosm.
- [perf-playbook.md](perf-playbook.md): how performance has regressed here before, and
  how to measure each surface.

## Hard rules

- **Review only.** Never edit the PR, commit, push, comment, approve, or fix anything,
  even in a scratch copy. Temporary instrumentation needs a yes first. Fix ideas go in the
  report.
- **Leave the user's checkout alone.** No switch, stash, reset, or builds in it. All work
  happens in worktrees under the scratch root.
- **Say what it costs before building**: two worktrees, disk, build time, and that editor
  windows will open and need the machine left alone. Then carry on without waiting, unless
  a rule here says to ask.
- **Ask before running code from a fork or an outside author**, after scanning the diff for
  build scripts, workflow edits, network calls and `unsafe`.
- **Claim only what you measured.** "No regression" always names the scenarios, and sits
  next to the list of what was not tested.
- **Keep three things apart**: regressions (head worse than base), existing problems (both
  sides), and noise.
- **Never kill a process you did not start.** If port 2240 is busy, ask.

## Progress checklist

```
- [ ] 0. Intake: PR facts, earlier reviews, safety, base and head commits
- [ ] 1. Orient: blast radius, contracts, ranked hypotheses
- [ ] 2. Build base and head (start early, runs in the background)
- [ ] 3. Experiment matrix, predictions written first
- [ ] 4. Run: noise floor, primary scenarios, stress axis, functional checks
- [ ] 5. Judge; reproduce and isolate anything that moved
- [ ] 6. Report, then ask about posting and cleanup
```

## 0. Intake

From the repository root:

```bash
PR=1234
REPO=elodin-sys/elodin
R="${DEEP_REVIEW_ROOT:-/tmp/elodin-deep-review}/pr-$PR"
REPORT="$PWD/ai-context/deep-pr-review/$(date +%F)-pr-$PR"
mkdir -p "$R" "$REPORT"

gh pr view $PR --repo $REPO --json number,title,body,author,state,isCrossRepository,baseRefName,headRefOid,mergeCommit,files,commits,reviews,comments,statusCheckRollup > "$REPORT/pr.json"
gh pr diff $PR --repo $REPO > "$REPORT/pr.diff"
gh api graphql -f query='query{repository(owner:"elodin-sys",name:"elodin"){pullRequest(number:'$PR'){reviewThreads(first:100){nodes{isResolved path line comments(first:5){nodes{author{login} body}}}}}}}' > "$REPORT/threads.json"
```

Pick the two commits:

```bash
HEAD_SHA=$(jq -r .headRefOid "$REPORT/pr.json")
BASE_REF=$(jq -r .baseRefName "$REPORT/pr.json")
git fetch -q origin "$BASE_REF" "pull/$PR/head"
BASE_SHA=$(git merge-base "$HEAD_SHA" "origin/$BASE_REF")
# Already merged (squash): HEAD_SHA=<mergeCommit>, BASE_SHA=<mergeCommit>^
```

- Read the earlier reviews and threads. Do not repeat them. An unresolved thread about
  behavior is a hypothesis.
- The user's notes are hypothesis number one.
- If `origin/$BASE_REF` has since changed the same files, say so: this review isolates the
  PR and does not test it combined with newer main.
- Docs-only change: finish phase 1 and report. Nothing to build.

## 1. Orient

1. **Blast radius.** Map changed paths to shipped products with the table in
   [ecosystem.md](ecosystem.md). Then read the callers of what changed, outside the diff.
   Most past regressions showed up far from the edited code.
2. **Contracts.** Check each one in ecosystem.md the change could touch.
3. **Performance.** Go through the risk patterns in
   [perf-playbook.md](perf-playbook.md) against the diff. For every hot path touched,
   write down what the cost scales with, before and after.
4. **Other lenses**: numerics and determinism, startup and shutdown, concurrency and
   backpressure, memory and disk growth, platforms CI does not run, and complexity the
   next person has to carry.

For a wide diff, send read-only subagents to trace separate areas in parallel. Tell them
not to build, edit, or use the network.

Write ranked hypotheses in this form:

> H1. If `insert_live` now misses the fast path, `fps_tail` falls on betaflight-sitl after
> 50 s, while ball stays flat. Pattern 2. Ungated by CI.

A useful hypothesis names a mechanism, a metric, a scenario that should move and one that
should not.

## 2. Build both sides

Start this in the background as soon as the commits are known.

```bash
df -h "$(dirname "$R")"      # stop and ask below 40 GB free
for side in base head; do
  [ $side = base ] && sha=$BASE_SHA || sha=$HEAD_SHA
  GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach "$R/$side" "$sha"
  git -C "$R/$side" lfs checkout
  git -C "$R/$side" lfs ls-files | grep ' - ' && git -C "$R/$side" lfs pull
  (cd "$R/$side" && ELODIN_SHELL_ID=deep-pr-review nix develop --command just install) \
    > "$REPORT/build-$side.log" 2>&1 || echo "$side BUILD FAILED"
done
```

`lfs checkout` fills assets from the local cache; `lfs pull` only runs for files that are
still pointers. The QA plan allows up to 60 minutes for a cold `just install`.

- **Two worktrees, always.** Shells in one checkout share a single Python extension
  (`libs/nox-py/python/elodin/elodin.abi3.so`), so different `ELODIN_SHELL_ID`s do not
  separate base from head.
- **Never share `CARGO_TARGET_DIR`.** Both sides link to the same file name, so the second
  build replaces the first and you compare a binary with itself.
- **Build both sides the same way**, and only what the matrix needs: `just install py`,
  `editor` or `db` on their own are fine.
- A head build failure is a finding. A base build failure means the setup is wrong.
- Extra pieces (database bench, Betaflight firmware, browser editor) are in the playbook.

## 3. Experiment matrix

Write it to `$REPORT/matrix.md` before measuring anything:

| ID | Hypothesis | Scenario | Axis | Metric | Prediction |
|---|---|---|---|---|---|

Cover, in this order:

1. **Primary**: the real entry point for every product the change reaches, such as
   `elodin editor <example>`. Do this even where you expect nothing.
2. **Stress**: the axis the diff touches, pushed to a value that has broken before
   (usage-spectrum table in the playbook).
3. **A state change**: late connect, playhead behind the live tip, a seek, a tab switch.
   Steady state hides bugs.
4. **Functional**: the QA cases ecosystem.md lists for the area, on both sides.
5. **Control**: one scenario the change should not affect.

Spend the time where CI has no gate. Do not re-run CI.

With `plan only`, stop here and show the hypotheses and matrix.

## 4. Run

[ab.py](ab.py) runs one snippet on both sides, alternating, each inside its own checkout's
Nix shell, and refuses to measure a build that does not match its commit:

```bash
AB=.cursor/skills/deep-pr-review/ab.py
SIM='ELODIN_DB_PATH=$OUT/db ELODIN_SIM_SUMMARY_JSON=$OUT/receipt.json'
ED='ELODIN_FPS_LOG=$OUT/fps.csv ELODIN_WINIT_MODE=continuous ELODIN_PRESENT_MODE=novsync ELODIN_SCREENSHOT=$SHOT ELODIN_SCREENSHOT_EXIT=1'

# Noise floor first: base against itself.
python3 $AB run three-body-aa --dir "$REPORT/runs" --base "$R/base" --head "$R/base" --runs 3 -- \
  "$SIM $ED ELODIN_SCREENSHOT_DELAY=45 elodin editor examples/three-body/main.py"
python3 $AB run three-body --dir "$REPORT/runs" --base "$R/base" --head "$R/head" --runs 3 -- \
  "$SIM $ED ELODIN_SCREENSHOT_DELAY=45 elodin editor examples/three-body/main.py"

python3 $AB report --dir "$REPORT/runs" | tee "$REPORT/metrics.md"
```

A run named `X-aa` becomes the noise floor for `X`. Run `python3 $AB --help` for the
variables and files it understands. Recipes for each surface are in the playbook.

Compare screenshots and new WARN/ERROR lines with the branch-regression tool:

```bash
COMPARE="$PWD/.cursor/skills/branch-regression/compare_runs.py"
(cd "$R/head" && ELODIN_SHELL_ID=deep-pr-review nix develop --command uv run python "$COMPARE" \
  "$REPORT/runs/base" "$REPORT/runs/head" --html "$REPORT/visual.html") > "$REPORT/visual.md"
```

Then **Read both PNGs** for each editor scenario. A fast editor drawing nothing is not a
pass: check that graphs have lines, trails are present and the 3D scene is complete.

For QA cases, follow the dated-copy rule in the
[qa-test-plan skill](../qa-test-plan/SKILL.md), with the copies under `$REPORT/qa/`.

## 5. Judge

- `WORSE`: beyond the threshold and the measured noise, in the same direction in every
  pair. Run it once more. If it holds, it is a regression.
- `unclear`: moved, but not beyond noise. Add runs or a quieter machine. Never report it as
  either a regression or a pass.
- `ok`: still open `fps.csv` and `ps.csv` for anything that ran longer than a minute, and
  look for a slope or a cliff the summary hides.
- **Compare with the prediction.** A result that contradicts it means the mechanism is
  still unknown, even when the numbers look good.

When something regressed:

1. Reproduce it with the smallest scenario that still shows it.
2. Isolate it. Hold one half at base (base simulation with head editor, or the reverse), or
   try the PR's commits one at a time.
3. Find where it starts: vary the axis until you can say "fine at 1 kHz, collapses at
   8 kHz".
4. Name the mechanism, with the file and line. If you cannot, say so.

## 6. Report

Fill in [report-template.md](report-template.md) as `$REPORT/report.md`. In chat, give the
verdict first, then the findings that matter with their numbers, what was not tested, and
the report path. Embed screenshots where a difference is visible.

Then ask, and wait for the answer:

- **Post to the PR?** Only on a clear yes, each time. Use the comment voice in the
  [shepherd-prs skill](../shepherd-prs/SKILL.md): short, plain, thankful.
- **Clean up?** List what is on disk with sizes. On a yes:

```bash
git worktree remove --force "$R/base"
git worktree remove --force "$R/head"
rm -rf "$R" && git worktree prune
```

The report folder stays; `ai-context/` is gitignored.
