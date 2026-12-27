# Deep review: PR #<number>, <title>

**Verdict: <Land | Land, with follow-ups | Do not land yet | Inconclusive>.** <One or two
sentences: the most important reason, with its number.>

[PR](<url>) · base `<sha>` · head `<sha>` · <machine, OS, GPU> · <date>

## Findings

Ranked by harm to users. Delete the section if there are none and say so in the verdict.

### 1. <What breaks or slows down, for whom>

- **Measured:** <base value to head value, noise, runs, scenario>
- **Starts at:** <the rate, length or count where it begins>
- **Cause:** <mechanism, with a link to the line at the head SHA; or "not established">
- **Suggested direction:** <smallest fix, or the question for the author>

## Performance

<Paste the tables from metrics.md that matter. State the A/A noise floor for each scenario.>

| Surface | Scenario | Result |
|---|---|---|
| Editor FPS | | |
| Simulation | | |
| Database | | |
| Browser editor | | |
| Memory | | |
| Startup | | |

Write "not affected by this change, not run" where that is the case.

## Hypotheses

| ID | Hypothesis | Prediction | Result | Held? |
|---|---|---|---|---|

## Behavior and contracts

<Functional checks on both sides, screenshots compared, contracts from ecosystem.md that
changed. Name any intended break and whether the CHANGELOG marks it.>

## Paracosm

<What the next Elodin pin bump will hit, and whether its crates compile against head. Or:
"No surface it uses changed.">

## Existing problems

<Present on both sides. Not caused by this PR.>

## Not tested

<Platforms, usage modes and scenarios left out, each with the reason. Include whether newer
main touches the same files.>

## Reproduce

```bash
<exact commands for each finding>
```

## On disk

| Path | Size | Remove with |
|---|---|---|
