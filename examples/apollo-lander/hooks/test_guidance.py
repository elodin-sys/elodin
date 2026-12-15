"""Regression checks for the Apollo campaign hooks. Run with pytest."""

import json
from types import SimpleNamespace

import ci_score
import pytest
import report
import score
from mc_metrics import soft_landing


@pytest.mark.parametrize("attempts,replies,misses", [(0, 0, 0), (4, 3, 1), (4, 3, 0)])
def test_incomplete_guidance_is_invalid(tmp_path, attempts, replies, misses):
    result = {
        "guidance_exchanges": attempts,
        "guidance_replies": replies,
        "guidance_timeouts": misses,
        "soft_landing": True,
        "traj_rmse": 1.0,
    }
    (tmp_path / "result.json").write_text(json.dumps(result))
    for hook in (score, ci_score):
        verdict = hook.post_run(SimpleNamespace(run_dir=tmp_path))
        assert not verdict["valid"]
        assert not verdict["pass"]
    # Calibration may run without a post-run verdict.
    assert not soft_landing(
        {},
        {
            **result,
            "landed": True,
            "touchdown_speed": 0.1,
            "horizontal_speed": 0.1,
            "fuel_remaining": 10,
            "upright_dot": 1,
        },
    )


def test_report_excludes_invalid_runs_but_keeps_hard_landings(tmp_path):
    rows = ["run_id,result_json"]
    for name, missed, soft, error in [
        ("soft", 0, True, 3.0),
        ("hard", 0, False, 4.0),
        ("timeout", 1, True, 0.1),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        result = {
            "guidance_exchanges": 4,
            "guidance_replies": 4 - missed,
            "guidance_timeouts": missed,
            "soft_landing": soft,
            "traj_rmse": error,
        }
        (folder / "result.json").write_text(json.dumps(result))
        post = score.post_run(SimpleNamespace(run_dir=folder))
        (folder / "post_run_result.json").write_text(json.dumps(post))
        rows.append(f"{name},{name}/result.json")
    results = tmp_path / "results.csv"
    results.write_text("\n".join(rows))
    summary = report.post_campaign(SimpleNamespace(out_dir=tmp_path, results=results))
    assert summary["completed"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["best_run"] == "soft"


def test_legacy_result_keeps_its_verdict(tmp_path):
    (tmp_path / "result.json").write_text('{"soft_landing": true}')
    assert score.post_run(SimpleNamespace(run_dir=tmp_path))["pass"]
