from benchmarks.gym.runner import attempt_costs


def test_failed_attempts_contribute_cost_without_changing_success_medians():
    success = dict(passed=True, wall_s=4, api_calls=1, tool_calls=2, prompt_tokens=500,
                   fresh_input_tokens=100, completion_tokens=12)
    failure = dict(success, passed=False, run_error=True, wall_s=12, completion_tokens=8)
    metrics = attempt_costs([failure, success])
    assert metrics["attempts_with_errors"] == 1
    assert metrics["cost_per_pass"] == dict(wall_s=16, api_calls=2, tool_calls=4, prompt_tokens=1000,
                                             fresh_input_tokens=200, completion_tokens=20)
    assert metrics["passing_task_medians"]["wall_s"] == 4
    assert attempt_costs([failure])["cost_per_pass"] is None
    assert attempt_costs([])["passing_task_medians"] is None
