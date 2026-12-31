from evals.agent.refund_l2_contract import validate_cases


def test_refund_l2_matrix_covers_business_close_loop():
    report = validate_cases()

    assert report["passed"] is True
    assert report["case_count"] == 6
    assert {case["provider_mode"] for case in report["cases"]} >= {
        "success", "failure", "timeout_after", "not_called",
    }
