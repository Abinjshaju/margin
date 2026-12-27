from evals.grading.summary import summarize_grades


def test_grade_summary_counts_failure_reasons_refusals_and_paired_diffs() -> None:
    rows = [
        {
            "kind": "grade",
            "variant": "before",
            "question_id": "q1",
            "type": "basic",
            "failed": False,
            "failure_reason": None,
            "grade": {"correct": False, "completeness": 0.0, "declined": True},
        },
        {
            "kind": "grade",
            "variant": "before",
            "question_id": "q2",
            "type": "info_not_found",
            "failed": True,
            "failure_reason": "malformed",
            "grade": None,
        },
        {
            "kind": "grade",
            "variant": "after",
            "question_id": "q1",
            "type": "basic",
            "failed": False,
            "failure_reason": None,
            "grade": {"correct": True, "completeness": 1.0, "declined": False},
        },
        {
            "kind": "grade",
            "variant": "after",
            "question_id": "q2",
            "type": "info_not_found",
            "failed": True,
            "failure_reason": "too_large",
            "grade": None,
        },
    ]
    summary = summarize_grades(rows, "before", "after", {"seed": 1}, "complete")
    assert summary["variants"]["before"]["failure_reasons"] == {"malformed": 1, "too_large": 0}
    assert summary["variants"]["after"]["failure_reasons"] == {"malformed": 0, "too_large": 1}
    assert summary["variants"]["before"]["wrong_refusals"] == 1
    assert summary["variants"]["after"]["wrong_refusals"] == 0
    assert summary["paired_differences"]["paired_count"] == 1
    assert summary["paired_differences"]["correct"] == [1.0, 1.0, 1.0]


def test_contradictory_refusal_is_not_counted_as_correct_refusal() -> None:
    rows = [
        {
            "kind": "grade",
            "variant": "before",
            "question_id": "q1",
            "type": "info_not_found",
            "failed": False,
            "failure_reason": None,
            "grade": {"correct": False, "completeness": None, "declined": True},
        },
        {
            "kind": "grade",
            "variant": "after",
            "question_id": "q1",
            "type": "info_not_found",
            "failed": False,
            "failure_reason": None,
            "grade": {"correct": True, "completeness": None, "declined": True},
        },
    ]
    summary = summarize_grades(rows, "before", "after", {"seed": 1}, "complete")
    assert summary["variants"]["before"]["correct_refusals"] == 0
    assert summary["variants"]["before"]["correct_refusal_rate"] == 0.0
    assert summary["variants"]["after"]["correct_refusals"] == 1
    assert summary["variants"]["after"]["correct_refusal_rate"] == 1.0
