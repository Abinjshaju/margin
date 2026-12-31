import csv
import json

import pytest

from evals.grading import judge, labels
from tests.evals.grading.judge_helpers import fast_limiter, make_judge_client, write_answer_logs


def _run_complete_judge(tmp_path, monkeypatch, *, before_text="=SUM(A1:A2)", after_text="+mal"):
    directory, _, judge_ep = write_answer_logs(
        tmp_path, monkeypatch, before_text=before_text, after_text=after_text, extra_questions=4
    )

    def handler(request):
        user_msg = json.loads(request.content.decode())["messages"][1]["content"]
        facts_len = 2 if '"number": 2' in user_msg else (1 if '"number": 1' in user_msg else 0)
        return make_judge_response(judge_ep.model, facts_len)

    monkeypatch.setattr(judge, "get_client", lambda ep: make_judge_client(ep, handler))
    judge.run_judge("before", "after", data_dir=directory, limiter=fast_limiter())
    return directory


def make_judge_response(model: str, facts_len: int):
    import httpx

    content = json.dumps({"correct": True, "facts": [True] * facts_len, "declined": False})
    return httpx.Response(
        200,
        json={
            "id": "j",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
    )


def test_label_export_escapes_formulas_protects_edits_and_agreement_works(
    tmp_path, monkeypatch
) -> None:
    directory = _run_complete_judge(tmp_path, monkeypatch)
    csv_path = labels.export_labels("before", "after", data_dir=directory, count=6)
    meta_path = directory / "labels.meta.json"
    assert meta_path.exists()
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert set(rows[0].keys()) == {
        "answer_id",
        "question",
        "reference_answer",
        "facts",
        "answer",
        "human_correct",
        "human_declined",
    }
    assert all(r["answer"].startswith("'") for r in rows)

    for r in rows:
        r["human_correct"] = "true"
        r["human_declined"] = "false"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="human"):
        labels.export_labels("before", "after", data_dir=directory, count=6)

    agree_path = labels.compute_agreement("before", "after", data_dir=directory)
    agree = json.loads(agree_path.read_text())
    assert agree["correct"]["agreement_rate"] == 1.0
    assert agree["declined"]["agreement_rate"] == 1.0
    assert agree["grades_fingerprint"]
    assert agree["judge_model"] == "gpt-oss"


def test_label_refuses_unfinished_grades_log(tmp_path, monkeypatch) -> None:
    directory, _, _ = write_answer_logs(tmp_path, monkeypatch)
    log_path = directory / "runs/before-vs-after-grades.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps({"kind": "run", "fingerprint": "fp", "provenance": {"judge_model": "gpt-oss"}})
        + "\n"
    )
    with pytest.raises(ValueError, match="complete"):
        labels.export_labels("before", "after", data_dir=directory, count=2)


@pytest.mark.parametrize(
    "bad_case",
    ["missing_meta", "corrupt_meta", "wrong_fp", "duplicate", "missing_row", "unknown_bool"],
)
def test_agreement_rejects_bad_metadata_or_csv(tmp_path, monkeypatch, bad_case) -> None:
    directory = _run_complete_judge(tmp_path, monkeypatch)
    csv_path = labels.export_labels("before", "after", data_dir=directory, count=6)
    meta_path = directory / "labels.meta.json"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["human_correct"] = "true"
        r["human_declined"] = "false"

    if bad_case == "missing_meta":
        meta_path.unlink()
    elif bad_case == "corrupt_meta":
        meta_path.write_text("{broken")
    elif bad_case == "wrong_fp":
        meta = json.loads(meta_path.read_text())
        meta["grades_fingerprint"] = "other-fp"
        meta_path.write_text(json.dumps(meta))
    elif bad_case == "duplicate":
        rows.append(dict(rows[0]))
    elif bad_case == "missing_row":
        rows = rows[:-1]
    elif bad_case == "unknown_bool":
        rows[0]["human_correct"] = "maybe"

    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError):
        labels.compute_agreement("before", "after", data_dir=directory)


def test_cohens_kappa_matches_hand_worked_example() -> None:
    # [(T,T), (T,F), (F,F), (F,F)] -> p_o=0.75, p_e=0.5, kappa=0.5
    assert labels.cohens_kappa(
        [(True, True), (True, False), (False, False), (False, False)]
    ) == pytest.approx(0.5)


@pytest.mark.parametrize("tamper", ["row_fingerprint", "duplicate_grade"])
def test_labels_refuse_tampered_row_fingerprint_or_duplicate_grade_row(
    tmp_path, monkeypatch, tamper
) -> None:
    directory = _run_complete_judge(tmp_path, monkeypatch)
    grades_path = directory / "runs" / "before-vs-after-grades.jsonl"
    rows = [json.loads(line) for line in grades_path.read_text().splitlines()]
    if tamper == "row_fingerprint":
        for r in rows:
            if r.get("kind") == "grade":
                r["fingerprint"] = "other-run"
                break
    else:
        g = next(r for r in rows if r.get("kind") == "grade")
        rows.insert(-1, dict(g))
    grades_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with pytest.raises(ValueError):
        labels.export_labels("before", "after", data_dir=directory, count=6)


def test_labels_refuse_tuning_answer_log(tmp_path, monkeypatch) -> None:
    directory = _run_complete_judge(tmp_path, monkeypatch)
    after_path = directory / "runs/after-answers.jsonl"
    rows = [json.loads(line) for line in after_path.read_text().splitlines()]
    rows[0]["provenance"]["settings"]["split"] = "tuning"
    from evals.identity import fingerprint

    fp = fingerprint(rows[0]["provenance"])
    for r in rows:
        r["fingerprint"] = fp
    after_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with pytest.raises(ValueError, match="held-out"):
        labels.export_labels("before", "after", data_dir=directory, count=2)


def test_labels_refuse_replaced_answer_run_before_writing_files(tmp_path, monkeypatch) -> None:
    from evals.identity import fingerprint

    directory = _run_complete_judge(tmp_path, monkeypatch)
    after_path = directory / "runs/after-answers.jsonl"
    rows = [json.loads(line) for line in after_path.read_text().splitlines()]
    rows[0]["provenance"]["commit"] = "replaced-commit"
    fp = fingerprint(rows[0]["provenance"])
    for r in rows:
        r["fingerprint"] = fp
    after_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    with pytest.raises(ValueError, match="after"):
        labels.export_labels("before", "after", data_dir=directory, count=2)

    assert not (directory / "labels.csv").exists()
    assert not (directory / "labels.meta.json").exists()
