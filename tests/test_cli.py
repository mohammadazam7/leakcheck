import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from leakcheck.cli import main

N = 200


def _write(tmp_path: Path, leak: bool, suffix: str = ".csv") -> tuple[Path, Path]:
    columns: dict[str, list[object]] = {
        "visits": [(i * 37) % 211 for i in range(N)],
        "plan": [("free", "pro")[i % 2] for i in range(N)],
        "churned": [int((i * 7) % 5 == 0) for i in range(N)],
    }
    if leak:
        columns["cancel_reason"] = ["price" if c else "none" for c in columns["churned"]]
    table = pa.table(columns)
    train, test = table.slice(0, 150), table.slice(150)
    paths = (tmp_path / f"train{suffix}", tmp_path / f"test{suffix}")
    for t, p in zip((train, test), paths, strict=True):
        if suffix == ".parquet":
            pq.write_table(t, p)
        else:
            pacsv.write_csv(t, p)
    return paths


def test_a_clean_split_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train, test = _write(tmp_path, leak=False)
    assert main([str(train), str(test), "--target", "churned"]) == 0
    assert "no leakage found" in capsys.readouterr().out


def test_a_leak_exits_one_and_names_the_column(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True, suffix=".parquet")
    assert main([str(train), str(test), "--target", "churned"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("leakcheck: 150 train rows, 50 test rows\n")
    assert "[single_feature] cancel_reason alone scores 1.000" in out


def test_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train, test = _write(tmp_path, leak=True)
    assert main([str(train), str(test), "--target", "churned", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["findings"][0]["check"] == "single_feature"
    assert report["findings"][0]["column"] == "cancel_reason"


def test_ignoring_the_column_clears_the_finding(tmp_path: Path) -> None:
    train, test = _write(tmp_path, leak=True)
    args = [str(train), str(test), "--target", "churned", "--ignore", "cancel_reason"]
    assert main(args) == 0


def test_an_int_column_read_as_float_in_one_file_still_matches(tmp_path: Path) -> None:
    train_path, test_path = _write(tmp_path, leak=False)
    test = pacsv.read_csv(test_path)
    # Half values make the column float in this file only.
    visits = pc.add(test["visits"].cast(pa.float64()), 0.5)
    pacsv.write_csv(test.set_column(0, "visits", visits), test_path)
    assert main([str(train_path), str(test_path), "--target", "churned"]) == 0


def test_unusable_input_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train, test = _write(tmp_path, leak=False)
    assert main([str(train), str(test), "--target", "nope"]) == 2
    assert "nope" in capsys.readouterr().err
    assert main([str(train), str(tmp_path / "missing.csv"), "--target", "churned"]) == 2
    other = tmp_path / "data.json"
    other.write_text("{}")
    assert main([str(train), str(other), "--target", "churned"]) == 2


def test_github_output_is_one_error_annotation_per_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    assert main([str(train), str(test), "--target", "churned", "--github"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "leakcheck: 150 train rows, 50 test rows"
    assert len(lines) == 2
    assert lines[1].startswith("::error title=leakcheck single_feature (cancel_reason)::")
    assert "cancel_reason" in lines[1].split("::", 2)[2]


def test_github_output_for_a_clean_split_has_no_annotation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=False)
    assert main([str(train), str(test), "--target", "churned", "--github"]) == 0
    out = capsys.readouterr().out
    assert "no leakage found" in out and "::error" not in out


def test_annotation_text_is_escaped_so_it_stays_one_command() -> None:
    from leakcheck.checks import Check, Finding, Report
    from leakcheck.cli import _github

    report = Report(
        10,
        5,
        (
            Finding(Check.SINGLE_FEATURE, "a:b,c", 1.0, "100% of rows\nsecond line: yes"),
            Finding(Check.ROW_OVERLAP, None, 3.0, "3 test rows are also in train"),
        ),
    )
    lines = _github(report).splitlines()
    assert lines[1] == (
        "::error title=leakcheck single_feature (a%3Ab%2Cc)::100%25 of rows%0Asecond line: yes"
    )
    assert lines[2] == "::error title=leakcheck row_overlap::3 test rows are also in train"


def test_json_and_github_cannot_be_combined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=False)
    with pytest.raises(SystemExit) as stopped:
        main([str(train), str(test), "--target", "churned", "--json", "--github"])
    assert stopped.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_an_accepted_finding_is_still_shown_and_no_longer_fails_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    base = [str(train), str(test), "--target", "churned"]
    assert main(base) == 1
    capsys.readouterr()
    assert main([*base, "--accept", "single_feature:cancel_reason"]) == 0
    captured = capsys.readouterr()
    assert "no leakage found" in captured.out
    assert captured.err.startswith("accepted [single_feature] ") and "cancel_reason" in captured.err


def test_accepting_one_column_does_not_hide_the_same_check_on_another(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    code = main([str(train), str(test), "--target", "churned", "--accept", "single_feature:plan"])
    captured = capsys.readouterr()
    assert code == 1 and "[single_feature]" in captured.out
    assert "--accept single_feature:plan matched no finding; remove it" in captured.err


def test_json_output_leaves_accepted_findings_out_of_the_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    args = [str(train), str(test), "--target", "churned", "--json"]
    assert main([*args, "--accept", "single_feature:cancel_reason"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["findings"] == []
    assert "accepted [single_feature]" in captured.err


def test_a_malformed_acceptance_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=False)
    base = [str(train), str(test), "--target", "churned"]
    for bad in ("single_feature", "everything:plan", "single_feature:"):
        assert main([*base, "--accept", bad]) == 2
        assert "is not CHECK:COLUMN; checks are after_row_time" in capsys.readouterr().err


def test_an_acceptance_file_needs_a_reason_on_every_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    base = [str(train), str(test), "--target", "churned"]
    accepted = tmp_path / "accepted.txt"
    accepted.write_text(
        "# findings we have looked at\n"
        "\n"
        "single_feature:cancel_reason  # filled in by support after the call, known issue 12\n"
    )
    assert main([*base, "--accept-file", str(accepted)]) == 0
    assert "accepted [single_feature]" in capsys.readouterr().err

    accepted.write_text("single_feature:cancel_reason\n")
    assert main([*base, "--accept-file", str(accepted)]) == 2
    assert "line 1: single_feature:cancel_reason has no reason" in capsys.readouterr().err
    accepted.write_text("single_feature:cancel_reason #   \n")
    assert main([*base, "--accept-file", str(accepted)]) == 2
    capsys.readouterr()
    accepted.write_text("nonsense:plan  # because\n")
    assert main([*base, "--accept-file", str(accepted)]) == 2
    assert "is not CHECK:COLUMN" in capsys.readouterr().err
    assert main([*base, "--accept-file", str(tmp_path / "missing.txt")]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_the_file_and_the_flag_add_up_and_stale_entries_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=True)
    accepted = tmp_path / "accepted.txt"
    accepted.write_text("single_feature:plan  # reviewed in March\n")
    code = main(
        [
            str(train),
            str(test),
            "--target",
            "churned",
            "--accept-file",
            str(accepted),
            "--accept",
            "single_feature:cancel_reason",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0 and "accepted [single_feature]" in captured.err
    assert "--accept single_feature:plan matched no finding; remove it" in captured.err


def test_strict_accept_fails_a_run_with_a_stale_acceptance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, test = _write(tmp_path, leak=False)
    base = [str(train), str(test), "--target", "churned", "--accept", "single_feature:plan"]
    assert main(base) == 0
    assert main([*base, "--strict-accept"]) == 1
    assert "matched no finding" in capsys.readouterr().err
    (tmp_path / "leaky").mkdir()
    leaky_train, leaky_test = _write(tmp_path / "leaky", leak=True)
    used = [str(leaky_train), str(leaky_test), "--target", "churned"]
    used += ["--accept", "single_feature:cancel_reason", "--strict-accept"]
    assert main(used) == 0


def test_summary_appends_a_markdown_table_with_accepted_findings(tmp_path: Path) -> None:
    train, test = _write(tmp_path, leak=True)
    summary = tmp_path / "summary.md"
    summary.write_text("earlier step\n")
    assert main([str(train), str(test), "--target", "churned", "--summary", str(summary)]) == 1
    args = [str(train), str(test), "--target", "churned", "--summary", str(summary)]
    assert main([*args, "--accept", "single_feature:cancel_reason"]) == 0
    text = summary.read_text()
    assert text.startswith("earlier step\n### leakcheck\n")
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    assert rows[0] == "| Status | Check | Column | Finding |"
    assert rows[1].startswith("| fails | single_feature | `cancel_reason` |")
    assert rows[3].startswith("| accepted | single_feature | `cancel_reason` |")


def test_summary_of_a_clean_split_and_cell_escaping(tmp_path: Path) -> None:
    from leakcheck.checks import Check, Finding, Report
    from leakcheck.cli import _markdown

    train, test = _write(tmp_path, leak=False)
    summary = tmp_path / "summary.md"
    assert main([str(train), str(test), "--target", "churned", "--summary", str(summary)]) == 0
    assert summary.read_text().endswith("No leakage found.\n")
    report = Report(10, 5, (Finding(Check.SINGLE_FEATURE, "a|b", 1.0, "x | y\nz"),))
    assert _markdown(report).splitlines()[-1] == "| fails | single_feature | `a\\|b` | x \\| y z |"


def test_the_summary_heading_counts_failing_and_accepted_findings() -> None:
    from leakcheck.checks import Check, Finding, Report
    from leakcheck.cli import _markdown

    one = Finding(Check.SINGLE_FEATURE, "a", 1.0, "x")
    two = Finding(Check.SINGLE_FEATURE, "b", 1.0, "y")
    lines = _markdown(Report(10, 5, (one,)), [two]).splitlines()
    assert lines[2] == "10 train rows, 5 test rows: 1 finding failing, 1 accepted."
    clean = _markdown(Report(10, 5, ())).splitlines()
    assert clean[2] == "10 train rows, 5 test rows: 0 findings failing, 0 accepted."


def test_the_summary_lists_stale_acceptances(tmp_path: Path) -> None:
    train, test = _write(tmp_path, leak=False)
    summary = tmp_path / "summary.md"
    args = [str(train), str(test), "--target", "churned", "--summary", str(summary)]
    assert main([*args, "--accept", "single_feature:cancel_reason"]) == 0
    text = summary.read_text()
    assert "No leakage found." in text
    assert text.endswith(
        "Acceptances that matched no finding, safe to remove:\n\n- `single_feature:cancel_reason`\n"
    )
