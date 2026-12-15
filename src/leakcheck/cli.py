"""``leakcheck TRAIN TEST --target COLUMN``: report leakage between two files.

Exit status 0 means no findings, 1 means at least one finding, 2 means the input could
not be checked. That makes it usable as a CI step after a split is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from leakcheck import __version__
from leakcheck.checks import Check, Finding, LeakcheckError, Report, align, check


def read_table(path: Path) -> pa.Table:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pq.read_table(path)
    if suffix in {".csv", ".tsv"}:
        options = pacsv.ParseOptions(delimiter="\t" if suffix == ".tsv" else ",")
        return pacsv.read_csv(path, parse_options=options)
    raise LeakcheckError(f"{path}: expected a .csv, .tsv or .parquet file")


def _text(report: Report) -> str:
    lines = [f"leakcheck: {report.train_rows} train rows, {report.test_rows} test rows"]
    if report.clean:
        lines.append("no leakage found")
    for finding in report.findings:
        lines.append(f"[{finding.check.value}] {finding.detail}")
    return "\n".join(lines)


def _json(report: Report) -> str:
    return json.dumps(
        {
            "train_rows": report.train_rows,
            "test_rows": report.test_rows,
            "findings": [
                {
                    "check": f.check.value,
                    "column": f.column,
                    "value": round(f.value, 6),
                    "detail": f.detail,
                }
                for f in report.findings
            ],
        },
        indent=2,
    )


def _escape(text: str, *, in_property: bool = False) -> str:
    """Escape text for a GitHub Actions workflow command, which is one line and uses
    ``%``, ``:`` and ``,`` as syntax."""
    out = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return out.replace(":", "%3A").replace(",", "%2C") if in_property else out


def _github(report: Report) -> str:
    """One ``::error`` workflow command per finding, so that a run inside GitHub Actions
    shows each finding as an annotation on the job and the pull request. The plain
    summary line comes first and is ordinary log output."""
    lines = [f"leakcheck: {report.train_rows} train rows, {report.test_rows} test rows"]
    if report.clean:
        lines.append("no leakage found")
    for finding in report.findings:
        title = f"leakcheck {finding.check.value}"
        if finding.column is not None:
            title += f" ({finding.column})"
        lines.append(f"::error title={_escape(title, in_property=True)}::{_escape(finding.detail)}")
    return "\n".join(lines)


def _cell(text: str) -> str:
    """Text that stays inside one Markdown table cell."""
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _markdown(
    report: Report,
    accepted: Sequence[Finding] = (),
    stale: Sequence[tuple[Check, str | None]] = (),
) -> str:
    """The report as a Markdown section, for a pull request comment or the job summary
    that GitHub Actions shows on the run page (the file named by
    ``$GITHUB_STEP_SUMMARY``). Accepted findings are listed too, marked as such, so a
    reviewer sees what was waved through and not only what failed."""
    lines = [
        "### leakcheck",
        "",
        f"{report.train_rows:,} train rows, {report.test_rows:,} test rows: "
        f"{_plural(len(report.findings), 'finding')} failing, {len(accepted)} accepted.",
        "",
    ]
    if report.clean and not accepted:
        lines.append("No leakage found.")
    else:
        lines += ["| Status | Check | Column | Finding |", "|---|---|---|---|"]
        rows = [("fails", f) for f in report.findings] + [("accepted", f) for f in accepted]
        for status, finding in rows:
            column = "" if finding.column is None else f"`{_cell(finding.column)}`"
            lines.append(
                f"| {status} | {finding.check.value} | {column} | {_cell(finding.detail)} |"
            )
    if stale:
        lines += ["", "Acceptances that matched no finding, safe to remove:", ""]
        lines += [f"- `{check.value}:{column}`" for check, column in stale]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leakcheck", description="Find data leakage in a train/test split."
    )
    parser.add_argument("train", type=Path, help="training rows (.csv, .tsv or .parquet)")
    parser.add_argument("test", type=Path, help="test rows, same columns")
    parser.add_argument("--target", required=True, help="the column being predicted")
    parser.add_argument(
        "--entity",
        action="append",
        default=[],
        help="a column whose values should not be on both sides (repeatable)",
    )
    parser.add_argument("--time", help="the column the split was made on, for a time split")
    parser.add_argument(
        "--ignore", action="append", default=[], help="a column to leave out (repeatable)"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the report as JSON")
    output.add_argument(
        "--github",
        action="store_true",
        help="print each finding as a GitHub Actions error annotation",
    )
    parser.add_argument(
        "--accept",
        action="append",
        default=[],
        metavar="CHECK:COLUMN",
        help="a finding that has been looked at and is fine, such as after_row_time:booked_on; "
        "it is still printed, marked accepted, and no longer fails the run (repeatable)",
    )
    parser.add_argument(
        "--accept-file",
        type=Path,
        metavar="PATH",
        help="a file of accepted findings, one CHECK:COLUMN per line, each followed by "
        "# and the reason it is fine; a line without a reason is refused",
    )
    parser.add_argument(
        "--strict-accept",
        action="store_true",
        help="fail the run when an acceptance matches no finding, so stale ones cannot "
        "pile up unnoticed in an acceptance file",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        metavar="PATH",
        help="also append the report as a Markdown table to PATH, such as "
        "$GITHUB_STEP_SUMMARY, accepted findings included",
    )
    parser.add_argument("--version", action="version", version=f"leakcheck {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        train, test = align(read_table(args.train), read_table(args.test))
        report = check(
            train,
            test,
            target=args.target,
            entities=args.entity,
            time=args.time,
            ignore=args.ignore,
        )
    except (LeakcheckError, OSError, pa.ArrowInvalid) as error:
        print(f"leakcheck: {error}", file=sys.stderr)
        return 2
    try:
        accepted = _accepted(args.accept)
        if args.accept_file is not None:
            accepted |= _accepted(_accept_file(args.accept_file))
    except LeakcheckError as error:
        print(f"leakcheck: {error}", file=sys.stderr)
        return 2
    kept = tuple(f for f in report.findings if (f.check, f.column) not in accepted)
    waved = [f for f in report.findings if (f.check, f.column) in accepted]
    report = Report(report.train_rows, report.test_rows, kept)
    if args.json:
        print(_json(report))
    else:
        print(_github(report) if args.github else _text(report))
    found = {(f.check, f.column) for f in waved}
    stale = sorted(accepted - found, key=lambda pair: (pair[0].value, pair[1] or ""))
    if args.summary is not None:
        try:
            with args.summary.open("a", encoding="utf-8") as summary:
                summary.write(_markdown(report, waved, stale))
        except OSError as error:
            print(f"leakcheck: {error}", file=sys.stderr)
            return 2
    # Accepted findings and stale acceptances go to stderr, so the JSON on stdout stays
    # one document and nothing accepted disappears from the log.
    for finding in waved:
        print(f"accepted [{finding.check.value}] {finding.detail}", file=sys.stderr)
    for check_kind, column in stale:
        print(
            f"leakcheck: --accept {check_kind.value}:{column} matched no finding; remove it",
            file=sys.stderr,
        )
    if not report.clean:
        return 1
    return 1 if stale and args.strict_accept else 0


def _accept_file(path: Path) -> list[str]:
    """The ``CHECK:COLUMN`` entries of an acceptance file.

    Each entry must carry a reason after ``#``. On the command line an acceptance is a
    decision someone just made; in a file it outlives that person, and the reason is the
    only thing that lets the next reader tell a judgement from a silenced warning.
    Blank lines and lines that are only a comment are skipped.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise LeakcheckError(f"cannot read {path}: {error.strerror or error}") from None
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        entry, _, reason = line.partition("#")
        if not entry.strip():
            continue
        if not reason.strip():
            raise LeakcheckError(
                f"{path} line {number}: {entry.strip()} has no reason; write one after #"
            )
        entries.append(entry.strip())
    return entries


def _accepted(values: Sequence[str]) -> set[tuple[Check, str]]:
    """Parse ``CHECK:COLUMN`` pairs. A finding is accepted one column at a time: there is
    no way to switch a whole check off, because that would also hide findings nobody
    has looked at yet."""
    known = {check.value: check for check in Check}
    pairs = set()
    for value in values:
        name, _, column = value.partition(":")
        if name not in known or not column:
            raise LeakcheckError(
                f"--accept {value!r} is not CHECK:COLUMN; checks are {', '.join(sorted(known))}"
            )
        pairs.add((known[name], column))
    return pairs


if __name__ == "__main__":
    sys.exit(main())
