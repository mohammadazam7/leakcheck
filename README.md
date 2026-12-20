# leakcheck

Find data leakage in a train/test split before you trust the score.

```bash
leakcheck train.csv test.csv --target churned --entity customer_id --time month
```

```text
leakcheck: 1600 train rows, 400 test rows
[single_feature] cancel_reason alone scores 1.000 (test balanced accuracy of mapping each value to its usual target); check whether it is known before the prediction is made
[entity_overlap] 282 values of customer_id (93.7% of those in test) have rows on both sides; the model is tested partly on entities it has seen
[time] 1600 training rows (100.0%) are dated at or after the first test row (2026-01-01 00:00:00); the split does not keep the future out of training
```

That is the output on a made-up churn data set split the careless way
(`python examples/make_churn_split.py out/` writes it). Any model trained on that split
would score well and then disappoint: it can read the answer from a field filled in
after the customer left, it has already seen most test customers, and it learned from
months that come after the test period.

> The checks come from
> [ml-research-agent](https://github.com/mohammadazam7/ml-research-agent), where they run
> before any model is trained; this package makes them usable on any split.

## Try it in your browser

[![The playground: three findings on the careless split, with the leaking columns marked](docs/images/playground.png)](https://mohammadazam7.github.io/leakcheck/)

The [playground](https://mohammadazam7.github.io/leakcheck/) runs this package in the
page, on Pyodide, with nothing to install. It opens on the careless split above, has a
careful split of the same rows to compare, and checks two CSV files of your own without
sending them anywhere. The source is in [`playground/`](playground/).

## Install

```bash
pip install git+https://github.com/mohammadazam7/leakcheck@v1.0.0
```

Python 3.11 or later. The only dependency is pyarrow.

## What it looks for

| Check | What it means |
|---|---|
| `single_feature` | One column on its own predicts the target almost perfectly on the test rows (0.98 balanced accuracy or more, using a rule learned on the training rows only). Usually the target recorded another way. A column that is empty exactly when the target is 0 counts too. |
| `row_overlap` | Test rows that also appear in training, identical in every column: the same record copied to both sides. |
| `entity_overlap` | Values of an `--entity` column, such as a customer or patient ID, with rows on both sides. |
| `time` | With `--time`, training rows dated at or after the first test row, and other date columns holding values later than that in training rows. |
| `after_row_time` | With `--time`, another date column that is later than the row's own time in at least half of the rows: a follow-up date, a closing date. It need not predict anything to matter, because it would not exist when a prediction is made. A date known in advance, such as a booked appointment, is flagged too, so treat it as a prompt to check. |

Every finding says what was measured, so you can decide whether it is a real leak or a
feature that is legitimately that strong. Exit status is 0 with no findings, 1 with
findings and 2 when the files could not be checked, so it can run as a CI step after a
split is written. `--json` prints the report for other tools, and `--ignore COLUMN`
leaves a column out once you have decided it is fine.

## In a test suite

```python
from leakcheck.testing import assert_no_leakage


def test_the_training_split_does_not_leak():
    train, test = make_split()
    assert_no_leakage(train, test, target="churned", entities=["customer_id"])
```

`train` and `test` can be pandas DataFrames or Arrow tables. A leaky split fails the
test with every finding in the message. For the report itself, call
`leakcheck.checks.check` with Arrow tables.

## Accepting a finding

Some findings are real and fine: a booked appointment date is later than the row's own
time and is known in advance. Once someone has looked, say so on the command line:

```bash
leakcheck train.parquet test.parquet --target churned --time seen_at --accept after_row_time:booked_on
```

The finding is still printed, marked accepted, and no longer fails the run. Acceptance
is one check on one column. There is no switch for a whole check, because that would
also hide findings nobody has looked at. An `--accept` that matches nothing is reported
so that stale ones get removed, and with `--strict-accept` it fails the run, which keeps
an acceptance file from filling up with entries nobody needs.

Acceptances that should last go in a file, one per line, each with its reason:

```text
# accepted.txt
after_row_time:booked_on   # appointments are booked ahead, checked with the clinic team
```

`--accept-file accepted.txt` reads it. An entry without a reason is refused: in a file
an acceptance outlives the person who made it, and the reason is what lets the next
reader tell a judgement from a silenced warning.

## In GitHub Actions

With `--github`, each finding is printed as an error annotation, so it shows on the job
summary and on the pull request, and the step fails because the exit status is 1:

```yaml
- run: pip install git+https://github.com/mohammadazam7/leakcheck@v1.0.0
- run: leakcheck data/train.parquet data/test.parquet --target churned --entity customer_id --github
```

`--summary "$GITHUB_STEP_SUMMARY"` also appends the report as a Markdown table to the
run's summary page, with accepted findings listed and marked, so a reviewer sees what
was waved through as well as what failed. Each row has a status (`fails` or
`accepted`), the check, the column and the same finding text as the plain output.
Acceptances that matched no finding are listed under the table as safe to remove, since
the run's summary page does not show what leakcheck writes to standard error.
This repository's own CI runs it on the made-up churn split above, where finding the
planted leaks is the pass, so every run's summary page shows the table.

## Status

Version 1.0.0. The checks, accepting findings from the command line or a file, the
GitHub Actions annotations, the job summary and the browser playground are complete and
tested in CI on Python 3.11 to 3.13. The command-line options and the JSON output follow
semantic versioning from here.

## Limits

- It finds leaks that show up in the data. A feature computed from the future that is
  not strongly predictive on its own is only caught when it is a date and `--time` is
  given (`after_row_time`); a count or an amount filled in afterwards is not.
- The single-feature check looks at one column at a time; a leak spread across two
  columns that only reveal the target together is missed.
- Columns are classified from their types: strings that are almost all distinct are
  treated as identifiers and skipped.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

## License

MIT
