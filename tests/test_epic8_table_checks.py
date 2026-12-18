"""Arithmetic cross-checks handed to the answer model (Financial.pdf Q10: discrepancies neither model found)."""

from __future__ import annotations

from src.qa.table_checks import table_checks

ANNEX_BALANCES = """| £m | 2024-25 Heritage B&B | 2024-25 Heritage NRAM | 2024-25 Unfunded & PMI | 2024-25 Total |
| --- | --- | --- | --- | --- |
| Present value of defined benefit obligations | (593.3) | (297.9) | 13.6 | (891.2) |
| Fair value of defined benefit assets | 839.4 | 416.1 | - | 1,255.5 |"""
SUMMARY = """| £'m | 2024-25 Funded | 2024-25 Other* | 2024-25 Total |
| --- | --- | --- | --- |
| Present value of defined benefit obligations | (891.2) | (13.6) | (904.8) |
| Fair value of defined benefit assets | 1,255.5 | – | 1,255.5 |"""
NOTE = """| In £m | Departmental Group 2024-25 |
| --- | --- |
| Balance at 1 April | 1,424 |
| Interest income | 67 |
| Remeasurements: |  |
| – Return on plan assets | (153) |
| Benefits paid from plan | (54) |
| Balance at 31 March | 1,284 |"""
COSTS = """| In £m | 2024-25 Group |
| --- | --- |
| Interest expense | 8 |
| Interest element of leases | 1 |
| Total | 9 |"""


def test_checks_report_sign_errors_mismatched_items_and_broken_roll_forwards() -> None:
    checks = table_checks([{"alias": "[T1]", "markdown_text": ANNEX_BALANCES},
                           {"alias": "[T2]", "markdown_text": SUMMARY},
                           {"alias": "[T3]", "markdown_text": NOTE},
                           {"alias": "[T4]", "markdown_text": COSTS}])
    text = "\n".join(checks)
    # the Unfunded column's obligation is printed positive: the parts no longer add up to the Total column
    assert "[T1] 'Present value of defined benefit obligations'" in text and "= -877.6" in text
    # the same item, same year, two amounts in two tables
    assert "'present value of defined benefit obligations' (2024-25) differs" in text and "(891.2) [T1]" in text
    # both tables print the same fair value of assets, so a different scope cannot explain the obligations gap
    assert "[T1] and [T2] agree on 'fair value of defined benefit assets' (2024-25)" in text
    # 1,424 + 67 - 153 - 54 = 1,284 checks; a heading row ('Remeasurements:') is not a movement
    assert "[T3]" not in text
    assert "'fair value of defined benefit assets' (2024-25) differs" not in text  # same figure in both tables
    assert checks[-1].endswith("checked agree.") and len(checks) == 3


def test_tables_with_unnamed_columns_are_not_checked() -> None:
    shifted = """| £'m | 2024-25 Funded | 2024-25 Other | 2024-25 Total | col_5 |
| --- | --- | --- | --- | --- |
| Total credit recognised in the Income Statement |  | 10.8 | (0.7) | 10.1 |"""
    assert table_checks([{"alias": "[T1]", "markdown_text": shifted}]) == []
