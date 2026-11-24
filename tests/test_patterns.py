import pytest

from fincrime.patterns import PatternsFormatError, parse_patterns

ROW_A = "2030/01/01 01:00,0012,10000A030,0034,10000A010,10.00,Euro,10.00,Euro,ACH,1"
ROW_B = "2030/01/01 02:00,0034,10000A010,0056,10000A050,9.50,Euro,9.50,Euro,ACH,1"


def lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def test_parses_attempts_in_file_order_with_typology_and_detail():
    text = f"""\
BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops
{ROW_A}
{ROW_B}
END LAUNDERING ATTEMPT - CYCLE

BEGIN LAUNDERING ATTEMPT - SCATTER-GATHER
{ROW_B}
END LAUNDERING ATTEMPT - SCATTER-GATHER
"""
    rows = list(parse_patterns(lines(text)))

    assert [(r.attempt_id, r.typology, r.detail, r.position) for r in rows] == [
        (1, "CYCLE", "Max 2 hops", 1),
        (1, "CYCLE", "Max 2 hops", 2),
        (2, "SCATTER-GATHER", None, 1),
    ]
    assert rows[0].fields == tuple(ROW_A.split(","))
    assert rows[0].as_tuple()[:4] == (1, "CYCLE", "Max 2 hops", 1)
    assert len(rows[0].as_tuple()) == 4 + 11


def test_handles_windows_line_endings_and_missing_final_newline():
    text = f"BEGIN LAUNDERING ATTEMPT - FAN-IN:  Max 1-degree Fan-In\r\n{ROW_A}\r\n"
    text += "END LAUNDERING ATTEMPT - FAN-IN"
    rows = list(parse_patterns(lines(text)))
    assert [r.detail for r in rows] == ["Max 1-degree Fan-In"]
    assert rows[0].fields[-1] == "1"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{ROW_A}\n", "outside an attempt"),
        (f"BEGIN LAUNDERING ATTEMPT - STACK\n{ROW_A}\n", "not closed"),
        (
            f"BEGIN LAUNDERING ATTEMPT - STACK\n{ROW_A}\nEND LAUNDERING ATTEMPT - CYCLE\n",
            "closes STACK",
        ),
        ("END LAUNDERING ATTEMPT - STACK\n", "END without a BEGIN"),
        (
            "BEGIN LAUNDERING ATTEMPT - STACK\nBEGIN LAUNDERING ATTEMPT - CYCLE\n",
            "before the one at line 1 ended",
        ),
        ("BEGIN LAUNDERING ATTEMPT - STACK\nEND LAUNDERING ATTEMPT - STACK\n", "without"),
        (
            "BEGIN LAUNDERING ATTEMPT - STACK\n2030/01/01 01:00,0012,10000A030\n",
            "expected 11 fields, found 3",
        ),
    ],
)
def test_rejects_malformed_files(text, message):
    with pytest.raises(PatternsFormatError, match=message):
        list(parse_patterns(lines(text), source="sample.txt"))
