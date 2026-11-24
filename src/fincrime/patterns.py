"""Parse ``*_Patterns.txt``: the laundering attempts and the transactions each one contains.

The file is a sequence of blocks::

    BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
    <transaction in the *_Trans.csv format>
    ...
    END LAUNDERING ATTEMPT - FAN-OUT

separated by blank lines. Some typologies have no detail after the colon. The parser is strict:
a transaction outside a block, a block that is not closed or whose END names another typology,
or a line with the wrong number of fields raises an error naming the line.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from fincrime.schemas import TRANSACTIONS_RAW_COLUMNS

_BEGIN = re.compile(r"BEGIN LAUNDERING ATTEMPT - (?P<typology>[A-Z][A-Z-]*)(?::(?P<detail>.*))?")
_END = re.compile(r"END LAUNDERING ATTEMPT - (?P<typology>[A-Z][A-Z-]*)")


class PatternsFormatError(ValueError):
    """The patterns file does not follow the block format."""


@dataclass(frozen=True)
class PatternRow:
    attempt_id: int
    typology: str
    detail: str | None
    position: int
    fields: tuple[str, ...]

    def as_tuple(self) -> tuple:
        return (self.attempt_id, self.typology, self.detail, self.position, *self.fields)


def parse_patterns(lines: Iterable[str], source: str = "patterns") -> Iterator[PatternRow]:
    """Yield one row per (attempt, transaction), numbering attempts from 1 in file order.

    ``position`` is the transaction's 1-based place inside its attempt. The transaction fields
    are kept as published text, in the column order of ``TRANSACTIONS_RAW_COLUMNS``.
    """
    attempt_id = 0
    typology: str | None = None
    detail: str | None = None
    position = 0
    begin_line = 0
    for number, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        if begin := _BEGIN.fullmatch(line):
            if typology is not None:
                raise PatternsFormatError(
                    f"{source}:{number}: new attempt before the one at line {begin_line} ended"
                )
            attempt_id += 1
            typology = begin["typology"]
            detail = (begin["detail"] or "").strip() or None
            position = 0
            begin_line = number
        elif end := _END.fullmatch(line):
            if typology is None:
                raise PatternsFormatError(f"{source}:{number}: END without a BEGIN")
            if end["typology"] != typology:
                raise PatternsFormatError(
                    f"{source}:{number}: END {end['typology']} closes {typology} "
                    f"(line {begin_line})"
                )
            if position == 0:
                raise PatternsFormatError(f"{source}:{number}: attempt without transactions")
            typology = None
        else:
            if typology is None:
                raise PatternsFormatError(f"{source}:{number}: transaction outside an attempt")
            fields = tuple(field.strip() for field in line.split(","))
            if len(fields) != len(TRANSACTIONS_RAW_COLUMNS):
                raise PatternsFormatError(
                    f"{source}:{number}: expected {len(TRANSACTIONS_RAW_COLUMNS)} fields, "
                    f"found {len(fields)}"
                )
            position += 1
            yield PatternRow(attempt_id, typology, detail, position, fields)
    if typology is not None:
        raise PatternsFormatError(f"{source}: attempt at line {begin_line} is not closed")


def read_patterns(path: Path) -> list[PatternRow]:
    with path.open(encoding="utf-8") as handle:
        return list(parse_patterns(handle, source=path.name))
