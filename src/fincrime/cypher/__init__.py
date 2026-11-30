"""The investigation graph's Cypher queries, one ``.cypher`` file each.

Each file starts with comment lines that describe it and list its parameters. Parameters are
passed to the driver; the only text substituted is ``{{hops}}``, the upper bound of a
quantified path pattern, which Cypher does not take as a parameter: ``query()`` accepts it
only as a whole number in a fixed range.
"""

from functools import cache
from importlib import resources

MAX_HOPS = 6


@cache
def source(name: str) -> str:
    """The text of ``<name>.cypher``."""
    return resources.files(__name__).joinpath(f"{name}.cypher").read_text(encoding="utf-8")


def query(name: str, *, hops: int | None = None) -> str:
    """The query ``name``, with ``{{hops}}`` set when it has one."""
    text = source(name)
    if "{{hops}}" in text:
        if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= MAX_HOPS:
            raise ValueError(f"{name} needs hops, a whole number from 1 to {MAX_HOPS}")
        text = text.replace("{{hops}}", str(hops))
    return text


def statements(name: str) -> list[str]:
    """The statements of a file of several (``schema``), without their comments."""
    lines = [line for line in source(name).splitlines() if not line.lstrip().startswith("//")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


NAMES = (
    "account",
    "account_search",
    "accounts_of",
    "case",
    "case_subgraph",
    "counts",
    "cycles",
    "fan",
    "money_paths",
    "neighbourhood_hop",
    "queue",
    "queue_days",
    "schema",
    "shared_counterparties",
    "stream_alerts",
    "upsert_stream_alerts",
)
