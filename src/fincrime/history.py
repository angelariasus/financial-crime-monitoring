"""Account history over sliding time windows, as of each query time, with numpy.

``fincrime features`` describes the sender and the receiver of every transaction by what the
account did *before* the transaction: transfers sent and received, their US-dollar value,
distinct counterparties, banks and currencies, the share of ACH and the out-to-in value ratio,
over several windows. This module computes them for a batch of accounts at once; the Spark job
groups the rows by account bucket and calls ``account_history`` on each group.

**Visibility.** A query at minute ``t`` sees the account's events at minutes ``u`` with
``t - w <= u < t`` for a window of ``w`` minutes. Events at the same minute as the query are
not seen: the timestamps have minute resolution, so the data cannot say which of two transfers
of the same minute came first, and neither may describe the other. That is the tie rule of
every feature of the transaction model.

**Method.** Every account's events are sorted by time once. Sums and counts over a window are
differences of cumulative sums found by binary search, ``O((n + q) log n)``, so an account with
hundreds of thousands of transfers costs no more per row than a quiet one (a sliding window
frame in Spark recomputes every frame, ``O(n * k)``).

**Exact dollar sums.** A difference of two running sums in floating point is not exact: its
rounding depends on every value summed before, other accounts' and later rows' included, so a
row added after ``t`` could move a window sum at ``t``. Dollar values are therefore summed as
integers: every amount is held as a whole number of ``2**-FIXED_POINT_BITS`` dollars (rounded to
the nearest, ties to even; for any amount above 0.0005 dollars that is the amount itself), the
running sums of those integers are exact in any order, and a window's sum is its exact integer
rounded once to the nearest double. The online state (``fincrime.stream_state``) sums the same
way, so both give the same double for the same window.

Distinct counts use the same search. An event of key ``x`` (a counterparty, say) at minute
``u`` is the latest visible occurrence of ``x`` for exactly the queries at ``t`` with
``u < t <= next(u)``, where ``next(u)`` is the next minute with an event of ``x``; it is inside
the window when ``t <= u + w``. So the number of distinct keys in the window at ``t`` is the
number of intervals ``(u, min(next(u), u + w)]`` that contain ``t``: the starts before ``t``
minus the ends before ``t``, two binary searches.
"""

import math
from collections.abc import Mapping

import numpy as np

# Window name -> length in minutes.
WINDOWS: dict[str, int] = {"1h": 60, "6h": 360, "24h": 1_440, "3d": 4_320, "7d": 10_080}

# Per window: transfers and USD sent and received, distinct receivers paid and senders paid by,
# distinct counterparty banks and own-side currencies (either direction), the share of ACH
# among the transfers, and the value sent over the value received.
WINDOW_FEATURES = (
    "out_n",
    "out_usd",
    "in_n",
    "in_usd",
    "out_cp",
    "in_cp",
    "banks",
    "ccys",
    "ach_share",
    "pass_ratio",
)
# Over the whole visible past: minutes since the previous transfer and since the first one, and
# how many transfers there were.
LIFETIME_FEATURES = ("gap_min", "age_min", "prior_n")


# Dollar amounts are summed as integer multiples of 2**-FIXED_POINT_BITS dollars.
FIXED_POINT_BITS = 64
_LOW_MASK = (1 << FIXED_POINT_BITS) - 1


def fixed(usd: float) -> int:
    """``usd`` as an integer number of ``2**-FIXED_POINT_BITS`` dollars (nearest, ties to even)."""
    return round(math.ldexp(usd, FIXED_POINT_BITS))


def unfixed(value: int) -> float:
    """The double nearest to ``value`` fixed-point dollars (ties to even)."""
    return math.ldexp(float(value), -FIXED_POINT_BITS)


def split_fixed(value: int) -> tuple[int, int]:
    """A non-negative fixed-point value as (whole dollars, the fraction's 64 bits), the two
    machine words the online state stores it in."""
    return value >> FIXED_POINT_BITS, value & _LOW_MASK


def fixed_array(usd: np.ndarray) -> np.ndarray:
    """``fixed`` of every value, as an object array of Python integers."""
    scaled = np.rint(np.ldexp(np.asarray(usd, dtype=np.float64), FIXED_POINT_BITS))
    out = np.empty(len(scaled), dtype=object)
    out[:] = [int(x) for x in scaled.tolist()]
    return out


def unfixed_array(values: np.ndarray) -> np.ndarray:
    """``unfixed`` of every integer of an object array, as doubles."""
    return np.ldexp(
        np.fromiter((float(v) for v in values), dtype=np.float64, count=len(values)),
        -FIXED_POINT_BITS,
    )


def _running(values: np.ndarray) -> np.ndarray:
    """Exact running sums of fixed-point integers, with a leading zero."""
    out = np.empty(len(values) + 1, dtype=object)
    out[0] = 0
    if len(values):
        out[1:] = np.cumsum(values)
    return out


def prior_sums(
    keys: np.ndarray,
    minutes: np.ndarray,
    usd: np.ndarray,
    q_keys: np.ndarray,
    q_minutes: np.ndarray,
) -> np.ndarray:
    """Per query ``(key, minute)``: the exact sum of ``usd`` over the events of the same key at
    earlier minutes (0 when there are none), as doubles. Keys are any integers."""
    if len(q_keys) == 0:
        return np.zeros(0, dtype=np.float64)
    e_key = np.asarray(keys, dtype=np.int64)
    q_key = np.asarray(q_keys, dtype=np.int64)
    _, inverse = np.unique(np.concatenate([e_key, q_key]), return_inverse=True)
    e_id, q_id = inverse[: len(e_key)], inverse[len(e_key) :]
    e_t = np.asarray(minutes, dtype=np.int64)
    q_t = np.asarray(q_minutes, dtype=np.int64)
    origin = min(e_t.min(initial=q_t.min()), q_t.min())
    span = int(max(e_t.max(initial=origin), q_t.max())) - origin + 2
    e_comp = e_id * span + (e_t - origin + 1)
    order = np.argsort(e_comp, kind="stable")
    sorted_keys = e_comp[order]
    running = _running(fixed_array(np.asarray(usd, dtype=np.float64)[order]))
    upper = np.searchsorted(sorted_keys, q_id * span + (q_t - origin + 1), side="left")
    lower = np.searchsorted(sorted_keys, q_id * span, side="left")
    return unfixed_array(running[upper] - running[lower])


def feature_names(windows: Mapping[str, int] = WINDOWS) -> list[str]:
    names = [f"{f}_{w}" for w in windows for f in WINDOW_FEATURES]
    return [*names, *LIFETIME_FEATURES]


def _sorted_keys(account: np.ndarray, minute: np.ndarray, span: int) -> np.ndarray:
    return account * span + minute


def _distinct_counts(
    account: np.ndarray,
    key: np.ndarray,
    minute: np.ndarray,
    query: np.ndarray,
    span: int,
    windows: Mapping[str, int],
) -> dict[str, np.ndarray]:
    """Distinct ``key`` values per window for every query (composite ``account * span + t``)."""
    if len(account) == 0:
        return {w: np.zeros(len(query), dtype=np.int64) for w in windows}
    order = np.lexsort((minute, key, account))
    a, k, t = account[order], key[order], minute[order]
    first = np.ones(len(a), dtype=bool)
    first[1:] = (a[1:] != a[:-1]) | (k[1:] != k[:-1]) | (t[1:] != t[:-1])
    a, k, t = a[first], k[first], t[first]
    following = np.full(len(a), np.iinfo(np.int64).max // 4, dtype=np.int64)
    same = (a[1:] == a[:-1]) & (k[1:] == k[:-1])
    following[:-1][same] = t[1:][same]
    starts = np.sort(_sorted_keys(a, t, span))
    before = np.searchsorted(starts, query, side="left")
    counts = {}
    for name, length in windows.items():
        ends = np.sort(_sorted_keys(a, np.minimum(following, t + length), span))
        counts[name] = before - np.searchsorted(ends, query, side="left")
    return counts


def account_history(
    events: Mapping[str, np.ndarray],
    queries: Mapping[str, np.ndarray],
    windows: Mapping[str, int] = WINDOWS,
) -> dict[str, np.ndarray]:
    """History features of each query ``(account, minute)``.

    ``events`` holds one row per transfer end: ``account``, ``minute`` (integer minutes),
    ``outgoing`` (bool: the account sent it), ``counterparty``, ``bank`` (the counterparty's),
    ``currency`` (the account's side; any integer code), ``usd`` and ``ach`` (bool); dollar sums
    are exact (see the module's notes). ``queries``
    holds ``account`` and ``minute``. Accounts and keys are any integers. Returns one float32
    array per name of ``feature_names(windows)``, aligned with the queries; ratios with a zero
    denominator and gaps of an account with no visible past are NaN.
    """
    q_account = np.asarray(queries["account"], dtype=np.int64)
    q_minute = np.asarray(queries["minute"], dtype=np.int64)
    e_account = np.asarray(events["account"], dtype=np.int64)
    e_minute = np.asarray(events["minute"], dtype=np.int64)
    outgoing = np.asarray(events["outgoing"], dtype=bool)
    usd = fixed_array(np.asarray(events["usd"], dtype=np.float64))
    ach = np.asarray(events["ach"], dtype=bool)
    longest = max(windows.values())
    n_queries = len(q_account)
    if n_queries == 0:
        return {name: np.zeros(0, dtype=np.float32) for name in feature_names(windows)}

    # Dense account ids shared by events and queries, and minutes shifted so that a window's
    # lower edge never reaches below zero: composite keys then never cross accounts.
    ids, inverse = np.unique(np.concatenate([e_account, q_account]), return_inverse=True)
    del ids
    e_id, q_id = inverse[: len(e_account)], inverse[len(e_account) :]
    origin = min(e_minute.min(initial=q_minute.min()), q_minute.min())
    e_t = e_minute - origin + longest + 1
    q_t = q_minute - origin + longest + 1
    span = int(max(e_t.max(initial=0), q_t.max())) + longest + 2
    query = _sorted_keys(q_id, q_t, span)

    out: dict[str, np.ndarray] = {}
    sums: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for side, mask in (("out", outgoing), ("in", ~outgoing)):
        order = np.argsort(_sorted_keys(e_id[mask], e_t[mask], span), kind="stable")
        keys = _sorted_keys(e_id[mask], e_t[mask], span)[order]
        cumulative = _running(usd[mask][order])
        upper = np.searchsorted(keys, query, side="left")
        sums[side] = {}
        for name, length in windows.items():
            lower = np.searchsorted(keys, query - length, side="left")
            total = unfixed_array(cumulative[upper] - cumulative[lower])
            sums[side][name] = (upper - lower, total)

    all_order = np.argsort(_sorted_keys(e_id, e_t, span), kind="stable")
    all_keys = _sorted_keys(e_id, e_t, span)[all_order]
    ach_cumulative = np.concatenate([[0], np.cumsum(ach[all_order].astype(np.int64))])
    all_upper = np.searchsorted(all_keys, query, side="left")

    counterparty = np.asarray(events["counterparty"], dtype=np.int64)
    distinct = {
        "out_cp": _distinct_counts(
            e_id[outgoing], counterparty[outgoing], e_t[outgoing], query, span, windows
        ),
        "in_cp": _distinct_counts(
            e_id[~outgoing], counterparty[~outgoing], e_t[~outgoing], query, span, windows
        ),
        "banks": _distinct_counts(
            e_id, np.asarray(events["bank"], dtype=np.int64), e_t, query, span, windows
        ),
        "ccys": _distinct_counts(
            e_id, np.asarray(events["currency"], dtype=np.int64), e_t, query, span, windows
        ),
    }

    with np.errstate(divide="ignore", invalid="ignore"):
        for name, length in windows.items():
            out_n, out_usd = sums["out"][name]
            in_n, in_usd = sums["in"][name]
            all_lower = np.searchsorted(all_keys, query - length, side="left")
            total = all_upper - all_lower
            ach_n = ach_cumulative[all_upper] - ach_cumulative[all_lower]
            values = {
                "out_n": out_n,
                "out_usd": out_usd,
                "in_n": in_n,
                "in_usd": in_usd,
                "out_cp": distinct["out_cp"][name],
                "in_cp": distinct["in_cp"][name],
                "banks": distinct["banks"][name],
                "ccys": distinct["ccys"][name],
                "ach_share": np.where(total > 0, ach_n / total, np.nan),
                "pass_ratio": np.where(in_usd > 0, out_usd / in_usd, np.nan),
            }
            for feature in WINDOW_FEATURES:
                out[f"{feature}_{name}"] = values[feature].astype(np.float32)

        first = np.searchsorted(all_keys, q_id * span, side="left")
        prior = all_upper - first
        sorted_t = e_t[all_order]
        seen = prior > 0
        previous = np.where(seen, sorted_t[np.maximum(all_upper - 1, 0)], 0)
        earliest = np.where(seen, sorted_t[np.minimum(first, max(len(sorted_t) - 1, 0))], 0)
        out["gap_min"] = np.where(seen, q_t - previous, np.nan).astype(np.float32)
        out["age_min"] = np.where(seen, q_t - earliest, np.nan).astype(np.float32)
        out["prior_n"] = prior.astype(np.float32)
    return out
