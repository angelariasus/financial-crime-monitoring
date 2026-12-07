"""The online state of the transaction features: one transfer at a time, without Spark.

``fincrime stream-score`` keeps, for every account, what the batch job ``fincrime features``
computes over the whole table, and updates it as each transfer arrives. The state machine is
this module: it knows nothing of Kafka, so the tests drive it directly with made-up rows and
compare it with the batch features of the same rows.

**Ordering and the tie rule.** Transfers arrive in event-time order (one partition, see
``fincrime.stream_kafka``). A transfer at minute ``t`` may see only rows strictly before ``t``
(``fincrime.features``): the state is frozen at the start of each minute. Every transfer is
described on arrival against that frozen state, and its own update is held in a buffer until a
transfer of a later minute arrives, when the whole minute is applied. Scoring therefore waits
for nothing; the state lags the stream by at most one minute.

**What is computed online, exactly.**

* *own*: the transfer's fields;
* *history* of both ends over the windows of ``history.WINDOWS``: per account, its transfers of
  the last seven days in time order with running sums (window sums are differences of running
  sums found by binary search; dollar sums are exact, in the fixed point of
  ``fincrime.history``, so they equal the batch's bit for bit), distinct counts by scanning the
  window for quiet accounts and, for busy ones (more than ``BUSY_EVENTS`` live transfers), by an
  incremental structure that keeps each key's latest minute and expires keys as windows slide;
  the lifetime count, first and last minute are kept for ever;
* *pair*: per directed pair, the count, exact dollar value and last minute of its transfers;
* *pattern*: two-step paths through the ends in the last ``pattern_window_min`` minutes, from the
  ends' own transfers and those of the accounts that paid the sender (gather);
* the *transaction rules* (``rule_<id>`` flags) at their permissive thresholds, and the same
  rules at their configured thresholds for the alerts.

**What is served from batch** (``SideTables``, written by ``fincrime stream-prepare``), as a bank's
nightly batch would publish it: the US-dollar rate of each currency and day, the high-degree
segment (from the train split), each day's snapshot graph metrics (published at midnight; they
only use earlier days) and the account scenarios' rule candidates, each usable from the minute
its daily evaluation point ends.
"""

import bisect
import json
import math
from array import array
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from fincrime import history
from fincrime.graph_features import METRICS

# A quiet account's distinct counts and patterns are computed by scanning its window; past this
# many live transfers the account keeps incremental structures instead.
BUSY_EVENTS = 64
# Event arrays are compacted once this many expired transfers lead them.
COMPACT_MIN = 64
OWN_NAMES = (
    "amount_usd",
    "log_amount_usd",
    "payment_format",
    "payment_currency",
    "receiving_currency",
    "cross_bank",
    "cross_currency",
    "self_transfer",
    "hour",
    "weekday",
    "round_100",
    "round_1000",
    "whole_amount",
)
PAIR_NAMES = (
    "pair_prior_n",
    "pair_prior_usd",
    "pair_gap_min",
    "pair_reverse_n",
    "pair_reverse_gap_min",
)
PATTERN_NAMES = ("cycle2_n", "cycle3_n", "sg_paths_n", "sg_gather_n")
ENDS = ("s", "r")
NAN = float("nan")
_EPOCH = datetime(1970, 1, 1)
_FIXED_BITS = history.FIXED_POINT_BITS
unfixed = history.unfixed
# Packed transfer end: counterparty << 32 | bank << 7 | (currency + 1) << 2 | ach << 1 | out.
_BANK_LIMIT = 1 << 25
_ACCOUNT_LIMIT = 1 << 31


class StreamStateError(RuntimeError):
    """The state cannot be built (a spec or side table that does not fit, a value out of range)."""


class Transfer(NamedTuple):
    """One transfer as it arrives: the published fields, amounts as decimal strings."""

    transaction_id: str
    timestamp: str  # "YYYY-MM-DDTHH:MM" (minute resolution, UTC)
    sender_bank_id: int
    sender_account: str
    receiver_bank_id: int
    receiver_account: str
    amount_paid: str
    payment_currency: str
    amount_received: str
    receiving_currency: str
    payment_format: str


def minute_of(timestamp: str) -> int:
    """Whole minutes since the epoch of a ``YYYY-MM-DDTHH:MM[:SS]`` UTC timestamp."""
    moment = datetime.fromisoformat(timestamp)
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return int((moment - _EPOCH).total_seconds()) // 60


def day_of(minute: int) -> date:
    return (_EPOCH + timedelta(minutes=minute)).date()


_DAYS: dict[int, date] = {}


def _day(minute: int) -> date:
    """``day_of`` through a cache of whole days."""
    key = minute // 1_440
    day = _DAYS.get(key)
    if day is None:
        day = _DAYS[key] = day_of(key * 1_440)
    return day


def account_key(bank_id: int, account: str) -> str:
    """``transforms.account_key``: ``<bank id>:<account>``, the bank id unpadded."""
    return f"{int(bank_id)}:{account}"


# The feature spec --------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    """What ``features.json`` fixes: the feature names in order, windows and category codes."""

    names: tuple[str, ...]
    windows: dict[str, int]
    pattern_window_min: int
    payment_formats: tuple[str, ...]
    currencies: tuple[str, ...]
    account_scenarios: tuple[str, ...]
    transaction_scenarios: tuple[str, ...]

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "FeatureSpec":
        rules = document["groups"]["rules"]
        account = []
        for name in rules:
            if name.startswith("s_rule_") and name.endswith("_score"):
                account.append(name[len("s_rule_") : -len("_score")])
        flags = [n[len("rule_") :] for n in rules if n.startswith("rule_")]
        spec = cls(
            names=tuple(document["features"]),
            windows=dict(document["windows_min"]),
            pattern_window_min=int(document["pattern_window_min"]),
            payment_formats=tuple(document["codes"]["payment_format"]),
            currencies=tuple(document["codes"]["payment_currency"]),
            account_scenarios=tuple(account),
            transaction_scenarios=tuple(flags),
        )
        if tuple(document["codes"]["receiving_currency"]) != spec.currencies:
            raise StreamStateError("paid and received currency codes differ")
        if spec.expected_names() != list(spec.names):
            raise StreamStateError("features.json lists features the online state does not compute")
        return spec

    @classmethod
    def read(cls, path: Path) -> "FeatureSpec":
        return cls.from_document(json.loads(path.read_text(encoding="utf-8")))

    def history_names(self) -> list[str]:
        return history.feature_names(self.windows)

    def expected_names(self) -> list[str]:
        """The names in the order the batch job writes them (``features.build_features``)."""
        hist = self.history_names()
        rules = [
            f"{e}_rule_{s}_{c}"
            for e in ENDS
            for s in self.account_scenarios
            for c in ("score", "age_min")
        ]
        return [
            *OWN_NAMES,
            *(f"{e}_{n}" for e in ENDS for n in hist),
            *PAIR_NAMES,
            *PATTERN_NAMES,
            *(f"{e}_{m}" for e in ENDS for m in METRICS),
            *rules,
            *(f"rule_{s}" for s in self.transaction_scenarios),
            "s_high_degree",
            "r_high_degree",
        ]


# Side tables served from batch -------------------------------------------------------------


@dataclass
class SideTables:
    """What the nightly batch publishes (``fincrime stream-prepare``).

    * ``rates``: (currency, day) -> US dollars per unit, None when unpriced;
    * ``accounts``: account keys and their 64-bit ids (the keys of the snapshot files);
    * ``hubs``: account keys of the high-degree segment;
    * ``candidates``: account-scenario candidates as (scenario id, account key, minute from
      which it is usable, score), any order;
    * ``snapshot``: a function of a day returning ``(account ids, metrics matrix)`` of that
      day's snapshot (columns in ``METRICS`` order), or None if there is none.
    """

    rates: dict[tuple[str, date], float | None]
    accounts: tuple[Sequence[str], np.ndarray]
    hubs: set[str]
    candidates: tuple[Sequence[str], Sequence[str], np.ndarray, np.ndarray]
    snapshot: Any = None


# Distinct keys over sliding windows ----------------------------------------------------------


class _Distinct:
    """Distinct keys of one kind among an account's transfers in each window.

    ``last`` holds each key's latest minute and ``log`` every (minute, key) at which a key's
    latest minute changed. A key is counted in window ``w`` at query time ``t`` while its latest
    minute is at least ``t - w``; each window's pointer walks the log as the window slides and
    uncounts a key when the entry it passes is still that key's latest.
    """

    __slots__ = ("count", "frontier", "last", "log_key", "log_min", "ptr")

    def __init__(self, n_windows: int) -> None:
        self.last: dict[int, int] = {}
        self.log_min = array("q")
        self.log_key = array("q")
        self.ptr = [0] * n_windows
        self.count = [0] * n_windows
        self.frontier = [-(1 << 62)] * n_windows

    def add(self, minute: int, key: int) -> None:
        last = self.last
        previous = last.get(key)
        if previous == minute:
            return
        last[key] = minute
        self.log_min.append(minute)
        self.log_key.append(key)
        count, frontier = self.count, self.frontier
        for j in range(len(count)):
            if previous is None or previous < frontier[j]:
                count[j] += 1

    def counts(self, t: int, lengths: Sequence[int]) -> list[int]:
        """Distinct keys in ``[t - w, t)`` for every window, shortest first."""
        log_min, log_key, last = self.log_min, self.log_key, self.last
        n = len(log_min)
        widest = len(lengths) - 1
        for j, length in enumerate(lengths):
            edge = t - length
            if edge <= self.frontier[j]:
                continue
            p = self.ptr[j]
            c = self.count[j]
            while p < n and log_min[p] < edge:
                key = log_key[p]
                if last.get(key) == log_min[p]:
                    c -= 1
                    if j == widest:
                        del last[key]
                p += 1
            self.ptr[j] = p
            self.count[j] = c
            self.frontier[j] = edge
        p = self.ptr[widest]
        if p > COMPACT_MIN and p * 2 > n:
            del self.log_min[:p]
            del self.log_key[:p]
            self.ptr = [q - p for q in self.ptr]
        return list(self.count)


class _Busy:
    """The incremental structures of a busy account: distinct keys and per-counterparty
    minutes in each direction (for the pattern features)."""

    __slots__ = ("banks", "ccys", "in_cp", "in_map", "out_cp", "out_map")

    def __init__(self, n_windows: int) -> None:
        self.out_cp = _Distinct(n_windows)
        self.in_cp = _Distinct(n_windows)
        self.banks = _Distinct(n_windows)
        self.ccys = _Distinct(n_windows)
        self.out_map: dict[int, array] = {}
        self.in_map: dict[int, array] = {}

    def add(self, minute: int, packed: int) -> None:
        cp = packed >> 32
        if packed & 1:
            self.out_cp.add(minute, cp)
            mapping = self.out_map
        else:
            self.in_cp.add(minute, cp)
            mapping = self.in_map
        self.banks.add(minute, (packed >> 7) & (_BANK_LIMIT - 1))
        self.ccys.add(minute, (packed >> 2) & 31)
        minutes = mapping.get(cp)
        if minutes is None:
            mapping[cp] = array("q", (minute,))
        elif minutes[-1] != minute:
            minutes.append(minute)

    def expire(self, minute: int, lengths: Sequence[int]) -> None:
        """Slide the distinct-key windows to ``minute`` (a state built by ``absorb`` alone is
        never queried, and its logs would otherwise keep every key)."""
        for distinct in (self.out_cp, self.in_cp, self.banks, self.ccys):
            distinct.counts(minute, lengths)

    def prune(self, minute: int, lengths: Sequence[int], pattern_window: int) -> None:
        """Expire what no query from ``minute`` on can see: keys out of every window and
        per-counterparty minutes before the pattern window."""
        self.expire(minute, lengths)
        edge = minute - pattern_window
        for mapping in (self.out_map, self.in_map):
            stale = []
            for cp, minutes in mapping.items():
                if minutes[-1] < edge:
                    stale.append(cp)
                elif minutes[0] < edge:
                    del minutes[: bisect.bisect_left(minutes, edge)]
            for cp in stale:
                del mapping[cp]


class _Account:
    """One account: lifetime facts and the transfers of the last days, in time order."""

    __slots__ = ("busy", "cum", "ev", "first", "fx_hi", "fx_lo", "last", "mins", "n", "start")

    def __init__(self) -> None:
        self.first = -1
        self.last = -1
        self.n = 0
        self.mins = array("q")
        self.ev = array("q")
        # Running sums before each transfer, two per position: outgoing count and ACH count
        # (doubles hold them exactly); and the outgoing and incoming dollars in fixed point
        # (``history.fixed``), each as whole dollars and the fraction's 64 bits.
        self.cum = array("d", (0.0, 0.0))
        self.fx_hi = array("q", (0, 0))
        self.fx_lo = array("Q", (0, 0))
        self.start = 0
        self.busy: _Busy | None = None

    def live(self) -> int:
        return len(self.mins) - self.start


# Pattern sides --------------------------------------------------------------------------------


class _Side:
    """An account's transfers in one direction since ``lo``: per counterparty, the earliest and
    the latest minute."""

    __slots__ = ("lookup", "mapping", "small")

    def __init__(self, account: _Account | None, outgoing: bool, lo: int) -> None:
        self.mapping: dict[int, array] | None = None
        self.small: dict[int, list[int]] = {}
        self.lookup = lo
        if account is None:
            return
        if account.busy is not None:
            self.mapping = account.busy.out_map if outgoing else account.busy.in_map
            return
        mins, ev = account.mins, account.ev
        flag = 1 if outgoing else 0
        small = self.small
        for i in range(bisect.bisect_left(mins, lo, account.start), len(mins)):
            e = ev[i]
            if (e & 1) == flag:
                cp = e >> 32
                u = mins[i]
                v = small.get(cp)
                if v is None:
                    small[cp] = [u, u, 1]
                elif v[1] != u:
                    v[1] = u
                    v[2] += 1

    def size(self) -> int:
        return len(self.mapping) if self.mapping is not None else len(self.small)

    def items(self) -> Iterable[tuple[int, list[int]]]:
        """(counterparty, [earliest, latest, ...]) with a transfer since ``lo``."""
        if self.mapping is None:
            return self.small.items()
        lo = self.lookup
        left = bisect.bisect_left
        return [
            (cp, [minutes[left(minutes, lo)], minutes[-1]])
            for cp, minutes in self.mapping.items()
            if minutes[-1] >= lo
        ]

    def earliest(self, cp: int) -> int | None:
        if self.mapping is None:
            v = self.small.get(cp)
            return None if v is None else v[0]
        minutes = self.mapping.get(cp)
        if minutes is None or minutes[-1] < self.lookup:
            return None
        return minutes[bisect.bisect_left(minutes, self.lookup)]

    def latest(self, cp: int) -> int | None:
        if self.mapping is None:
            v = self.small.get(cp)
            return None if v is None else v[1]
        minutes = self.mapping.get(cp)
        if minutes is None or minutes[-1] < self.lookup:
            return None
        return minutes[-1]

    def minutes(self, cp: int) -> int:
        """Distinct minutes of transfers with ``cp`` since ``lo``."""
        if self.mapping is None:
            v = self.small.get(cp)
            return 0 if v is None else v[2]
        minutes = self.mapping.get(cp)
        if minutes is None:
            return 0
        return len(minutes) - bisect.bisect_left(minutes, self.lookup)


def _paths(first: _Side, second: _Side, hubs: set[int], skip: int = -1) -> int:
    """Distinct ``w`` (not a hub, not ``skip``) with a transfer of ``first`` to ``w`` no later
    than a transfer of ``w`` in ``second``."""
    found = 0
    if first.size() <= second.size():
        for w, v in first.items():
            if w in hubs or w == skip:
                continue
            late = second.latest(w)
            if late is not None and v[0] <= late:
                found += 1
    else:
        for w, v in second.items():
            if w in hubs or w == skip:
                continue
            early = first.earliest(w)
            if early is not None and early <= v[1]:
                found += 1
    return found


def _any_path(first: _Side, second: _Side, hubs: set[int], skip: int) -> bool:
    if first.size() <= second.size():
        for w, v in first.items():
            if w in hubs or w == skip:
                continue
            late = second.latest(w)
            if late is not None and v[0] <= late:
                return True
    else:
        for w, v in second.items():
            if w in hubs or w == skip:
                continue
            early = first.earliest(w)
            if early is not None and early <= v[1]:
                return True
    return False


# Transaction rules --------------------------------------------------------------------------


@dataclass(frozen=True)
class TransactionRule:
    """A transaction scenario evaluated online: eligibility, then ``amount_usd`` against the
    permissive threshold (the feature) and the configured one (the alert)."""

    id: str
    name: str
    severity: str
    kind: str  # round_amount or transaction_risk
    formats: tuple[str, ...] | None
    route: str
    sender_segment: str
    new_counterparty_only: bool
    round_unit: float
    direction: str
    permissive: float
    threshold: float

    @classmethod
    def of(cls, scenario: Any) -> "TransactionRule":
        p = scenario.parameters
        return cls(
            id=scenario.id,
            name=scenario.name,
            severity=scenario.severity,
            kind=scenario.type,
            formats=tuple(p.payment_formats) if p.payment_formats else None,
            route=getattr(p, "route", "any"),
            sender_segment=getattr(p, "sender_segment", "any"),
            new_counterparty_only=bool(getattr(p, "new_counterparty_only", False)),
            round_unit=float(getattr(p, "round_unit", 0.0)),
            direction=scenario.direction,
            permissive=float(scenario.permissive),
            threshold=float(scenario.threshold),
        )

    def _passes(self, score: float, value: float) -> bool:
        return score >= value if self.direction == "min" else score <= value


# The engine ----------------------------------------------------------------------------------


@dataclass
class Scored:
    """One transfer described: its features (spec order) and what the alerts need."""

    transaction_id: str
    minute: int
    sender: str
    receiver: str
    amount_usd: float | None
    values: list[float]
    rule_hits: list[str] = field(default_factory=list)


class Engine:
    """The online state and the features of each arriving transfer.

    ``describe(transfer)`` returns the features against the state frozen at the start of the
    transfer's minute and buffers its update; ``absorb(transfer)`` only buffers the update (to
    build the state from history); ``flush()`` applies the open minute.
    """

    def __init__(
        self, spec: FeatureSpec, side: SideTables, ruleset: Any, *, busy_events: int = BUSY_EVENTS
    ) -> None:
        self.spec = spec
        self.side = side
        self.busy_events = busy_events
        self.lengths = list(spec.windows.values())
        if self.lengths != sorted(self.lengths):
            raise StreamStateError("windows must be listed shortest first")
        self.longest = self.lengths[-1]
        self.pattern_window = spec.pattern_window_min
        self.format_code = {f: float(i) for i, f in enumerate(spec.payment_formats)}
        self.currency_code = {c: i for i, c in enumerate(spec.currencies)}
        enabled = {s.id: s for s in ruleset.enabled}
        self.rules = [TransactionRule.of(enabled[i]) for i in spec.transaction_scenarios]
        missing = [i for i in spec.account_scenarios if i not in enabled]
        if missing:
            raise StreamStateError(f"scenarios of the spec not in the rule set: {missing}")

        self.index: dict[str, int] = {}
        self.keys: list[str] = []
        self.accounts: list[_Account | None] = []
        keys, ids = side.accounts
        for key in keys:
            self._idx(key)
        ids = np.asarray(ids, dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        self._ids_sorted = ids[order]
        self._ids_index = np.asarray([self.index[keys[i]] for i in order], dtype=np.int64)
        self.hubs = {self._idx(k) for k in side.hubs}

        # Account-scenario candidates, in the order they become usable.
        scen, cand_keys, cand_minute, cand_score = side.candidates
        position = {s: i for i, s in enumerate(spec.account_scenarios)}
        cand_minute = np.asarray(cand_minute, dtype=np.int64)
        keep = [i for i, s in enumerate(scen) if s in position]
        order = sorted(keep, key=lambda i: int(cand_minute[i]))
        # Compact arrays: HI-Medium has millions of candidates.
        self._cand_scen = array("b", (position[scen[i]] for i in order))
        self._cand_acct = array("q", (self._idx(cand_keys[i]) for i in order))
        self._cand_min = array("q", (int(cand_minute[i]) for i in order))
        self._cand_score = array("d", (float(cand_score[i]) for i in order))
        self._cand_ptr = 0
        n_scen = len(spec.account_scenarios)
        # Per account: the latest score and the minute of the latest candidate of each
        # account scenario, interleaved (None until there is one).
        self.rule_rows: dict[int, list[Any]] = {}
        self._n_scen = n_scen

        # Directed pairs: count, US dollars (fixed point, as whole dollars and fraction bits)
        # and last minute.
        self.pairs: dict[int, int] = {}
        self.pair_n = array("q")
        self.pair_hi = array("q")
        self.pair_lo = array("Q")
        self.pair_last = array("q")

        self.open_minute: int | None = None
        self.pending: list[tuple[int, int, int, float, int, int]] = []
        self.late = 0
        self._snapshot_day: date | None = None
        self._snapshot_rows: np.ndarray = np.zeros(0, dtype=np.int64)
        self._snapshot_values: np.ndarray = np.zeros((0, len(METRICS)), dtype=np.float32)
        self._nan_metrics = [NAN] * len(METRICS)
        self.transfers_seen = 0

    # Accounts ----------------------------------------------------------------------------

    def _idx(self, key: str) -> int:
        idx = self.index.get(key)
        if idx is None:
            idx = len(self.keys)
            if idx >= _ACCOUNT_LIMIT:
                raise StreamStateError("too many accounts for the packed state")
            self.index[key] = idx
            self.keys.append(key)
            self.accounts.append(None)
        return idx

    # Time --------------------------------------------------------------------------------

    def advance(self, minute: int) -> None:
        """Move the clock to ``minute``: apply every earlier minute's transfers and make the
        candidates usable by then visible."""
        if self.open_minute is not None and minute < self.open_minute:
            self.late += 1
            return
        if self.open_minute is None or minute > self.open_minute:
            self._apply()
            self.open_minute = minute
        ptr, mins = self._cand_ptr, self._cand_min
        while ptr < len(mins) and mins[ptr] <= minute:
            s, a = self._cand_scen[ptr], self._cand_acct[ptr]
            score = self._cand_score[ptr]
            # As the batch's last-non-null: a candidate without a score moves only the age.
            row = self.rule_rows.get(a)
            if row is None:
                row = [None] * (2 * self._n_scen)
                self.rule_rows[a] = row
            if score == score:
                row[2 * s] = score
            row[2 * s + 1] = mins[ptr]
            ptr += 1
        self._cand_ptr = ptr

    def settle(self) -> None:
        """Expire what the busy accounts' structures still hold from before the open minute's
        windows (a state built by ``absorb`` alone has never been queried)."""
        if self.open_minute is None:
            return
        for account in self.accounts:
            if account is not None and account.busy is not None:
                account.busy.expire(self.open_minute, self.lengths)

    def flush(self) -> None:
        """Apply the open minute (at the end of a stream)."""
        self._apply()

    def _apply(self) -> None:
        pending = self.pending
        if not pending:
            return
        self.pending = []
        pairs, pair_n, pair_last = self.pairs, self.pair_n, self.pair_last
        pair_hi, pair_lo = self.pair_hi, self.pair_lo
        for s, r, minute, usd, packed_s, packed_r in pending:
            value = history.fixed(usd)
            key = (s << 31) | r
            slot = pairs.get(key)
            if slot is None:
                pairs[key] = len(pair_n)
                pair_n.append(1)
                high, low = history.split_fixed(value)
                pair_hi.append(high)
                pair_lo.append(low)
                pair_last.append(minute)
            else:
                pair_n[slot] += 1
                total = ((pair_hi[slot] << _FIXED_BITS) | pair_lo[slot]) + value
                pair_hi[slot], pair_lo[slot] = history.split_fixed(total)
                pair_last[slot] = minute
            if s != r:
                self._add_event(s, minute, value, packed_s)
                self._add_event(r, minute, value, packed_r)

    def _add_event(self, idx: int, minute: int, value: int, packed: int) -> None:
        account = self.accounts[idx]
        if account is None:
            account = _Account()
            self.accounts[idx] = account
        if account.n == 0:
            account.first = minute
        account.n += 1
        account.last = minute
        mins, cum, fx_hi, fx_lo = account.mins, account.cum, account.fx_hi, account.fx_lo
        # Expire transfers no window can see any more.
        edge = minute - self.longest
        if account.start < len(mins) and mins[account.start] < edge:
            account.start = bisect.bisect_left(mins, edge, account.start)
            if account.start > COMPACT_MIN and account.start * 2 > len(mins):
                p = account.start
                del mins[:p]
                del account.ev[:p]
                # Running sums restart from zero at the first kept transfer, so that they
                # stay of the size of the live window (exactly: integers, with a borrow from
                # the whole dollars when the fraction words wrap around).
                kept = np.frombuffer(cum, dtype=np.float64)[2 * p :].reshape(-1, 2)
                cum = array("d", (kept - kept[0]).tobytes())
                high = np.frombuffer(fx_hi, dtype=np.int64)[2 * p :].reshape(-1, 2)
                low = np.frombuffer(fx_lo, dtype=np.uint64)[2 * p :].reshape(-1, 2)
                borrow = (low < low[0]).astype(np.int64)
                fx_hi = array("q", (high - high[0] - borrow).tobytes())
                fx_lo = array("Q", (low - low[0]).tobytes())
                account.cum, account.fx_hi, account.fx_lo = cum, fx_hi, fx_lo
                account.start = 0
                if account.busy is not None:
                    account.busy.prune(minute, self.lengths, self.pattern_window)
        mins.append(minute)
        account.ev.append(packed)
        k = len(cum) - 2
        outgoing = packed & 1
        cum.append(cum[k] + outgoing)
        cum.append(cum[k + 1] + ((packed >> 1) & 1))
        # The side of the transfer moves by its value, the other side stays.
        side = k if outgoing else k + 1
        high, low = history.split_fixed(((fx_hi[side] << _FIXED_BITS) | fx_lo[side]) + value)
        if outgoing:
            fx_hi.extend((high, fx_hi[k + 1]))
            fx_lo.extend((low, fx_lo[k + 1]))
        else:
            fx_hi.extend((fx_hi[k], high))
            fx_lo.extend((fx_lo[k], low))
        if account.busy is not None:
            account.busy.add(minute, packed)
            if account.n % self.busy_events == 0:
                account.busy.expire(minute, self.lengths)
        elif account.live() > self.busy_events:
            busy = _Busy(len(self.lengths))
            for i in range(account.start, len(mins)):
                busy.add(mins[i], account.ev[i])
            account.busy = busy

    # Arrivals ----------------------------------------------------------------------------

    def _parse(self, t: Transfer) -> tuple:
        minute = minute_of(t.timestamp)
        s = self._idx(account_key(t.sender_bank_id, t.sender_account))
        r = self._idx(account_key(t.receiver_bank_id, t.receiver_account))
        paid = Decimal(t.amount_paid)
        rate = self.side.rates.get((t.payment_currency, _day(minute)))
        amount_usd = None if rate is None else float(paid) * rate
        return minute, s, r, paid, amount_usd

    def _buffer(self, t: Transfer, minute: int, s: int, r: int, usd: float) -> None:
        self.transfers_seen += 1
        if s == r:
            self.pending.append((s, r, minute, usd, 0, 0))
            return
        s_bank, r_bank = int(t.sender_bank_id), int(t.receiver_bank_id)
        if not (0 <= s_bank < _BANK_LIMIT and 0 <= r_bank < _BANK_LIMIT):
            raise StreamStateError(f"bank id out of range in {t.transaction_id}")
        ach = 2 if t.payment_format == "ACH" else 0
        paid = self.currency_code.get(t.payment_currency, -1) + 1
        got = self.currency_code.get(t.receiving_currency, -1) + 1
        packed_s = (r << 32) | (r_bank << 7) | (paid << 2) | ach | 1
        packed_r = (s << 32) | (s_bank << 7) | (got << 2) | ach
        self.pending.append((s, r, minute, usd, packed_s, packed_r))

    def absorb(self, t: Transfer) -> None:
        """Add a transfer to the state without describing it."""
        minute, s, r, _, amount_usd = self._parse(t)
        self.advance(minute)
        self._buffer(t, minute, s, r, 0.0 if amount_usd is None else amount_usd)

    def describe(self, t: Transfer) -> Scored:
        """The features of ``t`` from the rows strictly before its minute; then buffer it."""
        minute, s, r, paid, amount_usd = self._parse(t)
        self.advance(minute)
        usd = 0.0 if amount_usd is None else amount_usd
        is_self = s == r
        values = self._own(t, minute, paid, usd, is_self)
        values += self._history(s, minute)
        values += self._history(r, minute)
        values += self._pair(s, r, minute, is_self)
        values += self._patterns(s, r, minute, is_self)
        day = _day(minute)
        values += self._graph(s, day)
        values += self._graph(r, day)
        values += self._account_rules(s, minute)
        values += self._account_rules(r, minute)
        flags, hits = self._transaction_rules(t, s, r, paid, amount_usd, is_self)
        values += flags
        values.append(1.0 if s in self.hubs else 0.0)
        values.append(1.0 if r in self.hubs else 0.0)
        self._buffer(t, minute, s, r, usd)
        return Scored(
            t.transaction_id, minute, self.keys[s], self.keys[r], amount_usd, values, hits
        )

    # Feature groups ----------------------------------------------------------------------

    def _own(self, t: Transfer, minute: int, paid: Decimal, usd: float, is_self: bool) -> list:
        moment = _EPOCH + timedelta(minutes=minute)
        code = self.currency_code
        paid_code = code.get(t.payment_currency)
        got_code = code.get(t.receiving_currency)
        return [
            usd,
            math.log10(max(usd, 1e-6)),
            self.format_code.get(t.payment_format, NAN),
            NAN if paid_code is None else float(paid_code),
            NAN if got_code is None else float(got_code),
            1.0 if int(t.sender_bank_id) != int(t.receiver_bank_id) else 0.0,
            1.0 if t.payment_currency != t.receiving_currency else 0.0,
            1.0 if is_self else 0.0,
            float(moment.hour),
            float(moment.isoweekday() % 7 + 1),
            1.0 if paid % 100 == 0 else 0.0,
            1.0 if paid % 1000 == 0 else 0.0,
            1.0 if paid % 1 == 0 else 0.0,
        ]

    def _history(self, idx: int, t: int) -> list:
        lengths = self.lengths
        nw = len(lengths)
        account = self.accounts[idx]
        if account is None or account.n == 0:
            row = []
            for _ in range(nw):
                row += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, NAN, NAN]
            return [*row, NAN, NAN, 0.0]
        mins, cum, start = account.mins, account.cum, account.start
        fx_hi, fx_lo = account.fx_hi, account.fx_lo
        hi = len(mins)
        lows = [bisect.bisect_left(mins, t - w, start, hi) for w in lengths]
        if account.busy is not None:
            busy = account.busy
            out_cp = busy.out_cp.counts(t, lengths)
            in_cp = busy.in_cp.counts(t, lengths)
            banks = busy.banks.counts(t, lengths)
            ccys = busy.ccys.counts(t, lengths)
        else:
            out_cp, in_cp, banks, ccys = self._scan_distinct(account, t, lows[-1], hi)
        k = 2 * hi
        top = (
            cum[k],
            cum[k + 1],
            (fx_hi[k] << _FIXED_BITS) | fx_lo[k],
            (fx_hi[k + 1] << _FIXED_BITS) | fx_lo[k + 1],
        )
        row = []
        for j in range(nw):
            k = 2 * lows[j]
            out_n = top[0] - cum[k]
            total = hi - lows[j]
            ach_n = top[1] - cum[k + 1]
            out_usd = unfixed(top[2] - ((fx_hi[k] << _FIXED_BITS) | fx_lo[k]))
            in_usd = unfixed(top[3] - ((fx_hi[k + 1] << _FIXED_BITS) | fx_lo[k + 1]))
            row += [
                out_n,
                out_usd,
                total - out_n,
                in_usd,
                float(out_cp[j]),
                float(in_cp[j]),
                float(banks[j]),
                float(ccys[j]),
                ach_n / total if total > 0 else NAN,
                out_usd / in_usd if in_usd > 0 else NAN,
            ]
        return [*row, float(t - account.last), float(t - account.first), float(account.n)]

    def _scan_distinct(
        self, account: _Account, t: int, lo: int, hi: int
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Distinct counts by walking the window from the newest transfer: a key is counted in
        the shortest window that holds its latest transfer and in every longer one."""
        lengths = self.lengths
        nw = len(lengths)
        edges = [t - w for w in lengths]
        out_cp, in_cp, banks, ccys = [0] * nw, [0] * nw, [0] * nw, [0] * nw
        seen_out: set[int] = set()
        seen_in: set[int] = set()
        seen_bank: set[int] = set()
        seen_ccy: set[int] = set()
        mins, ev = account.mins, account.ev
        j = 0
        for i in range(hi - 1, lo - 1, -1):
            u = mins[i]
            while u < edges[j]:
                j += 1
            e = ev[i]
            cp = e >> 32
            if e & 1:
                if cp not in seen_out:
                    seen_out.add(cp)
                    out_cp[j] += 1
            elif cp not in seen_in:
                seen_in.add(cp)
                in_cp[j] += 1
            bank = (e >> 7) & (_BANK_LIMIT - 1)
            if bank not in seen_bank:
                seen_bank.add(bank)
                banks[j] += 1
            ccy = (e >> 2) & 31
            if ccy not in seen_ccy:
                seen_ccy.add(ccy)
                ccys[j] += 1
        for counts in (out_cp, in_cp, banks, ccys):
            for k in range(1, nw):
                counts[k] += counts[k - 1]
        return out_cp, in_cp, banks, ccys

    def _pair(self, s: int, r: int, t: int, is_self: bool) -> list:
        slot = self.pairs.get((s << 31) | r)
        if slot is None:
            same = [0.0, 0.0, NAN]
        else:
            value = (self.pair_hi[slot] << _FIXED_BITS) | self.pair_lo[slot]
            same = [float(self.pair_n[slot]), unfixed(value), float(t - self.pair_last[slot])]
        if is_self:
            return [*same, NAN, NAN]
        back = self.pairs.get((r << 31) | s)
        if back is None:
            return [*same, 0.0, NAN]
        return [*same, float(self.pair_n[back]), float(t - self.pair_last[back])]

    def _patterns(self, s: int, r: int, t: int, is_self: bool) -> list:
        if is_self:
            return [NAN, NAN, NAN, NAN]
        lo = t - self.pattern_window
        accounts, hubs = self.accounts, self.hubs
        s_in = _Side(accounts[s], False, lo)
        r_in = _Side(accounts[r], False, lo)
        cycle2 = s_in.minutes(r)
        cycle3 = _paths(_Side(accounts[r], True, lo), s_in, hubs)
        sg_paths = _paths(_Side(accounts[s], True, lo), r_in, hubs)
        gather = 0
        if s not in hubs:
            for u, _ in s_in.items():
                if u == r or u in hubs:
                    continue
                if _any_path(_Side(accounts[u], True, lo), r_in, hubs, s):
                    gather += 1
        return [float(cycle2), float(cycle3), float(sg_paths), float(gather)]

    def _graph(self, idx: int, day: date) -> list:
        if day != self._snapshot_day:
            self._load_snapshot(day)
        if idx < len(self._snapshot_rows):
            row = int(self._snapshot_rows[idx])
            if row >= 0:
                return self._snapshot_values[row].tolist()
        return list(self._nan_metrics)

    def _load_snapshot(self, day: date) -> None:
        self._snapshot_day = day
        rows = np.full(len(self.keys), -1, dtype=np.int64)
        values = np.zeros((0, len(METRICS)), dtype=np.float32)
        loaded = self.side.snapshot(day) if self.side.snapshot is not None else None
        if loaded is not None and len(self._ids_sorted) > 0:
            ids, values = loaded
            ids = np.asarray(ids, dtype=np.int64)
            pos = np.searchsorted(self._ids_sorted, ids)
            pos = np.minimum(pos, len(self._ids_sorted) - 1)
            found = self._ids_sorted[pos] == ids
            rows[self._ids_index[pos[found]]] = np.nonzero(found)[0]
        self._snapshot_rows = rows
        self._snapshot_values = np.asarray(values, dtype=np.float32)

    def _account_rules(self, idx: int, t: int) -> list:
        row = self.rule_rows.get(idx)
        if row is None:
            return [NAN] * (2 * self._n_scen)
        out = []
        for k in range(0, len(row), 2):
            score, at = row[k], row[k + 1]
            out.append(NAN if score is None else score)
            out.append(NAN if at is None else float(t - at))
        return out

    def _transaction_rules(
        self,
        t: Transfer,
        s: int,
        r: int,
        paid: Decimal,
        amount_usd: float | None,
        is_self: bool,
    ) -> tuple[list[float], list[str]]:
        flags, hits = [], []
        for rule in self.rules:
            eligible = not is_self and amount_usd is not None
            if eligible and rule.formats is not None:
                eligible = t.payment_format in rule.formats
            if eligible and rule.kind == "round_amount":
                eligible = float(paid) % rule.round_unit == 0
            elif eligible:
                cross = int(t.sender_bank_id) != int(t.receiver_bank_id)
                if rule.route == "cross_bank":
                    eligible = cross
                elif rule.route == "same_bank":
                    eligible = not cross
                if eligible and rule.sender_segment != "any":
                    eligible = (s in self.hubs) == (rule.sender_segment == "high_degree")
                if eligible and rule.new_counterparty_only:
                    eligible = (s << 31 | r) not in self.pairs
            flag = eligible and rule._passes(amount_usd, rule.permissive)
            flags.append(1.0 if flag else 0.0)
            if eligible and rule._passes(amount_usd, rule.threshold):
                hits.append(rule.id)
        return flags, hits

    # Size --------------------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        """Counts that describe the state's size."""
        live = busy = held = 0
        for account in self.accounts:
            if account is None:
                continue
            live += account.live()
            held += len(account.mins)
            busy += account.busy is not None
        return {
            "accounts": len(self.keys),
            "accounts_with_transfers": sum(a is not None for a in self.accounts),
            "busy_accounts": busy,
            "live_transfer_ends": live,
            "held_transfer_ends": held,
            "pairs": len(self.pairs),
            "candidates_visible": self._cand_ptr,
            "transfers_seen": self.transfers_seen,
            "late_transfers": self.late,
        }
