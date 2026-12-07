"""``docs/validation.md``: the independent validation, from its aggregates.

Every number comes from ``gold/validation`` (``fincrime validate``, ``validate-spark``,
``validate-prefix``, ``validate-runs``, ``validate-transfer``) and from the detectors' own
``metrics.json``; sentences that depend on a result are worded from the numbers.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from fincrime.scenarios import TYPOLOGIES, UNTYPED
from fincrime.validation_findings import METRIC_LABELS, RULES, Finding, g
from fincrime.validation_report import DETECTOR_NAMES, Validation
from fincrime.validation_stats import PSI_MAJOR, PSI_MODERATE
from fincrime.writeup import n, pct, table, usd, words

POINT_NAMES = {
    "best_f1": "best-F1 threshold",
    "budget_10": "10 per 10k",
    "budget_100": "100 per 10k",
    "rules_volume": "rules' volume",
}


def _f(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _ci(iv: Any, digits: int = 3) -> str:
    if not iv or iv[0] is None:
        return ""
    return f" [{_f(iv[0], digits)}, {_f(iv[1], digits)}]"


def _pci(iv: Any) -> str:
    if not iv or iv[0] is None:
        return ""
    return f" [{pct(iv[0])}, {pct(iv[1])}]"


def _prop(cell: dict[str, Any] | None) -> str:
    if not cell or not cell.get("n"):
        return "-"
    return f"{cell['k']}/{cell['n']} ({pct(cell['rate'])}{_pci([cell['low'], cell['high']])})"


def _full(vs: Sequence[Validation]) -> list[Validation]:
    return [v for v in vs if v.full]


# Sections -------------------------------------------------------------------------------------


def section_scope(vs: Sequence[Validation]) -> str:
    full = _full(vs)
    champions = [
        f"{v.dataset} `{g(v.champion, 'run')}` (MLflow `{g(v.champion, 'mlflow_run_id')}`)"
        for v in full
    ]
    return "\n\n".join(
        [
            "## Scope and independence",
            "The validation challenges the detectors built in the other write-ups and measures"
            " them on data and in ways their builders did not use. It reads their artefacts and"
            " changes none of them: the champion stays the LightGBM run of each dataset ("
            + words(champions)
            + "), every threshold is the one fixed on validation where it was built, and test and"
            " the tail are only measured. Models fitted here (other seeds, controls, a"
            " hyperparameter draw, a random split, a model retrained on LI-Small) are kept apart"
            " under `gold/validation/runs` and `data/models/<dataset>/validation`, and labelled"
            " as such wherever they appear.",
            "Units are those of `docs/eda.md`: transactions, accounts and attempts of the"
            " patterns file; laundering in no attempt is *untyped*. Intervals are 95%: Wilson for"
            " proportions with small counts, a block bootstrap over hours of the clock for"
            " metrics of a whole split, and a cluster bootstrap over attempts (an untyped"
            " transaction is its own cluster) for shares of laundered dollars.",
        ]
    )


STATUS_ORDER = ("fixed", "mitigated", "accepted", "open")


def _recheck(f: Finding) -> str:
    again = g(f, "resolution", "recheck")
    if not again:
        return "-"
    if not again.get("raised"):
        return "not raised"
    return f"raised ({again['severity']})"


def section_summary(register: Sequence[Finding]) -> str:
    counts = {s: sum(f["severity"] == s for f in register) for s in ("high", "medium", "low")}
    statuses = {s: sum(f.get("status") == s for f in register) for s in STATUS_ORDER}
    rows = [
        [f["id"], f["severity"], f["component"], f["title"], f.get("status", "open"), _recheck(f)]
        for f in register
    ]
    status_text = ", ".join(f"{k} {v}" for k, v in statuses.items() if v)
    return "\n\n".join(
        [
            "## Findings at a glance",
            f"{len(register)} findings: {counts['high']} high, {counts['medium']} medium,"
            f" {counts['low']} low, as the validation first found them. Since then: "
            + status_text
            + ". *Re-check* is the same rule run on the current artefacts: *not raised* when"
            " the finding is gone. The register with every number, before and after, is"
            " `docs/validation_findings.yaml`; each finding and what was done about it is"
            " detailed at the end, with the severity rules. The sections in between describe the"
            " current artefacts.",
            table(["id", "severity", "component", "finding", "status", "re-check"], rows, "llllll"),
        ]
    )


def _split_row(v: Validation, name: str, split: str, s: dict[str, Any]) -> list[str]:
    iv = s.get("intervals", {})
    best = g(s, "points", "best_f1", default={})
    b10 = g(s, "points", "budget_10", default={})
    return [
        v.dataset,
        name,
        split,
        n(s["rows"]),
        pct(s["prevalence"], 3),
        _f(s["pr_auc"]) + _ci(iv.get("pr_auc")),
        _f(best.get("f1")) + _ci(iv.get("best_f1:f1")),
        pct(b10.get("recall")) + _pci(iv.get("budget_10:recall")),
        _f(b10.get("flagged_per_10k"), 1) + _ci(iv.get("budget_10:flagged_per_10k"), 1),
    ]


def section_performance(vs: Sequence[Validation]) -> str:
    rows, days, deg = [], [], []
    for v in _full(vs):
        perf = v.part("performance")
        for name, d in perf.get("detectors", {}).items():
            for split, s in d["splits"].items():
                rows.append(_split_row(v, name, split, s))
        champ = g(perf, "detectors", "champion", default={})
        for split in ("validation", "test"):
            for day in g(champ, "splits", split, "days", default=[]):
                best = day["points"].get("best_f1", {})
                b10 = day["points"].get("budget_10", {})
                days.append(
                    [
                        v.dataset,
                        split,
                        day["day"],
                        n(day["rows"]),
                        n(day["laundering"]),
                        _f(day["pr_auc"]),
                        _f(best.get("precision")) + _ci(best.get("precision_interval"), 2),
                        _f(best.get("recall")) + _ci(best.get("recall_interval"), 2),
                        _f(b10.get("flagged_per_10k"), 1),
                    ]
                )
        for other, entries in champ.get("degradation", {}).items():
            for key, e in entries.items():
                if e is None:
                    continue
                label = METRIC_LABELS.get(key, key)
                deg.append(
                    [
                        v.dataset,
                        "tail - test" if other == "tail_vs_test" else f"{other} - validation",
                        label,
                        _f(e["base"]),
                        _f(e["other"]),
                        _f(e["difference"]) + _ci(e["interval"]),
                    ]
                )
    head = [
        "dataset",
        "detector",
        "split",
        "transactions",
        "prevalence",
        "PR-AUC [95% CI]",
        "F1, best-F1 threshold [CI]",
        "recall at 10 per 10k [CI]",
        "flagged per 10k at that threshold [CI]",
    ]
    reproduced = []
    for v in _full(vs):
        for split, e in g(v.part("performance"), "reproduced", default={}).items():
            if e.get("reported_pr_auc") is not None:
                reproduced.append(
                    f"{v.dataset} {split} {_f(e['reported_pr_auc'], 4)} reported,"
                    f" {_f(e['recomputed_pr_auc'], 4)} from the stored scores"
                )
    return "\n\n".join(
        [
            "## Out-of-time performance",
            "Each detector at the thresholds fixed on validation where it was built (the"
            " champion's in `docs/model.md`, the GNN's and the stacked model's in `docs/gnn.md`),"
            " on validation, test and the tail. Validation is where the thresholds were chosen,"
            " so its numbers are optimistic; test is the out-of-time estimate. The bootstrap"
            " resamples hours, the unit within which an attempt's transfers cluster.",
            "![out of time](figures/validation_out_of_time.png)",
            table(head, rows, "lllrrrrrr"),
            "The champion day by day (Wilson intervals at the best-F1 threshold; the alert"
            " volume per day shows how a fixed threshold's workload moves):",
            table(
                [
                    "dataset",
                    "split",
                    "day",
                    "transactions",
                    "laundering",
                    "PR-AUC",
                    "precision, best-F1",
                    "recall, best-F1",
                    "flagged per 10k at 10 per 10k",
                ],
                days,
                "lllrrrrrr",
            ),
            "Change from validation (and from test to the tail), with the interval of the"
            " difference of independent resamples:",
            table(
                ["dataset", "difference", "metric", "earlier", "later", "difference [95% CI]"],
                deg,
                "lllrrr",
            ),
            "The tail after the documented period is mostly laundering (see its prevalence), so"
            " its numbers say how the simulation's attempts end, not how monitoring performs."
            " The reported PR-AUCs are reproduced from the stored scores: "
            + "; ".join(reproduced)
            + ".",
        ]
    )


def section_stability(vs: Sequence[Validation]) -> str:
    score_rows, day_rows, feature_rows, notes = [], [], [], []
    for v in _full(vs):
        st = v.part("stability")
        if not st:
            continue
        for pair, e in st["score"]["psi"].items():
            d = st["decision"]["psi"].get(pair, {})
            score_rows.append(
                [
                    v.dataset,
                    pair.replace("->", " to "),
                    _f(e["psi"]),
                    e["band"],
                    _f(d.get("psi")),
                    d.get("band") or "-",
                ]
            )
        for split, days in st["score_by_day"].items():
            for day, e in days.items():
                day_rows.append([v.dataset, split, day, n(e["rows"]), _f(e["psi_vs_train"])])
        gain = st["gain_share"]
        top = sorted(gain, key=lambda k: -gain[k])[:15]
        for f in top:
            e = st["features"][f]
            feature_rows.append(
                [v.dataset, f"`{f}`", pct(gain[f])]
                + [
                    _f(g(e, p, "psi"))
                    for p in ("train->validation", "train->test", "validation->test")
                ]
            )
        major = [f for f in top if (g(st, "features", f, "train->test", "psi") or 0) >= PSI_MAJOR]
        every = sum((g(e, "train->test", "psi") or 0) >= PSI_MAJOR for e in st["features"].values())
        notes.append(
            f"- **{v.dataset}.** {len(major)} of the 15 highest-gain features shift by more than"
            f" {PSI_MAJOR} from train to test ({', '.join(f'`{f}`' for f in major) or 'none'});"
            f" {every} of the {len(st['features'])} model features do. The score's PSI from train"
            f" to test is {_f(g(st, 'score', 'psi', 'train->test', 'psi'))} over its train"
            f" deciles and {_f(g(st, 'decision', 'psi', 'train->test', 'psi'))} over the alert"
            " bins (the validation thresholds of 1 to 100 alerts per 10,000), and"
            f" {_f(g(st, 'score', 'psi', 'validation->test', 'psi'))} from validation to test."
            " Rescoring every split reproduces the stored scores to"
            f" {max(st['rescored_max_abs_difference'].values() or [0]):.1e}."
        )
    return "\n\n".join(
        [
            "## Stability",
            "The population stability index compares a split's distribution with a reference"
            " one over the same bins: PSI = sum over bins of (current share - reference share) x"
            " ln(current share / reference share). The bins are the deciles of a 5% sample of"
            " train, a bin for missing values and, for categorical features, one per code; empty"
            " bins are floored at a share of 1e-4. Applied to each feature it is often called the"
            " characteristic stability index (CSI). The usual reading comes from credit"
            f" scorecard practice (Siddiqi 2006, *Credit Risk Scorecards*, Wiley): below"
            f" {PSI_MODERATE} no significant shift, {PSI_MODERATE} to {PSI_MAJOR} a moderate"
            f" shift worth watching, above {PSI_MAJOR} a major shift. They are rules of thumb,"
            " not tests: with millions of rows sampling noise is negligible, and the index"
            " depends on the binning (Yurdakul and Naranjo 2020, *Journal of Risk Model"
            " Validation*, study its distribution).",
            "What they mean here: the reference is train, which starts on the data's first day,"
            " when no window of history is full yet; a shift from train is partly that warm-up,"
            " and a shift from validation to test is the cleaner out-of-time reading. The score"
            " is also binned at the alert thresholds, where decisions are made: a large decile"
            " PSI with a small alert-bin PSI means the bulk of licit scores moved while the"
            " alert volume did not.",
            "![stability](figures/validation_stability.png)",
            table(
                [
                    "dataset",
                    "from - to",
                    "score PSI (deciles)",
                    "reading",
                    "score PSI (alert bins)",
                    "reading",
                ],
                score_rows,
                "llrlrl",
            ),
            "\n".join(notes),
            "Score PSI of each day against train:",
            table(["dataset", "split", "day", "transactions", "PSI vs train"], day_rows, "lllrr"),
            "The champion's 15 highest-gain features:",
            table(
                [
                    "dataset",
                    "feature",
                    "gain share",
                    "train to validation",
                    "train to test",
                    "validation to test",
                ],
                feature_rows,
                "llrrrr",
            ),
        ]
    )


def section_below_line(vs: Sequence[Validation]) -> str:
    model_rows, rule_rows = [], []
    for v in _full(vs):
        btl = v.part("below_the_line")
        for point, e in btl.get("model", {}).items():
            for split in ("validation", "test"):
                s = e.get(split)
                if not s:
                    continue
                model_rows.append(
                    [
                        v.dataset,
                        POINT_NAMES.get(point, point),
                        split,
                        "above",
                        n(s["alerts"]),
                        pct(s["precision"]),
                        "-",
                        pct(s["recall"]),
                        pct(s["precision"]),
                        "-",
                    ]
                )
                for b in s["bands"]:
                    model_rows.append(
                        [
                            v.dataset,
                            POINT_NAMES.get(point, point),
                            split,
                            f"band {b['band']}",
                            n(b["rows"]),
                            pct(b["laundering"]["rate"])
                            + _pci([b["laundering"]["low"], b["laundering"]["high"]]),
                            n(b["new_attempts"]),
                            pct(b["cumulative_recall"]),
                            pct(b["cumulative_precision"]),
                            f"{b['review_sample']['k']}/{b['review_sample']['n']}",
                        ]
                    )
        for scenario, e in btl.get("rules", {}).items():
            test = e.get("test")
            if not test:
                continue
            above = test["above"]
            rule_rows.append(
                [
                    v.dataset,
                    f"`{scenario}`",
                    f"{e['parameter']} {e['configured']:g}",
                    "configured",
                    _f(above["per_10k"], 1),
                    _prop(above["alert_precision"]),
                    n(above["laundering"]),
                    "-",
                ]
            )
            for b in test["bands"]:
                rule_rows.append(
                    [
                        v.dataset,
                        f"`{scenario}`",
                        f"{e['parameter']} {b['value']:g}",
                        f"{b['step']} step(s) looser",
                        _f(b["per_10k"], 1),
                        _prop(b["alert_precision"]),
                        f"+{n(b['new_laundering'])}",
                        f"+{n(b['new_attempts'])}",
                    ]
                )
    return "\n\n".join(
        [
            "## Below the line",
            "A below-the-line review samples what an operating threshold leaves out, to see"
            " whether the line is in the right place. Labels are complete here, so the laundering"
            " rate of each band is measured exactly (with a Wilson interval for the population it"
            " stands for), and the last column shows what a review sampling 100 transactions of"
            " the band would have found.",
            "**Model.** Under each of the champion's thresholds, four bands each as wide as the"
            " threshold's own validation alert volume (band 1 doubles the alerts, band 4 makes"
            " them five times as many); the band edges are fixed on validation. *New attempts*"
            " are attempts no higher band reached; the cumulative columns are what moving the"
            " threshold down to the band's lower edge would give.",
            "![below the line](figures/validation_below_line.png)",
            table(
                [
                    "dataset",
                    "threshold",
                    "split",
                    "band",
                    "transactions",
                    "laundering share [95%]",
                    "new attempts",
                    "recall if lowered",
                    "precision if lowered",
                    "review sample hits",
                ],
                model_rows,
                "llllrrrrrr",
            ),
            "**Rules.** For each scenario, the candidates one and two grid values looser than the"
            " threshold of `config/scenarios.yaml`, on test. *Alert precision* is the share of"
            " candidates that link a laundering transaction of the split; the last two columns are"
            " the laundering transactions and attempts the looser value would add.",
            table(
                [
                    "dataset",
                    "scenario",
                    "value",
                    "line",
                    "candidates per 10k",
                    "alert precision [95%]",
                    "laundering transactions",
                    "attempts",
                ],
                rule_rows,
                "llllrrrr",
            ),
        ]
    )


def section_coverage(vs: Sequence[Validation]) -> str:
    parts = [
        "## Coverage by typology",
        "Test, one table per dataset: attempts detected out of those present (an attempt"
        " is detected when one of its test transactions is flagged, or for the queue lies in"
        " a reviewed case), Wilson intervals; untyped laundering is counted in transactions."
        " The streaming row is the full test replay of `docs/streaming.md` (its model"
        " alerts at 100 per 10k and the transaction scenarios' alerts).",
        "![coverage](figures/validation_coverage.png)",
    ]
    for v in _full(vs):
        cov = v.part("coverage")
        dets = [d for d in DETECTOR_NAMES if d in cov.get("detectors", {})]
        rows = []
        for t in [*TYPOLOGIES, UNTYPED, "attempts", "transactions"]:
            label = {
                UNTYPED: "untyped (transactions)",
                "attempts": "all attempts",
                "transactions": "all laundering transactions",
            }.get(t, t)
            rows.append([label] + [_prop(cov["detectors"][d].get(t)) for d in dets])
        rows.append(
            ["flagged per 10k"] + [_f(cov["detectors"][d]["flagged_per_10k"], 1) for d in dets]
        )
        parts.append(f"**{v.dataset}**")
        parts.append(table(["", *(DETECTOR_NAMES[d] for d in dets)], rows, "l" + "r" * len(dets)))
    return "\n\n".join(parts)


UNTYPED_DETECTORS = {
    "champion": "champion's score",
    "dedicated": "LightGBM on untyped laundering",
    "hub_corridor": "rule: high-degree senders, cash/cheque/card/bitcoin",
    "watch_list": "rule: accounts with laundering in train",
}


def _untyped_doc(v: Validation) -> dict[str, Any] | None:
    import json

    path = v.paths.gold_dir / "untyped" / "untyped.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _untyped_cells(entry: dict[str, Any], volume: str | None) -> tuple[str, str, str]:
    """PR-AUC (rankings), precision and recall at a volume (rankings) or of the rule."""
    if not entry:
        return "-", "-", "-"
    if "volumes" in entry:
        cell = entry["volumes"].get(volume or "", {})
        return _f(entry.get("pr_auc")), pct(cell.get("precision")), pct(cell.get("recall"))
    return "-", pct(entry.get("precision")), pct(entry.get("recall"))


def section_untyped(vs: Sequence[Validation]) -> str:
    docs = [(v, u) for v in _full(vs) if (u := _untyped_doc(v))]
    if not docs:
        return ""
    limit = docs[0][1]["adoption_max_volume_per_10k"]
    parts = [
        "## Untyped laundering: detectors tried",
        "Laundering in no listed attempt is a third of the positives and the champion barely"
        " flags it (VAL-01). `fincrime untyped` tried four detectors aimed at it, each measured"
        " on untyped laundering against licit transfers (typed laundering left out): the"
        " champion's own score; a LightGBM trained on untyped laundering alone, with the"
        " champion's hyperparameters and early stopping on validation; a rule on the"
        " high-degree senders where the exploratory analysis found a third of it, paying by"
        " cash, cheque, card or bitcoin; and a watch list of the accounts with laundering"
        " confirmed in train, as a bank's case history would mark them.",
        f"**The choice was made on validation, before test was read**: a detector would join"
        f" the queue if, within {limit} alerts per 10,000 transactions, its validation precision"
        " on untyped laundering reached the champion's precision on all laundering at 100 per"
        " 10,000, the least productive alerts the queue already opens. Test was then read once"
        " for every detector, at the volume each was judged at on validation (a rule at its"
        " own).",
    ]
    rows = []
    for v, u in docs:
        for split in ("validation", "test"):
            part = u.get(split) or {}
            for name, label in UNTYPED_DETECTORS.items():
                decision = u["decisions"].get(name, {})
                volume = (
                    str(int(decision["at_volume_per_10k"]))
                    if decision and "volumes" in part.get("detectors", {}).get(name, {})
                    else ("10" if name == "champion" else None)
                )
                entry = part.get("detectors", {}).get(name, {})
                auc, precision, recall = _untyped_cells(entry, volume)
                per_10k = _f(entry.get("per_10k"), 1) if "per_10k" in entry else (volume or "-")
                rows.append(
                    [
                        v.dataset,
                        split,
                        label,
                        auc,
                        per_10k,
                        precision,
                        recall,
                        "-" if name == "champion" else ("yes" if decision.get("adopted") else "no"),
                    ]
                )
    parts.append(
        table(
            [
                "dataset",
                "split",
                "detector",
                "PR-AUC",
                "alerts per 10k",
                "precision",
                "recall",
                "adopted",
            ],
            rows,
            "lllrrrrl",
        )
    )
    refs = []
    for v, u in docs:
        ref = g(u, "validation", "champion_all_laundering", "precision")
        prev = g(u, "validation", "prevalence")
        refs.append(
            f"{v.dataset}: reference precision {pct(ref)}, untyped prevalence among the"
            f" transactions scored {pct(prev, 3)} on validation"
        )
    adopted = [a for _, u in docs for a in u.get("adopted", [])]
    parts.append(
        "Rankings are shown at the volume (within the limit) where their validation precision"
        " was best; the champion at 10 per 10,000. "
        + "; ".join(refs)
        + ". "
        + (
            "Adopted: " + ", ".join(sorted(set(adopted))) + "."
            if adopted
            else "No detector reaches the reference, so none joins the queue: untyped laundering"
            " barely differs from licit transfers in what a transaction monitor sees (the"
            " transfer, its accounts' history and their graph). A bank would reach it"
            " through customer due diligence and risk rating of the entities, network"
            " expansion around confirmed cases, information sharing with law enforcement and"
            " other banks, and below-the-line sampling."
        )
    )
    return "\n\n".join(parts)


def section_dollars(vs: Sequence[Validation]) -> str:
    rows, ranking = [], []
    notes = []
    for v in _full(vs):
        d = v.part("dollars")
        if not d:
            continue
        for k, e in d["detectors"].items():
            rows.append(
                [
                    v.dataset,
                    DETECTOR_NAMES.get(k, k),
                    pct(e["share"]) + _pci([e["low"], e["high"]]),
                    n(e["flagged"]),
                ]
            )
        c = d["concentration"]
        notes.append(
            f"- **{v.dataset}.** {usd(d['laundering_usd'])} laundered on test over"
            f" {n(c.get('transactions'))} transactions; the largest one is {pct(c['top1'])} of"
            f" it, the ten largest {pct(c['top10'])}, the top 1% {pct(c['top1pct'])}."
        )
        by = {name: {r["budget"]: r for r in rows_} for name, rows_ in d["ranking"].items()}
        for b in sorted(by.get("score", {})):
            s, w = by["score"][b], by.get("score_times_usd", {}).get(b, {})
            ranking.append(
                [
                    v.dataset,
                    f"{b:g}",
                    pct(s["recall_transactions"]),
                    pct(s["recall_usd"]),
                    pct(w.get("recall_transactions")),
                    pct(w.get("recall_usd")),
                ]
            )
    return "\n\n".join(
        [
            "## Laundered dollars reached",
            "The share of the test split's laundered dollars that each detector flags (for the"
            " queue, that its reviewed cases hold). Clusters for the interval are attempts, and"
            " every untyped transaction alone.",
            "\n".join(notes),
            "![dollars](figures/validation_dollars.png)",
            table(
                ["dataset", "detector", "share of laundered USD [95%]", "flagged transactions"],
                rows,
                "llrr",
            ),
            "A dollar-weighted ranking for comparison, not a replacement: ordering by score times"
            " amount (expected laundered dollars) instead of score, with each budget's threshold"
            " fixed on validation.",
            table(
                [
                    "dataset",
                    "alerts per 10k",
                    "score: transactions",
                    "score: dollars",
                    "score x USD: transactions",
                    "score x USD: dollars",
                ],
                ranking,
                "lrrrrr",
            ),
        ]
    )


def section_transfer(vs: Sequence[Validation]) -> str:
    rows, budget_rows, notes = [], [], []
    for v in vs:
        for source, t in v.transfers.items():
            src = next((s for s in vs if s.dataset == source), None)
            for split in ("validation", "test", "tail"):
                s = t["splits"].get(split)
                if not s:
                    continue
                for label, key in (
                    ("source thresholds", "source"),
                    ("re-fixed on target validation", "target_validation"),
                ):
                    for point in ("best_f1", "budget_10"):
                        p = g(s, key, point, default={})
                        rows.append(
                            [
                                v.dataset,
                                split,
                                label,
                                POINT_NAMES[point],
                                _f(s["pr_auc"]),
                                _f(p.get("flagged_per_10k"), 1),
                                _f(p.get("precision")) + _ci(p.get("precision_interval"), 2),
                                _f(p.get("recall")) + _ci(p.get("recall_interval"), 2),
                                _f(p.get("f1")),
                            ]
                        )
            src_test = g(src.champion if src else None, "results", "main", "test", default={})
            src_prev = (src_test.get("laundering") or 0) / (src_test.get("transactions") or 1)
            tgt_prev = t["prevalence"].get("test") or 0
            for b, p in t["splits"]["test"]["precision_at_budget"].items():
                hi = g(src_test, "precision_at_k", b)
                budget_rows.append(
                    [
                        b,
                        _f(hi),
                        _f(p),
                        _f(None if hi is None else hi * tgt_prev / src_prev),
                        _f(g(v.champion, "results", "main", "test", "precision_at_k", b)),
                    ]
                )
            psi_text = ", ".join(
                f"{k} {_f(x)}" for k, x in t["score_psi_vs_source_validation"].items()
            )
            notes.append(
                f"- Prevalence on test: {pct(src_prev, 3)} in {source}, {pct(tgt_prev, 3)} in"
                f" {v.dataset} (ratio {_f(tgt_prev / src_prev if src_prev else None, 2)}). Every"
                f" categorical code of {v.dataset} matches {source}'s"
                + (f" except {words(t['remapped_codes'])}, remapped" if t["remapped_codes"] else "")
                + f". The score's PSI against {source}'s validation scores: {psi_text}."
            )
            if v.champion:
                r = v.champion["results"]["main"]
                origin = v.champion["config"].get("initial_params_from")
                params = f"{origin}'s hyperparameters" if origin else "its own search"
                notes.append(
                    f"- **A separate model retrained on {v.dataset}** (`{v.champion['run']}`,"
                    f" MLflow `{v.champion.get('mlflow_run_id')}`; {params}, its own train split;"
                    f" not the champion): validation PR-AUC {_f(r['validation']['pr_auc'])},"
                    f" test PR-AUC {_f(r['test']['pr_auc'])}, test F1"
                    f" {_f(r['test']['points']['best_f1']['f1'])} at its validation best-F1"
                    " threshold."
                )
    if not rows:
        return ""
    return "\n\n".join(
        [
            "## Robustness: a lower prevalence (LI-Small)",
            "LI-Small is the same simulator with a lower illicit ratio. It was downloaded,"
            " ingested and checked with the same commands, its features built with the same"
            " code and scenarios, and it was scored by the HI-Small champion **unchanged**: first"
            " at HI-Small's own thresholds, then at thresholds fixed again on LI-Small's"
            " validation split (the model untouched).",
            "\n".join(notes),
            table(
                [
                    "dataset",
                    "split",
                    "thresholds",
                    "point",
                    "PR-AUC",
                    "flagged per 10k",
                    "precision [95%]",
                    "recall [95%]",
                    "F1",
                ],
                rows,
                "llllrrrrr",
            ),
            "Precision at fixed alert volumes on test. If the ranking were as good at the lower"
            " prevalence, precision at a fixed volume would scale with prevalence (the"
            " fourth column):",
            "![transfer](figures/validation_transfer.png)",
            table(
                [
                    "alerts per 10k",
                    "source champion on its test",
                    "unchanged on the target",
                    "source x prevalence ratio",
                    "retrained on the target (separate)",
                ],
                budget_rows,
                "rrrrr",
            ),
        ]
    )


def section_leakage(vs: Sequence[Validation]) -> str:
    parts = [
        "## Leakage checks",
        "Beyond the checks of `docs/model.md` (made-up rows), on the real data:",
    ]
    prefix_rows, identity_rows, adv_rows, notes = [], [], [], []
    for v in _full(vs):
        lk = v.part("leakage")
        for p in lk.get("prefix", []):
            worst = sorted(p["features_different"].items(), key=lambda x: -x[1]["rows_different"])[
                :4
            ]
            prefix_rows.append(
                [
                    v.dataset,
                    p["cut"],
                    p["rates"],
                    n(p["rows_compared"]),
                    n(p["values_compared"]),
                    n(p["values_different"]),
                    ", ".join(f"`{k}` {n(x['rows_different'])}" for k, x in worst) or "-",
                ]
            )
        for name, s in g(lk, "identity", "subsets", default={}).items():
            identity_rows.append(
                [
                    v.dataset,
                    name,
                    n(s["rows"]),
                    n(s["laundering"]),
                    pct(s["laundering_share"]),
                    pct(s["prevalence"], 3),
                    _f(s["pr_auc"]),
                    _prop(s["recall_budget_10"]),
                ]
            )
        start = g(lk, "attempt_start", "points", default={})
        if start:
            notes.append(
                f"- **{v.dataset}, attempts by start.** At 10 per 10k: attempts begun before"
                f" test {_prop(start['budget_10']['began_earlier'])}, begun in test"
                f" {_prop(start['budget_10']['began_in_split'])}."
            )
        for p in g(lk, "runs", "adversarial", "pairs", default=[]):
            adv_rows.append(
                [
                    v.dataset,
                    p.get("features", "all").replace("_", " "),
                    f"{p['first']} vs {p['second']}",
                    _f(p["held_out_roc_auc"]),
                    ", ".join(f"`{x['feature']}`" for x in p["top_gain"][:5]),
                    ", ".join(
                        f"`{x['feature']}` {_f(x['separation'], 2)}"
                        for x in p["top_univariate"][:5]
                    ),
                ]
            )
        perm = g(lk, "runs", "adversarial", "permutation")
        if perm:
            notes.append(
                f"- **{v.dataset}, permutation.** Test PR-AUC on a subsample (all laundering, a"
                f" quarter of the rest, reweighted) {_f(perm['reference_pr_auc'])}; with one"
                " feature permuted across rows: "
                + ", ".join(f"`{k}` {_f(x)}" for k, x in perm["permuted_pr_auc"].items())
                + "."
            )
        rs = g(lk, "runs", "random_split")
        if rs:
            notes.append(
                f"- **{v.dataset}, random split.** The champion's protocol on rows dealt into"
                f" train, validation and test at random gives test PR-AUC {_f(rs['test_pr_auc'])}"
                f" (F1 {_f(rs['test_best_f1'])}), against"
                f" {_f(g(v.champion, 'results', 'main', 'test', 'pr_auc'))} on the temporal split."
            )
        fx = lk.get("fx")
        if fx:
            dec = fx["rescored"]["decision_changes"]
            notes.append(
                f"- **{v.dataset}, dollar rates.** {fx['rates']['currencies']} currencies over"
                f" {fx['rates']['days']} days; a daily rate is at most"
                f" {_f(100 * fx['rates']['max_relative_deviation_from_period_median'], 4)}%"
                " from the"
                f" currency's median and moves at most"
                f" {_f(100 * fx['rates']['max_relative_day_to_day_change'], 4)}% from one day to"
                " the next. Pricing test with the previous day's rates moves"
                f" {n(fx['test_rows_crossing_a_rule_threshold'])} of {n(fx['test_rows'])} transfers"
                " across a rule's dollar threshold"
                f" ({n(fx['laundering_rows_crossing'])} laundering)"
                " and the champion's score by at most"
                f" {_f(fx['rescored']['max_abs_score_change'], 6)}"
                f" on {n(fx['rescored']['rows'])} rescored rows (own amount features repriced);"
                " decisions changed: "
                + ", ".join(f"{POINT_NAMES.get(k, k)} {n(x['rows'])}" for k, x in dec.items())
                + "."
            )
        hd = lk.get("high_degree")
        if hd:
            notes.append(
                f"- **{v.dataset}, high-degree segment.** {hd['accounts']} accounts reach"
                f" {hd['min_counterparties']} counterparties in train after"
                f" {_f(hd['hours_to_threshold']['min'], 1)} to"
                f" {_f(hd['hours_to_threshold']['max'], 1)}"
                f" hours (median {_f(hd['hours_to_threshold']['median'], 1)}) of"
                f" {_f(hd['train_hours'], 0)}. {n(hd['rows_before_threshold'])} train transactions"
                f" ({n(hd['laundering_before_threshold'])} laundering) touch one before it does,"
                f" out of {n(hd['rows_touching_segment'])} that touch the segment; their segment"
                " flag looks ahead. The segment features carry"
                f" {pct(sum((lk.get('segment_gain_share') or {}).values()))}"
                " of the champion's gain."
            )
        gs = lk.get("graph_snapshots")
        if gs:
            notes.append(
                f"- **{v.dataset}, graph snapshots.** {gs['rule'].capitalize()}"
                f" ({gs['lookback_days']} days)."
                f" {gs['train_days_with_partial_window']} train days see a snapshot whose window"
                " is not yet full, which is part of the graph features' drift (Stability)."
            )
    parts += [
        "**Feature timestamps (prefix check).** The silver transactions were cut at a minute,"
        " every feature rebuilt on the cut data with the same code, splits and scenarios, and"
        " every feature of every transaction before the cut compared with the full feature"
        " table. With the full data's dollar rates any difference would be a feature reading a"
        " row at or after the cut; with rates recomputed on the cut data it measures the rates'"
        " lookahead within the cut day.",
        table(
            [
                "dataset",
                "cut",
                "rates",
                "transactions compared",
                "values compared",
                "values different",
                "features most different",
            ],
            prefix_rows,
            "lllrrrl",
        )
        if prefix_rows
        else "Not run.",
        "**Identity.** The champion reads no account or pair id, but account-level features can"
        " recognise a repeat launderer. Test transactions by whether an end, or the pair, had"
        " laundering in train:",
        table(
            [
                "dataset",
                "subset",
                "transactions",
                "laundering",
                "share of test laundering",
                "prevalence",
                "PR-AUC",
                "recall at 10 per 10k [95%]",
            ],
            identity_rows,
            "llrrrrrr",
        )
        if identity_rows
        else "Not run.",
        "**Clock and split proxies.** Label-free classifiers told one split's rows from another's"
        " on every feature of the table (the six excluded from the model included, as known"
        " clocks) and on the model's features without `hour` and `weekday` (held-out ROC-AUC;"
        " 0.5 means the splits look alike):",
        table(
            [
                "dataset",
                "features",
                "pair",
                "ROC-AUC",
                "top features by gain",
                "top single features (separation 0-1)",
            ],
            adv_rows,
            "lllrll",
        )
        if adv_rows
        else "Not run.",
        "\n".join(notes),
    ]
    return "\n\n".join(parts)


def section_open_items(vs: Sequence[Validation]) -> str:
    parts = ["## Open questions of the earlier work"]
    seed_rows, control_rows, stack_rows, spike_rows, grid_rows, hp_rows = [], [], [], [], [], []
    origin_rows: list[list[str]] = []
    for v in _full(vs):
        o = v.part("open_items")
        for r in g(o, "seeds", "runs", default=[]):
            seed_rows.append(
                [
                    v.dataset,
                    r["run"],
                    str(r["seed"]),
                    str(r["rounds"]),
                    _f(r["validation_pr_auc"]),
                    _f(r["test_pr_auc"]),
                    _f(r["test_best_f1"]),
                    pct(r["test_recall_budget_10"]),
                ]
            )
        sp = g(o, "seeds", "spread")
        if sp:
            seed_rows.append(
                [
                    v.dataset,
                    "**mean ± sd**",
                    "",
                    "",
                    f"{_f(sp['validation_pr_auc']['mean'])} ± {_f(sp['validation_pr_auc']['sd'])}",
                    f"{_f(sp['test_pr_auc']['mean'])} ± {_f(sp['test_pr_auc']['sd'])}",
                    f"{_f(sp['test_best_f1']['mean'])} ± {_f(sp['test_best_f1']['sd'])}",
                    pct(sp["test_recall_budget_10"]["mean"])
                    + " ± "
                    + pct(sp["test_recall_budget_10"]["sd"]),
                ]
            )
        for r in g(o, "controls", "runs", default=[]):
            if r.get("leaf_density") or r.get("by_origin"):
                origin_rows.append(
                    [
                        v.dataset,
                        r["run"],
                        _f(g(r, "leaf_density", "laundering_vs_licit_density_roc_auc")),
                        _f(g(r, "leaf_density", "within_density_decile_roc_auc")),
                        _f(g(r, "by_origin", "attempts_begun_in_train", "roc_auc")),
                        _f(g(r, "by_origin", "attempts_begun_in_validation", "roc_auc")),
                        _f(g(r, "by_origin", "untyped", "roc_auc")),
                    ]
                )
            fmt = {k: x["roc_auc"] for k, x in r["by_payment_format"].items()}
            codes = g(v.features, "codes", "payment_format", default=[])
            fmt_text = ", ".join(
                f"{codes[int(float(k))] if codes and float(k) < len(codes) else k} {_f(x, 2)}"
                for k, x in fmt.items()
            )
            control_rows.append(
                [
                    v.dataset,
                    r["run"],
                    _f(r["pr_auc"], 4),
                    pct(r["prevalence"], 3),
                    _f(r["roc_auc"]),
                    _f(r["typed_vs_licit_roc_auc"]),
                    _f(r["untyped_vs_licit_roc_auc"]),
                    _f(r["within_payment_format_roc_auc"]),
                    _f(r.get("within_train_density_roc_auc")),
                    _f(g(r, "train_density", "laundering_vs_licit_roc_auc")),
                    _f(g(r, "train_density", "spearman_with_score_licit"), 2),
                    fmt_text,
                    _f(r.get("spearman_with_champion"), 2),
                ]
            )
        s = o.get("stacking")
        if s:
            b = s.get("blend") or {}
            stack_rows.append(
                [
                    v.dataset,
                    ", ".join(_f(f["oof_pr_auc"]) for f in s["folds"]),
                    _f(s["train_oof_pr_auc"]),
                    _f(s["validation_fold_mean_pr_auc"]),
                    _f(s["test_fold_mean_pr_auc"]),
                    _f(s["psi_train_oof_to_validation"], 2),
                    f"{s.get('stack_rounds')} / {s.get('champion_rounds')}",
                    _f(s.get("stack_test_pr_auc")),
                    _f(g(b, "test", "pr_auc")),
                    _f(g(b, "test", "best_f1", "f1")),
                    _f(g(b, "test", "champion_pr_auc")),
                ]
            )
        a = o.get("activity_spike")
        if a:
            for split in ("train", "validation", "test"):
                e = a["by_split"].get(split)
                if e:
                    spike_rows.append(
                        [
                            v.dataset,
                            split,
                            _f(e["per_10k"], 1),
                            pct(e["periodic"] / max(e["candidates"], 1)),
                            _f(e["not_periodic_per_10k"], 1),
                            _f(e["at_configured_ratio_per_10k"], 1),
                            _f(e["at_configured_ratio_not_periodic_per_10k"], 1),
                        ]
                    )
        gr = o.get("grids")
        if gr:
            for sid, e in gr["strategies"].items():
                grid_rows.append(
                    [
                        v.dataset,
                        sid,
                        f"{e['first_grid_l2']:g}",
                        f"{e['reported_l2']:g}",
                        pct(e["first_grid_test"]["recall_transactions"]),
                        pct(e["reported_test"]["recall_transactions"]),
                        pct(e["first_grid_test"]["recall_attempts"]),
                        pct(e["reported_test"]["recall_attempts"]),
                    ]
                )
        h = o.get("hyperparameters")
        if h and h.get("probes"):
            for p in h["probes"]:
                hp = p["params"]
                hp_rows.append(
                    [
                        v.dataset,
                        p["run"],
                        _f(p["validation_pr_auc"]),
                        str(p["rounds"]),
                        f"lr {hp['learning_rate']:.3f}, leaves {hp['num_leaves']}, min child"
                        f" {hp['min_child_samples']}, pos weight {hp['scale_pos_weight']:.1f}",
                    ]
                )
            hp_rows.append(
                [
                    v.dataset,
                    "champion (parameters from " + str(h["initial_params_from"]) + ")",
                    _f(h["champion_validation_pr_auc"]),
                    "",
                    "",
                ]
            )
    borrowed = [
        (v.dataset, g(v.champion, "config", "initial_params_from"))
        for v in _full(vs)
        if g(v.champion, "config", "initial_params_from")
    ]
    spike_days = []
    for v in _full(vs):
        for d in g(v.part("open_items"), "activity_spike", "days", default=[]):
            if d["weekday"] == "Friday" and d["split"] != "tail":
                spike_days.append(
                    [
                        v.dataset,
                        d["day"],
                        d["split"],
                        n(d["candidates"]),
                        _f(d["median_ratio"], 2),
                        pct(d["sent_7_days_before"]),
                        pct(d["sent_14_days_before_only"]),
                        n(d["at_configured_ratio"]),
                    ]
                )
    parts += [
        "**Seeds.** The champion's protocol again with other seeds; a seed changes"
        " LightGBM's randomness and the sample of licit train rows. Thresholds fixed on each"
        " run's validation scores, test read once.",
        table(
            [
                "dataset",
                "run",
                "seed",
                "rounds",
                "validation PR-AUC",
                "test PR-AUC",
                "test F1 (best-F1)",
                "test recall at 10 per 10k",
            ],
            seed_rows,
            "llrrrrrr",
        )
        if seed_rows
        else "Not run.",
        "**The shuffled-label control.** Controls trained like the champion's (labels permuted"
        " over all of train, the champion's hyperparameters and rounds, no early stopping), with"
        " other permutations, scored on validation; the champion's own control file is"
        " `control-champion`. ROC-AUC within payment format is the positive-weighted mean of the"
        " ROC-AUC inside each format with at least 20 laundering rows. *Train density* is how"
        " common a transfer's kind is in train: the share of a 5% train sample in the same cell"
        " of payment format, currencies, route and amount decile (no label read); the next"
        " columns give the ROC-AUC within its deciles, how laundering ranks on it against licit"
        " transfers, and its rank correlation with the control's score on licit transfers.",
        table(
            [
                "dataset",
                "control",
                "PR-AUC",
                "prevalence",
                "ROC-AUC",
                "typed vs licit",
                "untyped vs licit",
                "within payment format",
                "within train-density decile",
                "density: laundering vs licit",
                "density vs score (licit, rank corr.)",
                "by payment format",
                "rank correlation with the champion",
            ],
            control_rows,
            "llrrrrrrrrrlr",
        )
        if control_rows
        else "Not run.",
        "The same controls in their own trees and by where the laundering comes from. *Leaf"
        " density* is, for a validation row, the mean over the control's trees of log(1 +"
        " training rows of a train sample in the row's leaf): what a model fitted to noise can"
        " rank by. The last three columns are the control's ROC-AUC against all licit rows for"
        " laundering of attempts that began in train (whose earlier transfers the control saw),"
        " of attempts that began later, and untyped laundering.",
        table(
            [
                "dataset",
                "control",
                "density: laundering vs licit",
                "within leaf-density decile",
                "begun in train",
                "begun later",
                "untyped",
            ],
            origin_rows,
            "llrrrrr",
        )
        if origin_rows
        else "",
        "**Dollar-weighted ranking.** See *Laundered dollars reached*.",
        "**The stacking protocol.** The stacked model is trained on the out-of-fold GNN score of"
        " train (fold 0's rows scored by the model of fold 1, which comes after them, and fold"
        " 1's by fold 0's) and meets the mean of both fold models on validation and test. For"
        " comparison, a logistic blend of the champion's and the GNN's logits fitted on"
        " validation, where both are out of sample (thresholds on validation, test once):",
        table(
            [
                "dataset",
                "train OOF PR-AUC by fold",
                "train OOF PR-AUC",
                "validation PR-AUC",
                "test PR-AUC",
                "PSI train OOF to validation",
                "rounds stacked / champion",
                "stacked test PR-AUC",
                "blend test PR-AUC",
                "blend test F1",
                "champion test PR-AUC",
            ],
            stack_rows,
            "lrrrrrrrrrr",
        )
        if stack_rows
        else "Not run.",
        "**`activity_spike` from validation to test.** The scenario compares a day's outflow with"
        " the account's daily mean over the previous 7 days. An account paying the same amount"
        " every week has a 7-day mean of a seventh of it (ratio about 7); one paying every other"
        " week has nothing in the previous 7 days. *Periodic* candidates are those whose account"
        " also sent 7 days before, or 14 days before with nothing in between (silver"
        " transactions, no label):",
        table(
            [
                "dataset",
                "split",
                "candidates per 10k",
                "periodic",
                "not periodic per 10k",
                "at the configured ratio per 10k",
                "of which not periodic",
            ],
            spike_rows,
            "llrrrrr",
        )
        if spike_rows
        else "Not run.",
        table(
            [
                "dataset",
                "Friday",
                "split",
                "candidates",
                "median ratio",
                "sent 7 days before",
                "sent 14 days before only",
                "at the configured ratio",
            ],
            spike_days,
            "lllrrrrr",
        )
        if spike_days
        else "",
        "**The two widened prioritisation grids.** The queue's combiners fitted again on"
        " validation with the penalty grid of the first run (from 1e-4), test measured at the"
        " configured capacity, against the reported run. The capacity grid feeds no fitted"
        " choice, only the reported curve.",
        table(
            [
                "dataset",
                "strategy",
                "penalty, first grid",
                "penalty, reported",
                "test transactions, first grid",
                "reported",
                "test attempts, first grid",
                "reported",
            ],
            grid_rows,
            "llrrrrrr",
        )
        if grid_rows
        else "Not run.",
        "**Borrowed hyperparameters.** "
        + (
            "; ".join(f"{d} reused {s}'s search" for d, s in borrowed) + ". "
            if borrowed
            else "Every dataset had its own search. "
        )
        + "A seeded random draw from the same search space, each fitted with early stopping"
        + (
            f" counted from round {min_rounds} on (every draw keeps at least {min_rounds} trees,"
            " so a draw whose first tree scores best still says something about its region)"
            if (
                min_rounds := max(
                    (r.get("min_rounds") or 0 for v in _full(vs) for r in v.runs.values()),
                    default=0,
                )
            )
            > 1
            else ""
        )
        + " and scored on the full validation split only (test not read):",
        table(["dataset", "draw", "validation PR-AUC", "rounds", "parameters"], hp_rows, "llrrl")
        if hp_rows
        else "Not run.",
        (
            f"{words(one_round)} kept a single tree: validation PR-AUC fell from the second"
            " round on, so early stopping returned the first. Those draws stop too early to say"
            " much about their region of the search space."
        )
        if (one_round := [f"{r[0]} {r[1]}" for r in hp_rows if r[3] == "1"])
        else "",
    ]
    return "\n\n".join(p for p in parts if p)


def section_register(register: Sequence[Finding]) -> str:
    parts = [
        "## Findings register",
        "Generated by the rules of `fincrime.validation_findings` from the validation as first"
        " run; the same entries are in `docs/validation_findings.yaml`. Each finding shows the"
        " evidence as found, what was done about it (*fixed*, *mitigated*, or *accepted* with"
        " the reason), the files changed, and the same rule run again on the current"
        " artefacts. Any modelling or threshold choice below was made on validation and test"
        " read once after it; where a finding could only be acted on with test already read,"
        " the entry says so and nothing was chosen.",
    ]
    for f in register:
        evidence = yaml.safe_dump(f["evidence"], sort_keys=False, width=100).rstrip()
        block = (
            f"### {f['id']} ({f['severity']}, {f.get('status', 'open')}): {f['title']}\n\n"
            f"*Component:* {f['component']}. *Datasets:* {', '.join(f['datasets'])}.\n\n"
            f"*Recommendation:* {f['recommendation']}\n\n"
            f"<details><summary>Evidence as found</summary>\n\n```yaml\n{evidence}\n```\n\n"
            "</details>"
        )
        res = f.get("resolution")
        if res:
            again = res["recheck"]
            recheck = (
                "the rule no longer raises it."
                if not again["raised"]
                else f"the rule still raises it, {again['severity']}: {again['title']}."
            )
            block += f"\n\n*{f['status'].capitalize()}.* {res['action']}"
            if res.get("files"):
                block += " Files: " + ", ".join(f"`{x}`" for x in res["files"]) + "."
            block += f"\n\n*Re-check on the current artefacts:* {recheck}"
            if res.get("evidence_after"):
                after = yaml.safe_dump(res["evidence_after"], sort_keys=False, width=100).rstrip()
                block += (
                    "\n\n<details><summary>Evidence now</summary>\n\n```yaml\n"
                    f"{after}\n```\n\n</details>"
                )
        parts.append(block)
    criteria = []
    for rule in RULES:
        doc = " ".join((rule.__doc__ or "").split())
        criteria.append(f"- `{rule.__name__}`: {doc}")
    parts.append(
        "**Severity rules.** " + "high: changes what the monitoring catches or a"
        " reported result does not hold; medium: a measured weakness to address before"
        " relying on the number; low: limited effect, or a point of method. Each rule:\n\n"
        + "\n".join(criteria)
    )
    return "\n\n".join(parts)


def section_limits(vs: Sequence[Validation]) -> str:
    full = _full(vs)
    no_hp = [v.dataset for v in full if not g(v.part("open_items"), "hyperparameters", "probes")]
    fits = sorted(r["fit_s"] for v in full for r in v.runs.values() if r.get("fit_s"))
    fit_minutes = fits[len(fits) // 2] / 60 if fits else None
    counts = []
    for v in full:
        n_seeds = sum(name.startswith("seed-") for name in v.runs)
        n_controls = sum(
            name.startswith("control-") and name != "control-champion" for name in v.runs
        )
        n_hp = sum(name.startswith("hp-") for name in v.runs)
        # The counts above already say when a kind of rerun is absent.
        counted = {"seeds", "controls", "hyperparameters"}
        missing = [k for _, k in RUN_PREFIXES if k not in _run_kinds(v) and k not in counted]
        counts.append(
            f"{v.dataset}: {n_seeds} other seeds, {n_controls} new permutations, {n_hp}"
            " hyperparameter draws"
            + (f", no {words([m.replace('_', ' ') for m in missing])}" if missing else "")
        )
    return "\n\n".join(
        [
            "## Limits of this validation",
            "- **Few reruns.** "
            + "; ".join(counts)
            + (
                f". A refit took {fit_minutes:.0f} minutes at the median on this workstation"
                if fit_minutes
                else ""
            )
            + "; spreads from so few runs are rough.",
            "- **Labels are complete.** Below-the-line bands are measured, not sampled; a real"
            " review would only see its sample (the last column shows what 100 would find).",
            "- **Few days.** Test spans a few days per dataset, so per-day numbers have wide"
            " intervals and a weekly pattern cannot be checked out of time.",
            "- **The GNN was not rerun with other seeds**, only the champion; the GNN's spread is"
            " unknown.",
            "- **Hyperparameters**: the random draw is a probe, not a search"
            + (f"; it was not run on {words(no_hp)}" if no_hp else "")
            + ".",
            "- **Robustness** covers one other dataset (LI-Small) from the same simulator; it"
            " does not say how the model would do on another bank's data.",
            "- **Synthetic data.** Every conclusion is about AMLworld; the method carries over,"
            " the numbers do not.",
        ]
    )


RUN_PREFIXES = (
    ("seed-", "seeds"),
    ("control-", "controls"),
    ("hp-", "hyperparameters"),
    ("random-split", "random_split"),
    ("adversarial", "adversarial"),
)


def _run_kinds(v: Validation) -> list[str]:
    """The ``validate-runs`` kinds whose results are on disk."""
    return [
        kind
        for prefix, kind in RUN_PREFIXES
        if any(name.startswith(prefix) and name != "control-champion" for name in v.runs)
    ]


def section_reproduce(vs: Sequence[Validation]) -> str:
    full = _full(vs)
    commands = [f"fincrime validate-spark --dataset {v.dataset}" for v in full]
    for v in full:
        for p in g(v.part("leakage"), "prefix", default=[]):
            rates = " --rates prefix" if p["rates"] == "prefix" else ""
            commands.append(
                f"fincrime validate-prefix --dataset {v.dataset} --cut {p['cut']}{rates}"
            )
    commands += [
        f"fincrime validate-runs --dataset {v.dataset} --what {' '.join(_run_kinds(v))}"
        for v in full
        if _run_kinds(v)
    ]
    commands += [
        f"fincrime validate-transfer --dataset {v.dataset} --model-from {s}"
        for v in vs
        for s in v.transfers
    ]
    commands += [
        f"fincrime train --dataset {v.dataset} --trials 1 --start-from"
        f" {v.champion['config'].get('initial_params_from')} --no-ablations --run-name"
        f" {v.champion['run']}"
        for v in vs
        if v.transfers and v.champion and not v.full
    ]
    commands += [f"fincrime validate --dataset {v.dataset}" for v in full]
    commands.append("fincrime validation-report --dataset " + " ".join(v.dataset for v in vs))
    return "\n\n".join(
        [
            "## Reproduce",
            "```\n" + "\n".join(commands) + "\n```",
            "`fincrime validation-pipeline` runs the same steps as a Prefect flow. HI-Medium's"
            " Spark steps need `FINCRIME_SPARK_MASTER=local[8]` and"
            " `FINCRIME_DRIVER_MEMORY=9g`, as its features do.",
        ]
    )


def write_validation_doc(
    validations: Sequence[Validation], register: Sequence[Finding], path: Path
) -> Path:
    names = words([v.dataset for v in validations])
    text = "\n\n".join(
        [
            f"# Independent validation: AMLworld {names}",
            "Generated by `fincrime validation-report --dataset "
            + " ".join(v.dataset for v in validations)
            + "` from the aggregates of `fincrime validate` and its companion commands; every"
            " number below is recomputed from them on each run. The figures and tables are"
            " aggregate statistics derived from IBM's **AMLworld** synthetic data (Altman et al.,"
            " NeurIPS 2023), released under the [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)"
            " licence; no record of the data, no account and no score appears here. Model cards:"
            " [LightGBM champion](model_cards/lightgbm_champion.md),"
            " [GNN challenger](model_cards/gnn_challenger.md),"
            " [rules engine](model_cards/rules_engine.md).",
            section_scope(validations),
            section_summary(register),
            section_performance(validations),
            section_stability(validations),
            section_below_line(validations),
            section_coverage(validations),
            section_untyped(validations),
            section_dollars(validations),
            section_transfer(validations),
            section_leakage(validations),
            section_open_items(validations),
            section_register(register),
            section_limits(validations),
            section_reproduce(validations),
        ]
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path
