"""``docs/model.md``: the transaction model's features, protocol and results, from aggregates.

Every number comes from the ``metrics.json`` of each dataset's latest run and from
``features.json``; the prose around them states what the code does.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fincrime.history import WINDOWS
from fincrime.model import ABLATIONS, BUDGETS, RULES_BUDGET, SPACE
from fincrime.model_report import ModelResult
from fincrime.scenarios import TYPOLOGIES, UNTYPED
from fincrime.writeup import _missing, n, pct, table, words

GROUP_TEXT = {
    "own": (
        "the transaction itself",
        "US-dollar amount and its log, payment format, both currencies, cross-bank,"
        " cross-currency, self-transfer, hour, weekday, round amounts (100, 1,000, whole units)",
        "its own fields",
    ),
    "history": (
        "sender (`s_`) and receiver (`r_`) history",
        "per window of " + ", ".join(WINDOWS) + ": transfers and USD sent and received, distinct"
        " counterparties paid and paid by, distinct counterparty banks and own-side currencies,"
        " ACH share, USD out over USD in; minutes since the previous transfer and since the first,"
        " and the number of earlier transfers",
        "the account's transfers in the window before the transaction's minute",
    ),
    "pair": (
        "the (sender, receiver) pair",
        "earlier transfers sender to receiver (count, USD, minutes since the last) and back"
        " (count, minutes since the last)",
        "every earlier transfer between the two",
    ),
    "pattern": (
        "local patterns (graph-feature-preprocessor style)",
        "transfers receiver to sender (2-step cycle); distinct accounts on a path receiver to"
        " sender (3-step cycle) and sender to receiver; distinct accounts that paid the sender and"
        " reached the receiver through another account (the transaction completes a"
        " scatter-gather)",
        "transfers of the 3 days before the minute; each 2-hop path in time order; no"
        " high-degree intermediary",
    ),
    "graph": (
        "graph snapshot (igraph)",
        "in- and out-degree, PageRank, k-core number, size of the weakly connected component,"
        " mean degree of payees and payers, mutual counterparties",
        "the graph of the 7 days before the transaction's day (midnight to midnight)",
    ),
    "rules": (
        "rules engine",
        "per account scenario and end: score of the latest candidate and minutes since it; per"
        " transaction scenario: whether the transaction is a candidate",
        "candidates whose evaluation point had ended (account scenarios); the transaction and"
        " earlier rows (transaction scenarios)",
    ),
    "segment": (
        "high-degree segment",
        "whether the sender and the receiver are high-degree accounts",
        "the train split, as in the rules engine",
    ),
}


def _f(value: Any, digits: int = 3) -> str:
    return "-" if _missing(value) else f"{float(value):.{digits}f}"


def _point(r: ModelResult, split: str, point: str, model: str = "main") -> dict[str, Any]:
    return r.point(split, point, model) or {}


def section_features(results: Sequence[ModelResult]) -> str:
    spec = results[0].features
    groups = spec["groups"]
    rows = [
        [GROUP_TEXT[g][0], len(groups[g]), GROUP_TEXT[g][1], GROUP_TEXT[g][2]]
        for g in groups
        if g in GROUP_TEXT
    ]
    return "\n\n".join(
        [
            "## Features",
            f"`fincrime features` computes {len(spec['features'])} features for every"
            " transaction with Spark (`src/fincrime/features.py`) and writes them to"
            " `gold/features/`. Each is a function of the transaction's own fields and of rows"
            " **strictly before** its timestamp. The clock has minute resolution, so rows of the"
            " same minute do not see each other: nothing in the data says which of two transfers"
            " of the same minute came first. That is the tie rule of every group below.",
            table(["group", "features", "what", "computed from"], rows, "lrll"),
            "- **History without quadratic cost.** A sliding window frame in Spark recomputes"
            " each frame, which is quadratic in an account's transfers, and a few accounts have"
            " hundreds of thousands. `fincrime.history` sorts each account's transfers once and"
            " answers every window by binary search on cumulative sums; distinct counts use the"
            " same search on intervals `(t, min(next occurrence, t + window)]`. Spark groups the"
            " rows by account bucket and calls it through `applyInPandas`.",
            "- **Graph snapshots.** One graph per day (the transfers of the previous 7 days, self"
            " transfers left out) instead of one per transaction keeps igraph tractable; a"
            " trailing window keeps the snapshots alike in size from the eighth day on, so that a"
            " degree means the same in train and test. Transfers of the transaction's own day"
            " before it are covered by the history features.",
            "- **Patterns.** Every two-hop path `a -> w -> b` of the last 3 days whose first"
            " transfer is no later than its second is joined to the transactions it can explain;"
            " high-degree accounts are never the middle `w`, which bounds the join. A cycle"
            " through the transaction uses only transfers before it (tested). Longer cycles, up"
            " to 6 hops, enter through the rules' cycle scenario.",
            "- **Rule features.** The rules engine runs on every split, train included, at the"
            " same dollar rates. An account candidate counts from the end of its evaluation point"
            " (the daily batch that computes it), not from its last transfer: seeing a candidate"
            " at its last transfer would reveal that no later transfer joined it that day. A cycle"
            " is made of whole days' transfers, so it counts from the midnight after its last"
            " one. On validation, test and the tail the candidates are identical to those of"
            " `fincrime rules`.",
            "- **Two documented exceptions.** The US-dollar rate of a currency on a day is computed"
            " over that day's cross-currency transfers (`gold/profile/fx_rates`); in AMLworld the"
            " implied rates vary by less than 2e-4 over the whole period, so they carry no"
            " information about later rows. The high-degree segment comes from the whole train"
            " split, as in the rules engine: a lookahead inside train only, since validation and"
            " test see train as their past.",
            "- **No labels.** The job reads the transactions through the rules engine's column"
            " list, which has no label, and never reads the patterns file.",
            _excluded_note(results),
        ]
    )


def _excluded_note(results: Sequence[ModelResult]) -> str:
    excluded = results[0].metrics["features"].get("excluded") or []
    if not excluded:
        return ""
    used = results[0].metrics["features"]["count"]
    ratios = []
    for r in results:
        for medians in r.drift.values():
            if medians.get("train") and medians.get("validation") is not None:
                ratios.append(medians["validation"] / medians["train"])
    spread = (
        f" On the validation split their medians are {_f(min(ratios), 1)} to"
        f" {_f(max(ratios), 1)} times those of train."
        if ratios
        else ""
    )
    return (
        f"- **Left out of the model.** {len(excluded)} features of the table are not used: "
        + ", ".join(f"`{f}`" for f in excluded)
        + ". They count or age an account's or a pair's whole visible past, so they grow with"
        " the time since the data start and act as a clock that test is always past."
        + spread
        + " The windowed counts carry the same information without the drift. The model uses"
        f" the other {used}."
    )


def section_checks() -> str:
    return "\n\n".join(
        [
            "## Leakage checks",
            "Tests on made-up rows (`tests/test_features.py`, `tests/test_model.py`):",
            "- **Later rows do not matter.** The whole feature job runs twice: on a made-up"
            " dataset, and on the same dataset after every row past a cut-off minute was"
            " dropped, changed (amounts, receivers) or added to, with the label column removed and"
            " no patterns file. Every feature of every transaction up to the cut-off is identical"
            " in both runs. This test found a real leak during development: the rules engine"
            " priced currencies with rates computed from all rows, so a later row could change an"
            " earlier candidate's score; the features now pass the gold rates to it.",
            "- **No label is read.** The second run above has no label column at all; the source"
            " of the feature modules names no label, pattern or typology outside docstrings.",
            "- **Cycles ignore later edges.** A three-step cycle through a transaction counts only"
            " paths whose transfers are all earlier, in time order, inside the window.",
            "- **Rule candidates count from the end of their evaluation point.**",
            "- **Split boundaries.** Each row carries the split of its timestamp; training reads"
            " train and validation, fixes every threshold on validation, and reads test (and the"
            " tail) only after that, once (the test records the order of reads).",
            "- **Metrics.** Precision-recall, average precision, ROC-AUC, best-F1 and budget"
            " thresholds on hand-computed examples, and against scikit-learn on random scores;"
            " the account and attempt scores against `fincrime.splits`' own unit labels.",
            "On the real data: training on shuffled labels (same features, same"
            " hyperparameters) collapses the score (see the ablation table).",
            "- **How the control samples.** Train keeps every laundering row and a quarter of the"
            " rest, so which rows it holds depends on the real labels. The control therefore"
            " permutes the labels over the whole train split first and then samples as the"
            " model does: its train rows carry no trace of the real labels.",
        ]
    )


def section_protocol(results: Sequence[ModelResult]) -> str:
    config = results[0].metrics["config"]
    rows = []
    for r in results:
        c = r.metrics["config"]
        h = r.metrics["hyperparameters"]
        loaded = r.metrics["rows"]
        rows.append(
            [
                r.dataset,
                f"{n(loaded['train_rows'])} ({n(loaded['train_laundering'])})",
                pct(c["negative_rate"], 0),
                f"{n(loaded['early_stopping_rows'])} ({pct(c['validation_negative_rate'], 0)})",
                len(r.metrics.get("search") or []),
                r.metrics["best_iteration"],
                _f(h["learning_rate"], 3),
                h["num_leaves"],
                h["min_child_samples"],
                _f(h["feature_fraction"], 2),
                _f(h["bagging_fraction"], 2),
                _f(h["lambda_l2"], 3),
                _f(h["scale_pos_weight"], 2),
                _f(r.metrics["threshold"]["value"], 4),
            ]
        )
    return "\n\n".join(
        [
            "## Protocol",
            "- **Splits.** The temporal 60/20/20 split of `fincrime splits` (cut-offs computed on"
            " the documented period); the rows after it are the separate tail set, never trained"
            " or tuned on.",
            "- **Class imbalance.** Train keeps every laundering transaction and a share of the"
            " licit ones, drawn from the transaction id (a SHA-256 digest, so the draw depends on"
            " neither the label nor the row order); `scale_pos_weight` is searched. Sampling"
            " shifts the scores, which are therefore not probabilities, but every threshold is"
            " set on the full validation split. Validation and test are never sampled for"
            " evaluation; where validation's licit rows are sampled, it is only for early"
            " stopping and the search.",
            "- **Search.** Optuna's TPE sampler (seed 42) over learning rate"
            f" ({SPACE['learning_rate'][0]:g} to {SPACE['learning_rate'][1]:g}), leaves, minimum"
            " leaf size, feature and row subsampling, L2 penalty and `scale_pos_weight`; each"
            f" trial stops early after {config['early_stopping_rounds']} rounds without a gain"
            f" in validation average precision (at most {n(config['max_rounds'])} rounds), and"
            " the best trial's model is the final model. Validation average precision rises"
            " slowly and unevenly over the first hundred rounds, so a shorter patience stopped"
            " good trials after a handful of rounds."
            " The study is stored in SQLite and each fitted model is saved as soon as it"
            " exists, so an interrupted run resumes where it stopped instead of starting"
            " over.",
            *(_search_note(r) for r in results if _search_note(r)),
            *(_rounds_note(r) for r in results if _rounds_note(r)),
            "- **Operating points**, all fixed on validation before test is read: the threshold"
            " of the best validation F1 (*the* threshold), the thresholds that flag 1, 2, 5, 10,"
            " 20, 50 and 100 transactions per 10,000 validation transactions, and the one that"
            " flags as many validation transactions as the rules at their chosen thresholds.",
            "- **Test** and the tail are then scored once with the final model and the"
            " ablations. Units are those of `fincrime.splits`: a transaction, an account"
            " (flagged when a flagged transaction of the split touches it) and an attempt"
            " (detected when one of its transactions in the split is flagged).",
            "- **Explanations.** Feature importance by gain, and SHAP values from LightGBM's"
            " `pred_contrib`: the mean absolute value over a validation sample, and per"
            " transaction for the test transactions flagged at 100 per 10,000 (every alert at"
            " any budget up to that), saved to `gold/model/<run>/shap_test/` for reason codes.",
            table(
                [
                    "dataset",
                    "train rows (laundering)",
                    "licit kept",
                    "early-stopping rows (licit kept)",
                    "trials",
                    "rounds",
                    "learning rate",
                    "leaves",
                    "min leaf",
                    "feature frac.",
                    "row frac.",
                    "L2",
                    "pos. weight",
                    "threshold",
                ],
                rows,
            ),
        ]
    )


def _metric_row(label: str, values: dict[str, Any], split: dict[str, Any] | None) -> list[str]:
    return [
        label,
        _f((split or {}).get("pr_auc")),
        _f((split or {}).get("roc_auc")),
        n(values.get("flagged")),
        _f(values.get("flagged_per_10k"), 1),
        pct(values.get("precision")),
        pct(values.get("recall")),
        _f(values.get("f1")),
        pct(values.get("account_recall")),
        pct(values.get("attempt_recall")),
        pct(values.get("untyped_recall")),
    ]


METRIC_HEADER = [
    "split",
    "PR-AUC",
    "ROC-AUC",
    "flagged",
    "per 10k",
    "precision",
    "recall",
    "F1",
    "account recall",
    "attempt recall",
    "untyped recall",
]


def section_results(r: ModelResult) -> str:
    rows = []
    for split in ("validation", "test", "tail", "test_with_tail"):
        values = r.split(split)
        if values:
            label = "test + tail" if split == "test_with_tail" else split
            rows.append(_metric_row(label, values["points"]["best_f1"], values))
    budget_rows = []
    test = r.split("test") or {}
    for b in BUDGETS:
        v = _point(r, "test", f"budget_{b:g}")
        budget_rows.append(
            [
                f"{b:g}",
                n(v.get("flagged")),
                _f(v.get("flagged_per_10k"), 1),
                pct(v.get("precision")),
                pct((test.get("precision_at_k") or {}).get(f"{b:g}")),
                pct(v.get("recall")),
                pct(v.get("account_recall")),
                pct(v.get("attempt_recall")),
            ]
        )
    volume = _point(r, "test", "rules_volume")
    if volume:
        budget_rows.append(
            [
                "rules' volume",
                n(volume.get("flagged")),
                _f(volume.get("flagged_per_10k"), 1),
                pct(volume.get("precision")),
                "-",
                pct(volume.get("recall")),
                pct(volume.get("account_recall")),
                pct(volume.get("attempt_recall")),
            ]
        )
    return "\n\n".join(
        [
            f"### {r.dataset}",
            "At the best-F1 threshold chosen on validation:",
            table(METRIC_HEADER, rows),
            "At alert budgets (thresholds from validation, applied to test; precision@k ranks"
            " test itself):",
            table(
                [
                    "budget (per 10k)",
                    "flagged",
                    "per 10k",
                    "precision",
                    "precision@k",
                    "recall",
                    "account recall",
                    "attempt recall",
                ],
                budget_rows,
            ),
        ]
    )


def section_comparison(results: Sequence[ModelResult]) -> str:
    rows = []
    for r in results:
        rules = r.metrics.get("rules") or {}
        best_budget = rules.get("best_f1_budget_alerts_per_10k")
        for key, label in (
            ("test:chosen", f"rules, chosen (alert budget {RULES_BUDGET:g} per 10k)"),
            ("test:best_f1", f"rules, best-F1 alert budget ({_f(best_budget, 0)} per 10k)"),
        ):
            p = r.rules(key)
            if p:
                n_test = (r.split("test") or {}).get("transactions")
                per = 10_000 * p["flagged_transactions"] / n_test if n_test else None
                rows.append(
                    [
                        r.dataset,
                        label,
                        "test",
                        _f(per, 1),
                        pct(p["transaction_precision"]),
                        pct(p["transaction_recall"]),
                        _f(p["transaction_f1"]),
                        pct(p["account_recall"]),
                        pct(p["attempt_recall"]),
                    ]
                )
        for point, label in (
            ("best_f1", "LightGBM, best-F1 threshold"),
            ("budget_10", f"LightGBM, {RULES_BUDGET:g} flagged per 10k"),
            ("rules_volume", "LightGBM, the rules' flagged volume"),
        ):
            v = _point(r, "test", point)
            if v:
                rows.append(
                    [
                        r.dataset,
                        label,
                        "test",
                        _f(v.get("flagged_per_10k"), 1),
                        pct(v.get("precision")),
                        pct(v.get("recall")),
                        _f(v.get("f1")),
                        pct(v.get("account_recall")),
                        pct(v.get("attempt_recall")),
                    ]
                )
        v = _point(r, "test_with_tail", "best_f1")
        if v:
            rows.append(
                [
                    r.dataset,
                    "LightGBM, best-F1 threshold",
                    "test + tail",
                    _f(v.get("flagged_per_10k"), 1),
                    pct(v.get("precision")),
                    pct(v.get("recall")),
                    _f(v.get("f1")),
                    "-",
                    "-",
                ]
            )
        for model, f1 in (r.metrics.get("paper_f1_reported") or {}).items():
            if model == "GIN":
                continue
            rows.append(
                [
                    r.dataset,
                    f"{model} (Altman et al. 2023, reported)",
                    "their test",
                    "-",
                    "-",
                    "-",
                    _f(f1 / 100),
                    "-",
                    "-",
                ]
            )
    return "\n\n".join(
        [
            "## Comparison with the rules and the paper",
            table(
                [
                    "dataset",
                    "system",
                    "scored on",
                    "flagged per 10k",
                    "precision",
                    "recall",
                    "F1",
                    "account recall",
                    "attempt recall",
                ],
                rows,
                "lllrrrrrr",
            ),
            "- **The rules** are those of `docs/rules.md`, on the same splits and units, from"
            " `gold/rules/evaluation.json`. Their budget counts alerts, and an account alert"
            " flags every transaction it links, so at 10 alerts per 10,000 they flag far more"
            " than 10 transactions per 10,000; the row *at the rules' flagged volume* gives the"
            " model the same number of flagged validation transactions.",
            "- **The paper's numbers are reported, not reproduced**: minority-class F1 of Table 2"
            " of Altman et al. (arXiv:2306.16424v3), copied here. The protocols differ: their"
            " 60/20/20 split orders the transaction indices of the whole file by time, so their"
            " test set includes the rows after the documented period, which this project keeps"
            " as a separate tail (the *test + tail* row is the closest analogue, with different"
            " cut-offs); the paper does not say how its F1 threshold was set (its appendix"
            " figures mark a threshold of 0.5); its graph features come from IBM's Graph Feature"
            " Preprocessor (scatter-gather in 6-hour windows, temporal and simple cycles up to"
            " length 10 in 1-day windows, vertex statistics) rather than the features here; and"
            " its numbers are means over several runs, these are one run.",
        ]
    )


def section_ablation(results: Sequence[ModelResult]) -> str:
    rows = []
    for r in results:
        for model, label in (
            ("main", "all features"),
            *((a, "without " + " and ".join(g) + " features") for a, g in ABLATIONS.items()),
            ("shuffled_labels", "shuffled train labels"),
        ):
            val = r.split("validation", model)
            if not val:
                continue
            test = r.split("test", model) or {}
            rows.append(
                [
                    r.dataset,
                    label,
                    _f(val.get("pr_auc")),
                    _f(val.get("roc_auc")),
                    _f(val["points"]["best_f1"].get("f1")),
                    _f(test.get("pr_auc")),
                    _f((test.get("points") or {}).get("best_f1", {}).get("f1")),
                    pct((test.get("points") or {}).get("budget_10", {}).get("attempt_recall")),
                ]
            )
    prevalence = []
    for r in results:
        val = r.split("validation") or {}
        if val.get("transactions"):
            prevalence.append(f"{r.dataset} {val['laundering'] / val['transactions']:.5f}")
    return "\n\n".join(
        [
            "## Ablation and sanity check",
            "The ablations are retrained with the hyperparameters of the full model (early"
            " stopping on validation). The shuffled-label control is trained on train with its"
            " labels permuted over the whole split and then sampled as the model's train is,"
            " with the same hyperparameters and as many rounds as the full model and no early"
            " stopping (choosing its round on validation would let the real labels in); it is"
            " scored on validation only.",
            table(
                [
                    "dataset",
                    "model",
                    "val PR-AUC",
                    "val ROC-AUC",
                    "val F1",
                    "test PR-AUC",
                    "test F1",
                    "test attempt recall at 10 per 10k",
                ],
                rows,
                "llrrrrrr",
            ),
            "A PR-AUC equal to the prevalence is what a model without information scores"
            f" (validation prevalence: {words(prevalence)}).",
            *(_shuffled_note(r) for r in results),
            _control_auc_note(results),
        ]
    )


def _search_note(r: ModelResult) -> str:
    """How a dataset's search differed from the default, if it did."""
    config = r.metrics["config"]
    trials = len(r.metrics.get("search") or [])
    source = config.get("initial_params_from") or "another dataset"
    if config.get("initial_params") and trials <= 1:
        return (
            f"- **{r.dataset}** was not searched: its single trial uses the hyperparameters"
            f" chosen on {source} (a trial costs several times as much on {r.dataset}), with"
            " its own early stopping on its validation split."
        )
    if config.get("initial_params"):
        return (
            f"- **{r.dataset}**: {trials} trials, the first with the hyperparameters chosen on"
            f" {source}."
        )
    return ""


def _rounds_note(r: ModelResult) -> str:
    """Whether the chosen model ran into the cap on rounds."""
    cap = r.metrics["config"]["max_rounds"]
    if r.metrics["best_iteration"] < cap:
        return ""
    return (
        f"- **{r.dataset}**: the chosen model was still improving when it reached the cap of"
        f" {n(cap)} rounds; a higher cap or a slightly higher learning rate might add a little,"
        " at the cost of a longer search."
    )


def _shuffled_note(r: ModelResult) -> str:
    shuffled = r.split("validation", "shuffled_labels")
    main = r.split("validation")
    if not shuffled or not main or not main.get("transactions"):
        return ""
    prevalence = main["laundering"] / main["transactions"]
    return (
        f"- **{r.dataset}.** With shuffled labels the validation PR-AUC falls from"
        f" {_f(main['pr_auc'])} to {_f(shuffled['pr_auc'], 4)}"
        f" ({_f(shuffled['pr_auc'] / prevalence, 1)} times the prevalence) and the best F1 from"
        f" {_f(main['points']['best_f1']['f1'])} to {_f(shuffled['points']['best_f1']['f1'])}."
        f" Its ROC-AUC is {_f(shuffled['roc_auc'])}."
    )


def _control_auc_note(results: Sequence[ModelResult]) -> str:
    """Why a control's ROC-AUC can sit away from 0.5 without any label information."""
    off = [
        r
        for r in results
        if (r.split("validation", "shuffled_labels") or {}).get("roc_auc") is not None
        and abs(r.split("validation", "shuffled_labels")["roc_auc"] - 0.5) > 0.05
    ]
    if not off:
        return ""
    return (
        "A control's ROC-AUC away from 0.5 does not mean the labels got in: its PR-AUC is"
        " at or below the prevalence, so it puts no laundering near the top of the ranking. A"
        " model"
        " fitted to noise for thousands of rounds still gives scores whose spread depends on"
        " where a row sits among the training rows, and laundering transactions sit in"
        " unusual places in feature space; a ROC-AUC *below* 0.5 means the control ranks"
        " them lower on average, which an analyst reviewing the top of the list never sees."
        " This is the most likely reading, not a tested one."
    )


def section_typologies(results: Sequence[ModelResult]) -> str:
    header = ["dataset", "system", *TYPOLOGIES, UNTYPED]
    rows = []
    for r in results:
        for point, label in (
            ("budget_10", "LightGBM, 10 per 10k"),
            ("best_f1", "LightGBM, best F1"),
        ):
            v = _point(r, "test", point)
            by = v.get("typology_recall", {})
            rows.append(
                [r.dataset, label]
                + [pct(by.get(t, {}).get("recall"), 0) for t in TYPOLOGIES]
                + [pct(v.get("untyped_recall"), 0)]
            )
        rules = ((r.metrics.get("rules") or {}).get("typology_recall_chosen") or {}).get("test")
        if rules:
            rows.append(
                [r.dataset, "rules, chosen"]
                + [pct(rules.get(t), 0) for t in (*TYPOLOGIES, UNTYPED)]
            )
    untyped = ", ".join(
        f"{r.dataset} {pct(_point(r, 'test', 'budget_10').get('untyped_recall'), 1)}"
        for r in results
    )
    return "\n\n".join(
        [
            "## Recall by typology (test)",
            "Attempt recall per typology; *untyped* is laundering in no listed attempt, scored"
            " on its transactions.",
            "![typology recall](figures/model_typology_recall.png)",
            table(header, rows, "ll" + "r" * (len(header) - 2)),
            "- **The model finds the typologies, not the untyped laundering.** At 10 flagged"
            f" transactions per 10,000 it flags {untyped} of the untyped laundering transactions"
            " on test, no better than the rules. Untyped laundering is over a third of all"
            " laundering (`docs/eda.md`) and much of it passes through a few very high-degree"
            " accounts, where a transaction looks like the account's ordinary traffic; the"
            " transaction recall above is, in practice, recall of the typed attempts.",
        ]
    )


def section_importance(results: Sequence[ModelResult]) -> str:
    parts = ["## What the model uses", "![top features](figures/model_top_features.png)"]
    for r in results:
        shares: dict[str, float] = {}
        for f in r.metrics["importance"]:
            shares[f["group"]] = shares.get(f["group"], 0.0) + f["gain_share"]
        top = sorted(r.metrics["importance"], key=lambda f: -f["mean_abs_shap"])[:10]
        parts.append(
            f"- **{r.dataset}.** Share of gain by group: "
            + ", ".join(f"{g} {pct(v)}" for g, v in sorted(shares.items(), key=lambda x: -x[1]))
            + ". Largest mean absolute SHAP values (validation sample): "
            + ", ".join(f"`{f['feature']}`" for f in top)
            + "."
        )
    return "\n\n".join(parts)


def section_runs(results: Sequence[ModelResult]) -> str:
    rows = []
    for r in results:
        t = r.metrics["timings_s"]
        ft = r.features.get("timings_s", {})
        rows.append(
            [
                r.dataset,
                r.metrics["run"],
                _f(ft.get("total"), 0),
                len(r.metrics.get("search") or []),
                _f(sum(trial.get("seconds") or 0 for trial in r.metrics.get("search") or []), 0),
                _f(t.get("total"), 0),
                _f(r.metrics.get("peak_python_rss_gib"), 1),
                n(r.metrics.get("shap_test_rows")),
            ]
        )
    return "\n\n".join(
        [
            "## Runs",
            "Tracked in MLflow (`data/mlruns`, experiment `fincrime-transaction-model`): every"
            " parameter, metric, the feature list, the figures and the model. The model file is"
            " also under `data/models/<dataset>/<run>/` and the aggregates under"
            " `gold/model/<run>/metrics.json`.",
            table(
                [
                    "dataset",
                    "run",
                    "features (s)",
                    "trials",
                    "trials, total (s)",
                    "last train run (s)",
                    "peak Python memory (GiB)",
                    "test rows with SHAP",
                ],
                rows,
                "llrrrrrr",
            ),
            "The search time is the sum of its trials; the last train run is the invocation that"
            " wrote the run, which skips the trials and models an earlier, interrupted"
            " invocation had already saved.",
        ]
    )


def _seed_line(results: Sequence[ModelResult]) -> str:
    """The champion's spread over the validation's reruns of its protocol, when present."""
    parts = []
    for r in results:
        test = (r.seeds or {}).get("test_pr_auc")
        if test and test.get("n"):
            parts.append(
                f"{r.dataset} {_f(test['mean'])} ± {_f(test['sd'])} over {test['n']} runs"
                f" (from {_f(test['min'])} to {_f(test['max'])})"
            )
    if not parts:
        return (
            "- One run per dataset, one seed: no confidence interval. Differences of a few"
            " hundredths between the ablations may be within what another seed or sample would"
            " change."
        )
    others = max((r.seeds or {}).get("test_pr_auc", {}).get("n", 1) for r in results) - 1
    return (
        "- **Spread over seeds.** The run reported here is one draw: the validation"
        f" (`docs/validation.md`) refitted its protocol with {others} other seeds, each changing"
        " LightGBM's randomness and the sample of licit train rows. Test PR-AUC: "
        + "; ".join(parts)
        + ". A difference between models smaller than about twice that spread (the ablations"
        " above, the GNN stack in `docs/gnn.md`) is within what another seed would change, and"
        " no choice here rests on one."
    )


def section_limits(results: Sequence[ModelResult]) -> str:
    return "\n\n".join(
        [
            "## Limits",
            _seed_line(results),
            "- Attempts span splits: an attempt that started in train can be detected in"
            " validation or test partly through features of its earlier transfers. That is how"
            " monitoring works, not leakage, but attempt recall is easier than it would be on"
            " attempts that start fresh.",
            "- The pattern features stop at three steps and three days; longer cycles reach the"
            " model only through the rules' cycle scenario (2 to 6 hops, 5 days, day-level"
            " edges). The graph snapshot is daily, so the same day's structure is seen only"
            " through the history features.",
            "- The dollar rates and the high-degree segment are the two inputs not strictly"
            " causal (see *Features*).",
            "- The score is not calibrated: train negatives are sampled, so a score is a rank,"
            " not a probability.",
            "- AMLworld is synthetic. The features that matter most here describe how the"
            " simulator generates laundering, and would need to be re-examined on real data.",
        ]
    )


def _volume_sentence(r: ModelResult) -> str:
    volume = _point(r, "test", "rules_volume")
    rules = r.rules("test:chosen") or {}
    if not volume or rules.get("transaction_recall") is None:
        return ""
    return (
        f" Flagging as many transactions as the rules do (threshold set on validation), the"
        f" model flags {pct(volume.get('recall'))} of the test laundering transactions, against"
        f" the rules' {pct(rules['transaction_recall'])}."
    )


def write_model_doc(results: Sequence[ModelResult], path: Path) -> Path:
    names = " and ".join(r.dataset for r in results)
    headline = []
    for r in results:
        test = r.split("test") or {}
        best = test.get("points", {}).get("best_f1", {})
        rules = r.rules("test:chosen") or {}
        b10 = _point(r, "test", "budget_10")
        headline.append(
            f"- **{r.dataset}.** Test F1 {_f(best.get('f1'))} at the threshold chosen on"
            f" validation (precision {pct(best.get('precision'))}, recall"
            f" {pct(best.get('recall'))}), PR-AUC {_f(test.get('pr_auc'))}. Flagging 10"
            f" transactions per 10,000, it detects {pct(b10.get('attempt_recall'))} of the test"
            f" attempts; the rules at their chosen thresholds detect"
            f" {pct(rules.get('attempt_recall'))} while flagging"
            f" {n(rules.get('flagged_transactions'))} transactions." + _volume_sentence(r)
        )
    text = "\n\n".join(
        [
            f"# Transaction model: AMLworld {names}",
            "Generated by `fincrime model-report --dataset "
            + " ".join(r.dataset for r in results)
            + "` from the aggregates of `fincrime features` and `fincrime train`; every number"
            " below is recomputed from them on each run. The figures and tables are aggregate"
            " statistics derived from IBM's **AMLworld** synthetic data (Altman et al., NeurIPS"
            " 2023), released under the [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)"
            " licence; no record of the data, and no score, appears here.",
            "A supervised LightGBM model scores every transaction from features that use only"
            " the past, and is compared on the same splits and units with the rules baseline"
            " (`docs/rules.md`) and with the published benchmark.",
            "\n".join(headline),
            section_features(results),
            section_checks(),
            section_protocol(results),
            "## Results\n\n![precision-recall](figures/model_pr_curve.png)\n\n"
            "![budget curve](figures/model_budget_curve.png)\n\n"
            + "\n\n".join(section_results(r) for r in results),
            section_comparison(results),
            section_ablation(results),
            section_typologies(results),
            section_importance(results),
            section_runs(results),
            section_limits(results),
        ]
    )
    # Optional paragraphs that are empty leave runs of blank lines behind.
    text = re.sub(r"\n{3,}", "\n\n", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path
