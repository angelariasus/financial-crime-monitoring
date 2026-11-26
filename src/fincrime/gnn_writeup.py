"""``docs/gnn.md``: the GNN challenger against the LightGBM champion, from aggregates.

Every number comes from the GNN run's ``metrics.json`` and ``stack.json`` and from the
champion's ``metrics.json``; the prose around them states what the code does.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fincrime.gnn_report import GNNResult
from fincrime.scenarios import TYPOLOGIES, UNTYPED
from fincrime.writeup import _missing, n, pct, table

# A challenger replaces the champion only if it gains at least this much validation average
# precision (one seed each: smaller differences are within what another seed could change)
# and test confirms the gain.
MARGIN = 0.01
SYSTEMS = {"lgbm": "LightGBM (champion)", "gnn": "GNN (challenger)", "stack": "LightGBM + GNN"}


def _f(value: Any, digits: int = 3) -> str:
    return "-" if _missing(value) else f"{float(value):.{digits}f}"


def _signed(value: Any, digits: int = 3) -> str:
    return "-" if _missing(value) else f"{float(value):+.{digits}f}"


def _ap(r: GNNResult, system: str, split: str) -> float | None:
    return (r.split(system, split) or {}).get("pr_auc")


def _cfg(r: GNNResult) -> dict[str, Any]:
    return r.gnn["config"]


# Sections ------------------------------------------------------------------------------------


def _paper_gain(r: GNNResult) -> str:
    reported = r.gnn.get("paper_f1_reported") or {}
    multi, plain = reported.get("Multi-GNN Multi-PNA+EU"), reported.get("PNA")
    if multi is None or plain is None:
        return ":"
    return (
        f" (on {r.dataset}, a minority-class F1 of {multi:.2f} for Multi-PNA with edge updates"
        f" against {plain:.2f} for PNA):"
    )


def section_model(results: Sequence[GNNResult]) -> str:
    c = _cfg(results[0])
    ordinal = ("first", "second", "third", "fourth")
    hops = ", ".join(
        f"{o} outgoing and {i} incoming at the {ordinal[k]} hop"
        for k, (o, i) in enumerate(c["fanout"])
    )
    arch = {"pna": "PNA", "gin": "GIN"}[c["arch"]]
    return "\n\n".join(
        [
            "## The model",
            f"A two-layer graph neural network ({arch} convolutions from PyTorch Geometric,"
            f" hidden size {c['hidden']}) classifies transactions, which are the edges of the"
            " account graph (`src/fincrime/gnn_model.py`). It follows the Multi-GNN of Egressy et"
            " al. (AAAI 2024, arXiv:2306.11586), whose adaptations raise the published GNN results"
            " on AMLworld above the plain GIN and PNA of Altman et al." + _paper_gain(results[0]),
            "- **Edge readout.** A transaction's score is computed from its own edge embedding and"
            " the embeddings of its sender and receiver after message passing, the readout both"
            " papers describe.\n"
            "- **Edge updates.** After each layer every edge embedding is updated from its two"
            " endpoints and itself (residual MLP).\n"
            "- **Reverse message passing.** Each layer has two convolutions, one aggregating a"
            " node's incoming edges and one its outgoing edges (\"a separate message-passing"
            ' layer for the incoming and outgoing edges respectively", Egressy et al., §4.1).\n'
            "- **Ego IDs.** The sender and the receiver of the transaction being scored carry a"
            " flag, so that a message coming back to them (a cycle, a scatter-gather) is"
            " recognisable (§4.3).\n"
            "- **Port numbers.** Every edge carries its rank among the sender's receivers and"
            " among the receiver's senders, counterparties numbered in the order of their first"
            " transaction with the node inside the sampled neighbourhood (§4.2 numbers ports per"
            " node; the ordering by first transaction is this implementation's choice).",
            'Node features are a constant and the two ego flags: as in Altman et al. ("source'
            ' and destination account IDs of the transactions are not used as features"), no'
            " account attribute is an input. Edge features are the transaction's own fields:"
            " log US-dollar amount (at the gold daily rates), payment format, paid and received"
            " currency (embeddings), cross-bank, cross-currency and self-transfer flags, hour of"
            " day (sine and cosine), its age in minutes before the scored transaction (log,"
            " relative to the window), its ports, and a flag for the scored edge itself.",
            f"- **Neighbourhoods.** For each transaction, every node keeps its most recent"
            f" transactions in the window: {hops}, one disjoint subgraph per transaction (the"
            " temporal `last` strategy of PyTorch Geometric's `LinkNeighborLoader` with"
            " `disjoint=True`, implemented with numpy in `src/fincrime/gnn_data.py` so that the"
            " time bound is strict and no compiled sampling extension is needed). The papers"
            " sample 100 one-hop and 100 two-hop neighbours from snapshot graphs; most"
            " AMLworld accounts have far fewer transactions in a week, so the smaller fan-out"
            " cuts mostly the hubs.\n"
            "- **What is not taken from the papers.** Altman et al.'s Table 2 GNN rows are a"
            " plain GIN, a GIN with edge updates and a plain PNA, without the Multi-GNN"
            " adaptations; the adaptations and their results are from Egressy et al.",
        ]
    )


def section_leakage(results: Sequence[GNNResult]) -> str:
    c = _cfg(results[0])
    days = c["window_min"] / 1_440
    return "\n\n".join(
        [
            "## No future in the neighbourhood",
            "A monitoring system scores a transaction when it arrives, so the neighbourhood of a"
            f" transaction at minute `t` is made of transactions **strictly before** `t` and at"
            f" most {days:g} days old, whatever the split: transactions of the same minute do not"
            " see each other (the tie rule of the features, `docs/model.md`). The scored"
            " transaction itself is in its subgraph (its fields are known when it is scored);"
            " no label is ever an input, and the past of a test transaction includes earlier"
            " test and validation transactions through their fields only.",
            "- **How the papers differ.** Altman et al. and Egressy et al. use three snapshots:"
            ' "the validation graph contains the training and validation transactions" and'
            ' "the test graph contains all the transactions". A test transaction\'s'
            " neighbourhood there includes test transactions that happen after it, including the"
            " later transactions of its own laundering attempt. That is a transductive setting,"
            " easier than monitoring; here no neighbourhood ever reaches past the scored minute.\n"
            "- **Later rows do not matter (tested).** The graph is built twice from made-up"
            " rows: as they are, and after every row past a cut-off minute was dropped, changed"
            " or added to, with the label column removed. The sampled subgraphs, their inputs"
            " and the scores of every transaction up to the cut-off are identical"
            " (`tests/test_gnn_data.py`, `tests/test_gnn_model.py`, PNA and GIN).\n"
            "- **No label is read to build inputs.** The graph reads the transactions through a"
            " column list without the label, and the code that builds and samples it names no"
            " label, pattern or typology (a test parses it).\n"
            "- **Only train labels train.** The loss reads train labels; validation labels only"
            " stop training and set thresholds; a test flips every test and tail label and checks"
            " that the fitted weights do not change by a single bit.\n"
            "- **Fixed encodings.** Currencies and formats are coded from fixed lists, amounts"
            " and ages scaled by constants, nodes numbered in order of first appearance: nothing"
            " about a transaction's input depends on rows after it.\n"
            "- **One documented exception**, shared with the features: the US-dollar rate of a"
            " day is computed over that day's transfers (in AMLworld the implied rates vary by"
            " less than 2e-4 over the whole period).",
        ]
    )


def section_inputs(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        for d in r.runs or [r.gnn]:
            by_split: dict[str, list[dict[str, Any]]] = {}
            for row in d.get("inputs_by_day") or []:
                by_split.setdefault(row["split"], []).append(row)
            if not by_split:
                continue
            cells = [r.dataset, f"{d['config']['window_min'] / 1_440:g}"]
            for split in ("train", "validation", "test"):
                values = by_split.get(split, [])
                ages = [v["mean_age_h"] for v in values if v["mean_age_h"] is not None]
                edges = [v["edges_per_seed"] for v in values]
                cells.append(
                    f"{_f(min(ages), 0)}-{_f(max(ages), 0)} h, {_f(sum(edges) / len(edges), 0)}"
                    if ages
                    else "-"
                )
            rows.append(cells)
    if not rows:
        return ""
    train_days = len(
        [row for row in results[0].gnn.get("inputs_by_day") or [] if row["split"] == "train"]
    )
    return "\n\n".join(
        [
            "## Neighbourhoods over time",
            "A time window that is longer than the stretch of train it starts in is never full in"
            " train: early transactions see a day or two of history, later ones the whole window,"
            " and validation and test always the whole window. The neighbourhoods then grow and"
            " age from train to test, as a count over the whole past does for LightGBM (the"
            " reason `docs/model.md` leaves those counts out). With no label read, the run"
            " profiles a sample of each day's transactions:"
            + (f" train covers {train_days} days of {results[0].dataset}." if train_days else "")
            + " A shorter window is full sooner, so train and test look more alike, at the cost"
            " of less history; the runs with each window are compared under *Runs*.",
            "![inputs](figures/gnn_inputs.png)",
            "Range over the days of each split of the mean age of a transaction's neighbourhood"
            " edges, and the mean number of edges in its subgraph:",
            table(["dataset", "window (days)", "train", "validation", "test"], rows, "lrlll"),
        ]
    )


def _by_dataset(results: Sequence[GNNResult], key: str) -> str:
    return ", ".join(f"{pct(_cfg(r)[key], 0)} on {r.dataset}" for r in results)


def section_protocol(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        c, g = _cfg(r), r.gnn
        rows.append(
            [
                r.dataset,
                n(g["graph"]["nodes"]),
                n(g["graph"]["edges"]),
                _f(g["graph"]["edges_per_seed"], 1),
                n(g["parameters"]),
                c["batch_size"],
                c["lr"],
                c["pos_weight"],
                pct(c["negative_rate"], 0),
                f"{n(g['early_stopping_rows'])} ({n(g['early_stopping_laundering'])})",
                f"{g['best_epoch']} / {g['epochs_run']}",
            ]
        )
    c = _cfg(results[0])
    return "\n\n".join(
        [
            "## Protocol",
            "- **Splits and units** are those of `fincrime splits` and of the champion: the"
            " temporal 60/20/20 split on the documented period, the tail as a separate set,"
            " transactions, accounts and attempts.\n"
            f"- **Class imbalance.** Every epoch draws every laundering train transaction and a"
            f" share of the licit ones afresh ({_by_dataset(results, 'negative_rate')}), and the"
            f" loss weighs laundering {c['pos_weight']:g} times (Altman et al. tune this weight"
            " between 6 and 8). The larger dataset keeps a smaller share so that an epoch takes"
            " minutes, not hours.\n"
            f"- **Early stopping.** After each epoch the model scores a fixed early-stopping set"
            f" (every laundering validation transaction and a share of the licit ones:"
            f" {_by_dataset(results, 'validation_negative_rate')}); training stops after"
            f" {c['patience']} epochs without a gain in its average precision (at most"
            f" {c['max_epochs']}), and the best epoch's model is kept. Sampling the licit rows"
            " raises that average precision above what the full split gives; it only ranks the"
            " epochs.\n"
            "- **Operating points**, all fixed on the full validation split before test is read,"
            " with `fincrime.model`'s rules: the best validation F1, 1 to 100 flagged"
            " transactions per 10,000, and the rules' flagged volume.\n"
            "- **Test and the tail** are then scored once. A rerun after an interruption reads"
            " the saved scores instead of scoring again.\n"
            "- **No search.** One configuration, chosen before training from the papers and a"
            " probe of memory and speed on the GPU (`hidden`, fan-out, batch size), not tuned on"
            " validation.",
            table(
                [
                    "dataset",
                    "nodes",
                    "edges",
                    "subgraph edges per transaction",
                    "parameters",
                    "batch",
                    "learning rate",
                    "pos. weight",
                    "licit kept",
                    "early-stopping rows (laundering)",
                    "best / last epoch",
                ],
                rows,
                "lrrrrrrrrrr",
            ),
        ]
    )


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


def section_results(r: GNNResult) -> str:
    rows = []
    for split in ("validation", "test", "tail", "test_with_tail"):
        values = r.split("gnn", split)
        if not values:
            continue
        p = values["points"]["best_f1"]
        rows.append(
            [
                split.replace("_with_", " + "),
                _f(values.get("pr_auc")),
                _f(values.get("roc_auc")),
                n(p["flagged"]),
                _f(p.get("flagged_per_10k"), 1),
                pct(p.get("precision")),
                pct(p.get("recall")),
                _f(p.get("f1")),
                pct(p.get("account_recall")),
                pct(p.get("attempt_recall")),
                pct(p.get("untyped_recall")),
            ]
        )
    budget_rows = []
    for name, values in (r.split("gnn", "test") or {}).get("points", {}).items():
        if name == "best_f1":
            continue
        label = "rules' volume" if name == "rules_volume" else name.split("_", 1)[1]
        budget_rows.append(
            [
                label,
                n(values["flagged"]),
                _f(values.get("flagged_per_10k"), 1),
                pct(values.get("precision")),
                pct(values.get("recall")),
                pct(values.get("account_recall")),
                pct(values.get("attempt_recall")),
            ]
        )
    return "\n\n".join(
        [
            f"### {r.dataset}",
            "The GNN at the best-F1 threshold chosen on validation:",
            table(METRIC_HEADER, rows),
            "At alert budgets (thresholds from validation, applied to test):",
            table(
                [
                    "budget (per 10k)",
                    "flagged",
                    "per 10k",
                    "precision",
                    "recall",
                    "account recall",
                    "attempt recall",
                ],
                budget_rows,
            ),
        ]
    )


def section_comparison(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        n_test = (r.split("gnn", "test") or {}).get("transactions")
        p = r.rules("test:chosen")
        if p and n_test:
            rows.append(
                [
                    r.dataset,
                    "rules, chosen",
                    "test",
                    "-",
                    _f(10_000 * p["flagged_transactions"] / n_test, 1),
                    pct(p["transaction_precision"]),
                    pct(p["transaction_recall"]),
                    _f(p["transaction_f1"]),
                    pct(p["account_recall"]),
                    pct(p["attempt_recall"]),
                ]
            )
        for system in ("lgbm", "gnn", "stack"):
            if system not in r.systems():
                continue
            for split, point, label in (
                ("test", "best_f1", "best-F1 threshold"),
                ("test", "budget_10", "10 flagged per 10k"),
                ("test_with_tail", "best_f1", "best-F1 threshold"),
            ):
                v = r.point(system, split, point)
                if not v:
                    continue
                rows.append(
                    [
                        r.dataset,
                        f"{SYSTEMS[system]}, {label}",
                        split.replace("_with_", " + "),
                        _f(_ap(r, system, split)),
                        _f(v.get("flagged_per_10k"), 1),
                        pct(v.get("precision")),
                        pct(v.get("recall")),
                        _f(v.get("f1")),
                        pct(v.get("account_recall")),
                        pct(v.get("attempt_recall")),
                    ]
                )
        for name, value in (r.gnn.get("paper_f1_reported") or {}).items():
            source = "Egressy et al. 2024" if name.startswith("Multi-GNN") else "Altman et al. 2023"
            label = name.removeprefix("Multi-GNN ")
            rows.append(
                [r.dataset, f"{label} ({source}, reported)", "their test"]
                + ["-"] * 4
                + [_f(value / 100), "-", "-"]
            )
    return "\n\n".join(
        [
            "## Comparison with the champion, the rules and the papers",
            table(
                [
                    "dataset",
                    "system",
                    "scored on",
                    "PR-AUC",
                    "flagged per 10k",
                    "precision",
                    "recall",
                    "F1",
                    "account recall",
                    "attempt recall",
                ],
                rows,
                "lllrrrrrrr",
            ),
            "The published F1 scores are not measured under this protocol, and the differences"
            " all favour the papers:",
            "- **Transductive graphs.** Their test graph holds every test transaction, so a"
            " test transaction's neighbourhood includes later transactions of its own attempt;"
            " here it holds only the past.\n"
            "- **Splits.** Their 60/20/20 cut is over the whole file, tail included; ours is over"
            " the documented period, with the tail apart. *Test + tail* is the closest analogue,"
            " with other cut-offs.\n"
            "- **Threshold.** Neither paper says how the F1 threshold is chosen (Altman et al.'s"
            " Figure 9 marks the F1 at a threshold of 0.5); here it is fixed on validation.\n"
            "- **Runs.** Their numbers are means of four (Altman et al.) or five (Egressy et"
            " al.) seeds after a hyperparameter search; ours are one seed of one configuration.\n"
            "- **Neighbourhoods.** They sample 100 one-hop and 100 two-hop neighbours; here at"
            " most the fan-out above, the most recent first, within the window.",
        ]
    )


def _fold(r: GNNResult, split: str) -> float | None:
    return (((r.stack or {}).get("results", {}).get("fold_gnn") or {}).get(split) or {}).get(
        "pr_auc"
    )


def section_stacking(results: Sequence[GNNResult]) -> str:
    stacked = [r for r in results if r.stack]
    if not stacked:
        return (
            "## Stacking\n\nNo stacked run yet (`fincrime gnn-stack --dataset <name>` trains it)."
        )
    fold_rows, delta_rows = [], []
    for r in stacked:
        s = r.stack
        oof = (s["results"].get("fold_gnn") or {}).get("train") or {}
        for fold in s["folds"]:
            best = max(fold["history"], key=lambda h: h["stop_ap"])
            fold_rows.append(
                [
                    r.dataset,
                    fold["fold"],
                    n(fold["seeds"]),
                    f"{fold['best_epoch']} / {fold['epochs_run']}",
                    _f(best["stop_ap"]),
                ]
            )
        fold_val = s["results"]["fold_gnn"]["validation"]
        fold_rows.append(
            [
                r.dataset,
                "out of fold (train) / fold mean (validation)",
                "-",
                "-",
                f"PR-AUC {_f(oof.get('pr_auc'))} / {_f(fold_val.get('pr_auc'))}",
            ]
        )
        for split in ("validation", "test"):
            champion = r.split("lgbm", split) or {}
            mine = r.split("stack", split) or {}
            cb, mb = champion["points"]["best_f1"], mine["points"]["best_f1"]
            c10, m10 = champion["points"]["budget_10"], mine["points"]["budget_10"]
            delta_rows.append(
                [
                    r.dataset,
                    split,
                    f"{_f(mine.get('pr_auc'))} ({_signed(mine['pr_auc'] - champion['pr_auc'])})",
                    f"{_f(mb['f1'])} ({_signed(mb['f1'] - cb['f1'])})",
                    f"{_f(m10['f1'])} ({_signed(m10['f1'] - c10['f1'])})",
                    f"{pct(m10.get('attempt_recall'))} (champion {pct(c10.get('attempt_recall'))})",
                    f"{pct(mb.get('account_recall'))} (champion {pct(cb.get('account_recall'))})",
                ]
            )
    importance = "; ".join(
        f"{r.dataset}: rank {r.stack['gnn_score_importance']['rank']} of"
        f" {r.stack['features']}, {pct(r.stack['gnn_score_importance']['gain_share'])} of the gain"
        for r in stacked
    )
    return "\n\n".join(
        [
            "## Stacking: the GNN's score as a LightGBM feature",
            "Feeding the GNN's train-split scores to LightGBM would leak: a GNN fitted on those"
            " labels scores its own training rows optimistically. So (`fincrime gnn-stack`):",
            "1. train is cut in time into two halves, and one GNN per half is trained on that"
            " half's labels only, with the same settings and early stopping as the main run;\n"
            "2. each train transaction gets the score of the GNN of the other half (out of"
            " fold); validation, test and the tail get the mean of both fold models' scores, so"
            " that every split's feature comes from the same two models;\n"
            "3. LightGBM is trained with the champion's hyperparameters, sampling and early"
            " stopping on the champion's features plus that score; every threshold is fixed on"
            " validation, then test and the tail are scored once.",
            "The edge embeddings are not stacked: the two fold models' embedding spaces are not"
            " aligned, so their mean has no meaning, while their scores are comparable.",
            table(
                ["dataset", "fold", "train transactions", "best / last epoch", "best stop AP"],
                fold_rows,
                "llrrr",
            ),
            " ".join(
                f"On {r.dataset} the out-of-fold score has a train PR-AUC of"
                f" {_f(_fold(r, 'train'))} against {_f(_fold(r, 'validation'))} for the fold"
                " mean on validation."
                for r in stacked
            )
            + " Each fold model is trained on half of train and scores the other half, whose"
            " neighbourhoods differ from those it learnt on (the windows fill up over train), so"
            " LightGBM learns from a weaker version of the feature than the one it meets on"
            " validation and test. That rules out an optimistic bias, at the price of a feature"
            " that looks different in train than afterwards.",
            "The stacked model against the champion (difference in brackets):",
            table(
                [
                    "dataset",
                    "split",
                    "PR-AUC",
                    "F1, best-F1 threshold",
                    "F1, 10 per 10k",
                    "attempt recall, 10 per 10k",
                    "account recall, best F1",
                ],
                delta_rows,
                "llrrrrr",
            ),
            f"Importance of the GNN score in the stacked model: {importance}. Early stopping on"
            " validation kept "
            + "; ".join(
                f"{r.stack['best_iteration']} rounds on {r.dataset} (the champion"
                f" {r.champion.get('best_iteration')})"
                for r in stacked
            )
            + ".",
        ]
    )


def section_typologies(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        rules = ((r.gnn.get("rules") or {}).get("typology_recall_chosen") or {}).get("test", {})
        for t in [*TYPOLOGIES, UNTYPED]:
            row = [r.dataset, t.title() if t == UNTYPED else t]
            attempts = r.point("gnn", "test", "budget_10").get("typology_recall", {}).get(t, {})
            row.append(n(attempts.get("attempts")) if t != UNTYPED else "-")
            for system in ("lgbm", "gnn", "stack"):
                v = r.point(system, "test", "budget_10")
                value = (
                    v.get("untyped_recall")
                    if t == UNTYPED
                    else (v.get("typology_recall", {}).get(t) or {}).get("recall")
                )
                row.append(pct(value) if v else "-")
            row.append(pct(rules.get(t)))
            rows.append(row)
    return "\n\n".join(
        [
            "## By typology",
            "![typology recall](figures/gnn_typology_recall.png)",
            "Attempt recall on test at 10 flagged transactions per 10,000 (untyped laundering:"
            " transaction recall), against the rules at their chosen thresholds:",
            table(
                ["dataset", "typology", "test attempts", *SYSTEMS.values(), "rules, chosen"],
                rows,
                "llrrrrr",
            ),
        ]
    )


def _trials(count: int) -> str:
    return f"{count} trial" + ("" if count == 1 else "s")


def _training_seconds(document: dict[str, Any]) -> float:
    """Wall time of every epoch: training and scoring the early-stopping set."""
    return sum(h["train_s"] + h["stop_s"] for h in document["history"])


def _seconds(document: dict[str, Any], key: str) -> float | None:
    return (document.get("timings_s") or {}).get(key)


def section_cost(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        g, champion = r.gnn, r.champion
        history = g["history"]
        per_epoch = sum(h["train_s"] + h["stop_s"] for h in history) / max(len(history), 1)
        peaks = g.get("peaks") or {}
        rows.append(
            [
                r.dataset,
                "GNN",
                r.gnn.get("gpu") or "-",
                _f(_training_seconds(g), 0),
                f"{len(history)} epochs, {_f(per_epoch, 0)} s each",
                _f(_seconds(g, "test_edges_per_s"), 0),
                _f(peaks.get("python_rss_gib"), 1),
                _f(peaks.get("gpu_reserved_gib"), 1),
            ]
        )
        search = sum(t.get("seconds") or 0 for t in champion.get("search") or [])
        t = champion.get("timings_s") or {}
        scored = (champion.get("rows") or {}).get("scored") or {}
        test_rows = (scored.get("test") or 0) + (scored.get("tail") or 0)
        rate = test_rows / t["test"] if t.get("test") else None
        rows.append(
            [
                r.dataset,
                "LightGBM",
                "CPU",
                _f(search or t.get("search"), 0),
                _trials(len(champion.get("search") or [])),
                f"{_f(rate, 0)} (3 models)",
                _f(champion.get("peak_python_rss_gib"), 1),
                "-",
            ]
        )
        if r.stack:
            s = r.stack
            fold_s = sum(_training_seconds(fold) for fold in s["folds"])
            rows.append(
                [
                    r.dataset,
                    "LightGBM + GNN",
                    r.gnn.get("gpu") or "-",
                    f"{_f(fold_s, 0)} + {_f(s.get('stack_fit_s'), 0)}",
                    "2 fold GNNs + 1 LightGBM",
                    "-",
                    _f((s.get("peaks") or {}).get("python_rss_gib"), 1),
                    _f((s.get("peaks") or {}).get("gpu_reserved_gib"), 1),
                ]
            )
    return "\n\n".join(
        [
            "## Cost and latency",
            table(
                [
                    "dataset",
                    "model",
                    "hardware",
                    "training (s)",
                    "what",
                    "scoring (transactions/s)",
                    "peak Python memory (GiB)",
                    "peak GPU memory reserved (GiB)",
                ],
                rows,
                "lllrlrrr",
            ),
            "GNN training is the wall time of all epochs on the GPU, the scoring rate that of"
            " the test split (sampling in worker processes, the model on the GPU). LightGBM's"
            " training time is the sum of its search trials on the CPU (a refit at fixed"
            " hyperparameters takes one trial); its scoring rate covers reading the feature"
            " table and three models (the champion and two ablations), and needs the feature"
            " job (`fincrime features`) to have run first, which the GNN does not. Memory peaks are"
            " those of the invocation that finished a run: a run interrupted and resumed reports"
            " the peaks of its last invocation.",
        ]
    )


def decision(results: Sequence[GNNResult]) -> tuple[str, list[str]]:
    """The system that would go to production, and the reasons, from validation (then test)."""
    reasons = []
    winners = []
    for r in results:
        champion_val, champion_test = _ap(r, "lgbm", "validation"), _ap(r, "lgbm", "test")
        best, best_gain = "lgbm", 0.0
        for system in ("gnn", "stack"):
            val, test = _ap(r, system, "validation"), _ap(r, system, "test")
            if val is None or test is None:
                continue
            gain_val, gain_test = val - champion_val, test - champion_test
            reasons.append(
                f"{r.dataset}, {SYSTEMS[system]}: validation PR-AUC {_f(val)} against"
                f" {_f(champion_val)} ({_signed(gain_val)}), test {_f(test)} against"
                f" {_f(champion_test)} ({_signed(gain_test)})."
            )
            if gain_val >= MARGIN and gain_test > 0 and gain_val > best_gain:
                best, best_gain = system, gain_val
        winners.append(best)
    if all(w == "lgbm" for w in winners):
        return "lgbm", reasons
    if all(w == winners[0] for w in winners):
        return winners[0], reasons
    return "mixed", reasons


def section_decision(results: Sequence[GNNResult]) -> str:
    chosen, reasons = decision(results)
    rule = (
        f"The rule: a challenger replaces the champion only if it gains at least {MARGIN:g}"
        " validation average precision (the selection metric of both models) and test"
        " confirms the gain; one seed each, so smaller differences are within noise. Test is"
        " read for confirmation, not to choose. The rule was written down with the results"
        " already in hand, so it is a stated criterion, not a pre-registered one."
    )
    if chosen == "lgbm":
        verdict = (
            "**The LightGBM champion stays in production.** No challenger clears the bar on"
            " every dataset. The GNN needs no feature job and finds structure on its own, but"
            " it needs a GPU to train in reasonable time, a second serving path (the"
            " neighbourhood sampler over the recent transaction graph) and is harder to"
            " explain to an investigator than LightGBM's per-feature SHAP reason codes. It"
            " remains the challenger: worth re-running with more seeds, a search and wider"
            " neighbourhoods."
        )
    elif chosen == "stack":
        verdict = (
            "**The stacked model (LightGBM with the GNN's score) would replace the champion**,"
            " after running beside it in shadow mode: the gain is one seed's, and it costs a"
            " second pipeline (the GPU training of the two fold GNNs at every retraining,"
            " and the neighbourhood sampler at scoring time) on top of the feature job."
            " LightGBM's SHAP reason codes still explain an alert, with the GNN score as one more"
            " reason, which an investigator cannot unpack further."
        )
    elif chosen == "gnn":
        verdict = (
            "**The GNN would replace the champion** on accuracy; it needs a GPU to train, a"
            " neighbourhood sampler at scoring time, and an explanation method of its own"
            " before investigators can rely on it."
        )
    else:
        verdict = (
            "**The LightGBM champion stays in production: the datasets disagree.** A challenger"
            " that clears the bar on one dataset and not on the other has not shown a gain that"
            " generalises, and every challenger adds a GPU pipeline (training, and the"
            " neighbourhood sampler at scoring time) to the feature job. The stacked model is"
            " the challenger to keep watching, with more seeds and a stacking protocol whose"
            " train-split feature matches the one seen later."
        )
    return "\n\n".join(
        ["## Champion and challenger", rule, "\n".join(f"- {x}" for x in reasons), verdict]
    )


def section_runs(results: Sequence[GNNResult]) -> str:
    rows = []
    for r in results:
        for d in r.runs or [r.gnn]:
            g = d["results"]["gnn"]
            c = d["config"]
            rows.append(
                [
                    r.dataset,
                    d["run"] + (" (reported)" if d["run"] == r.gnn["run"] else ""),
                    f"{c['window_min'] / 1_440:g}",
                    ", ".join(f"{o}/{i}" for o, i in c["fanout"]),
                    f"{d['best_epoch']} / {d['epochs_run']}",
                    _f(g["validation"].get("pr_auc")),
                    _f((g.get("test") or {}).get("pr_auc")),
                    _f(_training_seconds(d), 0),
                    "yes" if d["run"] == r.gnn["run"] and r.stack else "no",
                ]
            )
    several = any(len(r.runs) > 1 for r in results)
    note = (
        "The reported run of each dataset is the one with the highest validation PR-AUC. The"
        " runs are listed in the order they were trained, and a later run was trained after"
        " the earlier runs' test scores had been read: the choice among them is made on"
        " validation, but it is not blind to test."
        if several
        else ""
    )
    return "\n\n".join(
        [
            "## Runs",
            "Tracked in MLflow (`data/mlruns`, experiment `fincrime-transaction-model`, tag"
            " `model` = `gnn` or `stack`): the settings, every metric, the training curve, the"
            " aggregates and the model weights. Checkpoints are under"
            " `data/models/<dataset>/gnn/<run>/` (saved after every epoch, so an interrupted"
            " run resumes), the aggregates under `gold/gnn/<run>/`.",
            table(
                [
                    "dataset",
                    "GNN run",
                    "window (days)",
                    "fan-out per hop (out/in)",
                    "best / last epoch",
                    "validation PR-AUC",
                    "test PR-AUC",
                    "training (s)",
                    "stacked",
                ],
                rows,
                "lllllrrrl",
            ),
            note,
        ]
    )


def section_limits() -> str:
    return "\n\n".join(
        [
            "## Limits",
            "- One seed and one configuration per model: no confidence interval and no"
            " hyperparameter search for the GNN; the papers average four or five seeds after a"
            " search. Differences of a few thousandths are within what another seed could"
            " change.\n"
            "- The early-stopping set samples validation's licit rows, so its average precision"
            " is higher than the full split's and only ranks the epochs.\n"
            "- The neighbourhood keeps the most recent transactions of each node, so a hub's"
            " older counterparties within the window are not seen; the window itself bounds"
            " what a long-running attempt can show.\n"
            "- Two layers see two hops from each end of the transaction: longer cycles and"
            " chains are seen only in part.\n"
            "- The score is not calibrated (licit train rows are sampled and laundering is"
            " weighted): it is a rank.\n"
            "- AMLworld is synthetic; what the GNN learns is how the simulator generates"
            " laundering, and would need to be re-examined on real data.",
        ]
    )


def write_gnn_doc(results: Sequence[GNNResult], path: Path) -> Path:
    names = " and ".join(r.dataset for r in results)
    headline = []
    for r in results:
        g = r.split("gnn", "test") or {}
        c = r.split("lgbm", "test") or {}
        gb, cb = g["points"]["best_f1"], c["points"]["best_f1"]
        line = (
            f"- **{r.dataset}.** The GNN's test PR-AUC is {_f(g.get('pr_auc'))} and its F1 at"
            f" the threshold chosen on validation {_f(gb.get('f1'))} (precision"
            f" {pct(gb.get('precision'))}, recall {pct(gb.get('recall'))}); the LightGBM"
            f" champion's are {_f(c.get('pr_auc'))} and {_f(cb.get('f1'))}."
        )
        s = r.split("stack", "test")
        if s:
            line += (
                f" Stacked into LightGBM out of fold, the GNN's score gives a test PR-AUC of"
                f" {_f(s.get('pr_auc'))} and F1 {_f(s['points']['best_f1'].get('f1'))}."
            )
        headline.append(line)
    text = "\n\n".join(
        [
            f"# Graph neural network challenger: AMLworld {names}",
            "Generated by `fincrime gnn-report --dataset "
            + " ".join(r.dataset for r in results)
            + "` from the aggregates of `fincrime gnn-train`, `fincrime gnn-stack` and"
            " `fincrime train`; every number below is recomputed from them on each run. The"
            " figures and tables are aggregate statistics derived from IBM's **AMLworld**"
            " synthetic data (Altman et al., NeurIPS 2023), released under the"
            " [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) licence; no record of the data,"
            " and no score, appears here.",
            "A graph neural network that reads only the transaction graph is the challenger of"
            " the LightGBM champion (`docs/model.md`), on the same splits, units and operating"
            " points; its score is also tested as a feature of LightGBM.",
            "\n".join(headline),
            section_decision(results),
            section_model(results),
            section_leakage(results),
            section_inputs(results),
            section_protocol(results),
            "## Results\n\n![training](figures/gnn_training.png)\n\n"
            "![precision-recall](figures/gnn_pr_curve.png)\n\n"
            "![budget curve](figures/gnn_budget_curve.png)\n\n"
            + "\n\n".join(section_results(r) for r in results),
            section_comparison(results),
            section_stacking(results),
            section_typologies(results),
            section_cost(results),
            section_runs(results),
            section_limits(),
        ]
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path
