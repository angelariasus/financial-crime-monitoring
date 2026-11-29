"""The findings register of the validation: ``docs/validation_findings.yaml``.

Each finding is produced by a rule over the validation's aggregates: the rule reads the
numbers, decides whether there is a finding and how severe it is, and writes the evidence from
those numbers, so a rerun on other results gives another register. A finding has:

* ``id``: stable across runs (``VAL-<nn>``), so that a later fix can refer to it;
* ``severity``: ``high`` (changes what the monitoring catches, or a reported result does not
  hold), ``medium`` (a measured weakness to address before relying on the number), ``low``
  (limited effect, or a point of method, documentation or reproducibility);
* ``component``: what it is about (the champion, the GNN, the rules, the queue, ...);
* ``datasets``, ``title``, ``evidence`` (numbers, each computed by code) and a
  ``recommendation``; ``status`` is ``open``: findings are fixed later, not here.

The criteria of each rule are in its docstring and repeated in ``docs/validation.md``.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from fincrime.validation_report import Validation
from fincrime.validation_stats import PSI_MAJOR, classify_differences

SEVERITIES = ("high", "medium", "low")
METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "best_f1:f1": "F1 at the best-F1 threshold",
    "budget_10:recall": "recall at 10 per 10k",
    "budget_10:precision": "precision at 10 per 10k",
    "budget_100:recall": "recall at 100 per 10k",
    "budget_10:flagged_per_10k": "alert volume at 10 per 10k",
}
Finding = dict[str, Any]


def g(document: Any, *keys: Any, default: Any = None) -> Any:
    """``document[k1][k2]...``, or ``default`` where a key is missing."""
    for key in keys:
        if (isinstance(document, dict) and key in document) or (
            isinstance(document, list)
            and isinstance(key, int)
            and -len(document) <= key < len(document)
        ):
            document = document[key]
        else:
            return default
    return document


def r3(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.4g}")
    if isinstance(value, list | tuple):
        return [r3(v) for v in value]
    if isinstance(value, dict):
        return {k: r3(v) for k, v in value.items()}
    return value


def _f3(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _full(validations: Sequence[Validation]) -> list[Validation]:
    return [v for v in validations if v.full]


def finding(
    fid: str,
    severity: str,
    component: str,
    title: str,
    datasets: Sequence[str],
    evidence: dict[str, Any],
    recommendation: str,
) -> Finding:
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}")
    return {
        "id": fid,
        "severity": severity,
        "component": component,
        "title": title,
        "datasets": list(datasets),
        "evidence": r3(evidence),
        "recommendation": recommendation,
        "status": "open",
    }


# Rules ----------------------------------------------------------------------------------------


def untyped_gap(vs: Sequence[Validation]) -> Finding | None:
    """High when the champion at its best-F1 threshold finds under 10% of the untyped
    laundering on test in some dataset (the model finds the typologies, not the rest)."""
    evidence, worst = {}, 1.0
    for v in _full(vs):
        cov = g(v.part("coverage"), "detectors", default={})
        row = {}
        for name in ("champion_best_f1", "champion_budget_100", "rules_configured", "queue"):
            cell = g(cov, name, "untyped")
            if cell:
                row[name] = f"{cell['k']}/{cell['n']} ({100 * (cell['rate'] or 0):.1f}%)"
        best = g(cov, "champion_best_f1", "untyped", "rate")
        if best is not None:
            worst = min(worst, best)
        if row:
            evidence[v.dataset] = row
    if not evidence:
        return None
    severity = "high" if worst < 0.10 else "medium"
    return finding(
        "VAL-01",
        severity,
        "LightGBM champion; case queue",
        "Laundering outside the listed attempts is almost never flagged",
        [v.dataset for v in _full(vs)],
        {"untyped recall on test (flagged/untyped laundering transactions)": evidence},
        "Report untyped laundering as a separate coverage line in every model report, and give it"
        " its own detector (hub-account behaviour, cash and cheque corridors) instead of"
        " expecting the transaction model to find it.",
    )


def degradation(vs: Sequence[Validation]) -> Finding | None:
    """Medium when a 95% bootstrap interval of a test-minus-validation difference of the
    champion excludes zero on the side of a loss; low otherwise."""
    evidence, significant = {}, []
    for v in _full(vs):
        deg = g(v.part("performance"), "detectors", "champion", "degradation", "test", default={})
        row = {}
        for key, entry in deg.items():
            if not entry or entry.get("interval") is None:
                continue
            low, high = entry["interval"]
            row[key] = {
                "validation": entry["base"],
                "test": entry["other"],
                "difference": entry["difference"],
                "interval": [low, high],
            }
            loss = key.endswith(("pr_auc", "f1", "recall", "precision"))
            if loss and high < 0:
                significant.append(f"{v.dataset} {METRIC_LABELS.get(key, key)}")
        if row:
            evidence[v.dataset] = row
    if not evidence:
        return None
    return finding(
        "VAL-02",
        "medium" if significant else "low",
        "LightGBM champion",
        "Out-of-time loss from validation to test"
        + (": significant for " + ", ".join(significant) if significant else ": within noise"),
        [v.dataset for v in _full(vs)],
        {"test minus validation, 95% block-bootstrap interval": evidence},
        "Quote test, not validation, as the expected performance; validation is where the"
        " thresholds were chosen and is optimistic. Re-measure the loss on each new period.",
    )


def tail_set(vs: Sequence[Validation]) -> Finding | None:
    """Low: the tail after the documented period is mostly laundering, so its metrics are not
    those of a monitoring population."""
    evidence = {}
    for v in _full(vs):
        tail = g(v.part("performance"), "detectors", "champion", "splits", "tail")
        if tail:
            evidence[v.dataset] = {
                "rows": tail["rows"],
                "prevalence": tail["prevalence"],
                "pr_auc": tail["pr_auc"],
                "flagged_per_10k_at_best_f1": g(tail, "points", "best_f1", "flagged_per_10k"),
                "score_psi_train_to_tail": g(
                    v.part("stability"), "score", "psi", "train->tail", "psi"
                ),
            }
    if not evidence:
        return None
    return finding(
        "VAL-03",
        "low",
        "evaluation design",
        "The tail after the documented period is not an out-of-time test of monitoring",
        list(evidence),
        evidence,
        "Keep reporting the tail apart and never as evidence of performance: it measures how the"
        " simulation's attempts wind down, at a prevalence no bank sees.",
    )


def feature_drift(vs: Sequence[Validation]) -> Finding | None:
    """Medium when at least three of the champion's 15 highest-gain features shift by a PSI
    above 0.25 from train to test, or a split classifier on the model's features without the
    calendar ones tells two splits apart with ROC-AUC above 0.9."""
    evidence, flagged = {}, False
    for v in _full(vs):
        st = v.part("stability")
        if not st:
            continue
        gain = st["gain_share"]
        top = sorted(gain, key=lambda k: -gain[k])[:15]
        major = {
            f: st["features"][f]["train->test"]["psi"]
            for f in top
            if (g(st, "features", f, "train->test", "psi") or 0) >= PSI_MAJOR
        }
        worst = sorted(
            ((g(x, "train->test", "psi") or 0, f) for f, x in st["features"].items()),
            reverse=True,
        )[:6]
        adv = g(v.part("leakage"), "runs", "adversarial", "pairs", default=[])
        perm = g(v.part("leakage"), "runs", "adversarial", "permutation")
        auc = {
            f"{p['first']}->{p['second']}": p["held_out_roc_auc"]
            for p in adv
            if p.get("features") == "model_without_calendar"
        }
        evidence[v.dataset] = {
            "score_psi_train_to_test_deciles": g(st, "score", "psi", "train->test", "psi"),
            "score_psi_train_to_test_alert_bins": g(st, "decision", "psi", "train->test", "psi"),
            "top15_gain_features_with_psi_above_0.25": major,
            "largest_feature_psi_train_to_test": {f: p for p, f in worst},
            "split_classifier_roc_auc": auc,
            "test_pr_auc_drop_when_permuted": {
                k: perm["reference_pr_auc"] - x
                for k, x in (perm or {}).get("permuted_pr_auc", {}).items()
                if x is not None and k not in ("hour", "weekday")
            },
        }
        if len(major) >= 3 or any((a or 0) > 0.9 for a in auc.values()):
            flagged = True
    if not evidence:
        return None
    return finding(
        "VAL-04",
        "medium" if flagged else "low",
        "features (history windows, graph snapshots)",
        "Features drift from train to test; train starts before their windows are full"
        if flagged
        else "Feature drift from train to test stays limited",
        list(evidence),
        evidence,
        "Start the training rows after the longest window (7 days) is full, or express the"
        " windowed and graph features relative to what the window could hold; monitor the PSI of"
        " the score in the alert bins, which is what decides alerts.",
    )


def clock_proxies(vs: Sequence[Validation]) -> Finding | None:
    """Low when permuting ``weekday`` or ``hour`` on test costs less than 0.02 of PR-AUC,
    medium otherwise (the model would lean on the calendar of a 10- or 16-day simulation)."""
    evidence, worst = {}, 0.0
    for v in _full(vs):
        perm = g(v.part("leakage"), "runs", "adversarial", "permutation")
        if not perm:
            continue
        ref = perm["reference_pr_auc"]
        drops = {f: ref - x for f, x in perm["permuted_pr_auc"].items() if x is not None}
        worst = max([worst, *(drops.get(f, 0) for f in ("weekday", "hour"))])
        evidence[v.dataset] = {
            "test_pr_auc_subsample": ref,
            "pr_auc_drop_when_permuted": drops,
            "weekday_psi_train_to_test": g(
                v.part("stability"), "features", "weekday", "train->test", "psi"
            ),
            "gain_share": g(v.part("leakage"), "clock_features_gain_share"),
        }
    if not evidence:
        return None
    return finding(
        "VAL-05",
        "medium" if worst >= 0.02 else "low",
        "LightGBM champion (calendar features)",
        "Calendar features: weekday and hour",
        list(evidence),
        evidence,
        "Drop `weekday` or replace it with features of the account's own weekly rhythm: a test"
        " period of a few days cannot show that a weekly pattern learnt in train holds; keep"
        " `hour` under watch.",
    )


def seed_spread(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the stacked model's test PR-AUC gain over the champion, or an ablation's
    loss, is smaller than two standard deviations of the champion's test PR-AUC over seeds."""
    evidence, within = {}, []
    for v in _full(vs):
        seeds = g(v.part("open_items"), "seeds")
        if not seeds:
            continue
        sd = g(seeds, "spread", "test_pr_auc", "sd")
        champ = g(v.champion, "results", "main", "test", "pr_auc")
        stack = g(v.stack, "results", "stack", "test", "pr_auc")
        ablations = {
            m: g(v.champion, "results", m, "test", "pr_auc") for m in ("no_graph", "no_rules")
        }
        deltas = {"stack": None if stack is None else stack - champ}
        deltas |= {m: None if x is None else x - champ for m, x in ablations.items()}
        evidence[v.dataset] = {
            "runs": g(seeds, "spread", "test_pr_auc", "n"),
            "test_pr_auc": {
                k: g(seeds, "spread", "test_pr_auc", k) for k in ("mean", "sd", "min", "max")
            },
            "test_best_f1": {
                k: g(seeds, "spread", "test_best_f1", k) for k in ("mean", "sd", "min", "max")
            },
            "validation_pr_auc_sd": g(seeds, "spread", "validation_pr_auc", "sd"),
            "differences_to_the_champion": deltas,
        }
        if sd:
            within += [
                f"{v.dataset} {k}" for k, d in deltas.items() if d is not None and abs(d) < 2 * sd
            ]
    if not evidence:
        return None
    return finding(
        "VAL-06",
        "medium" if within else "low",
        "LightGBM champion; GNN stacking; ablations",
        "Run-to-run spread of the champion"
        + (" is as large as some reported differences" if within else ""),
        list(evidence),
        {**evidence, "differences_within_two_sd": within},
        "Report the champion as a mean and spread over seeds, and decide champion against"
        " challenger on differences larger than that spread.",
    )


def shuffled_control(vs: Sequence[Validation]) -> Finding | None:
    """Shuffled-label controls (labels permuted, the champion's hyperparameters and rounds).
    A leak would show as PR-AUC well above the prevalence: high when the mean control PR-AUC
    exceeds twice the prevalence. Otherwise the ROC-AUC is read: low when its mean, inside
    deciles of the controls' own leaf density (how much training data surrounds a row in the
    trees), is within 0.05 of 0.5; medium when it stays further away, an unexplained ranking
    of laundering below licit transfers that makes the control's ROC-AUC unfit as a test."""
    evidence, away, leak, summary = {}, False, False, []
    for v in _full(vs):
        controls = g(v.part("open_items"), "controls")
        if not controls:
            continue
        within = g(controls, "within_leaf_density_roc_auc")
        if not within or within.get("mean") is None:
            within = g(controls, "within_train_density_roc_auc")
        if not within or within.get("mean") is None:
            within = g(controls, "within_payment_format_roc_auc")
        runs = controls["runs"]
        lift = [r["pr_auc"] / r["prevalence"] for r in runs if r["pr_auc"] and r["prevalence"]]
        evidence[v.dataset] = {
            "roc_auc_over_permutations": g(controls, "roc_auc"),
            "within_payment_format_roc_auc": g(controls, "within_payment_format_roc_auc"),
            "within_train_density_roc_auc": g(controls, "within_train_density_roc_auc"),
            "within_leaf_density_roc_auc": g(controls, "within_leaf_density_roc_auc"),
            "pr_auc_over_prevalence": lift,
            "runs": [
                {
                    k: r.get(k)
                    for k in (
                        "run",
                        "roc_auc",
                        "within_payment_format_roc_auc",
                        "within_leaf_density_roc_auc",
                        "typed_vs_licit_roc_auc",
                        "untyped_vs_licit_roc_auc",
                    )
                }
                for r in runs
            ],
            "by_origin": {r["run"]: r.get("by_origin") for r in runs},
        }
        mean = g(controls, "roc_auc", "mean")
        inside = g(within, "mean")
        summary.append(f"{v.dataset} {_f3(mean)} ({_f3(inside)} within leaf density)")
        if inside is not None and abs(inside - 0.5) > 0.05:
            away = True
        if lift and sum(lift) / len(lift) > 2:
            leak = True
    if not evidence:
        return None
    return finding(
        "VAL-07",
        "high" if leak else ("medium" if away else "low"),
        "LightGBM shuffled-label control",
        "Shuffled-label controls: mean ROC-AUC " + ", ".join(summary),
        list(evidence),
        evidence,
        "Judge the control by its PR-AUC against the prevalence, over several permutations; its"
        " ROC-AUC moves far from 0.5 between permutations and is not a test of leakage on its"
        " own.",
    )


def stacking_protocol(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the out-of-fold GNN score the stacked model is trained on has a PR-AUC on
    train under 60% of the fold-mean score's PR-AUC on validation (the feature is weaker in
    training than where it is used)."""
    evidence, weak = {}, False
    for v in _full(vs):
        s = g(v.part("open_items"), "stacking")
        if not s:
            continue
        ratio = (s["train_oof_pr_auc"] or 0) / (s["validation_fold_mean_pr_auc"] or 1)
        evidence[v.dataset] = {
            "train_oof_pr_auc_by_fold": [f["oof_pr_auc"] for f in s["folds"]],
            "train_oof_pr_auc": s["train_oof_pr_auc"],
            "validation_fold_mean_pr_auc": s["validation_fold_mean_pr_auc"],
            "test_fold_mean_pr_auc": s["test_fold_mean_pr_auc"],
            "psi_train_oof_to_validation": s["psi_train_oof_to_validation"],
            "stacked_rounds": s.get("stack_rounds"),
            "champion_rounds": s.get("champion_rounds"),
            "stacked_test_pr_auc": s.get("stack_test_pr_auc"),
            "validation_fitted_blend_test_pr_auc": g(s, "blend", "test", "pr_auc"),
            "champion_test_pr_auc": g(s, "blend", "test", "champion_pr_auc"),
        }
        weak |= ratio < 0.6
    if not evidence:
        return None
    return finding(
        "VAL-08",
        "medium" if weak else "low",
        "GNN challenger (stacking)",
        "The stacked model learns from a GNN score far weaker than the one it meets"
        if weak
        else "The stacked model's GNN score is about as strong in train as where it is used",
        list(evidence),
        evidence,
        "Fit the combination where both inputs are out of sample, as the validation-fitted"
        " blend does, or use forward-chaining folds that start after a burn-in; compare it with"
        " the champion over seeds.",
    )


def activity_spike(vs: Sequence[Validation]) -> Finding | None:
    """Medium when periodic payers (an outflow 7 days before, or 14 days before with nothing in
    between) make up more than half of the scenario's test candidates."""
    evidence, periodic = {}, False
    for v in _full(vs):
        a = g(v.part("open_items"), "activity_spike")
        if not a:
            continue
        test, val = a["by_split"].get("test", {}), a["by_split"].get("validation", {})
        share = (test.get("periodic") or 0) / (test.get("candidates") or 1)
        fridays = [d for d in a["days"] if d["weekday"] == "Friday" and d["split"] != "tail"]
        evidence[v.dataset] = {
            "candidates_per_10k": {"validation": val.get("per_10k"), "test": test.get("per_10k")},
            "test_candidates_of_periodic_payers": share,
            "without_periodic_payers_per_10k": {
                "validation": val.get("not_periodic_per_10k"),
                "test": test.get("not_periodic_per_10k"),
            },
            "at_configured_ratio_per_10k": {
                "validation": val.get("at_configured_ratio_per_10k"),
                "test": test.get("at_configured_ratio_per_10k"),
            },
            "fridays": [
                {
                    k: d[k]
                    for k in (
                        "day",
                        "split",
                        "candidates",
                        "median_ratio",
                        "sent_7_days_before",
                        "sent_14_days_before_only",
                    )
                }
                for d in fridays
            ],
        }
        periodic |= share > 0.5
    if not evidence:
        return None
    return finding(
        "VAL-09",
        "medium" if periodic else "low",
        "rules engine (activity_spike)",
        "activity_spike fires on weekly and fortnightly payers: its 7-day baseline is one cycle"
        if periodic
        else "activity_spike candidates are mostly not periodic payments",
        list(evidence),
        evidence,
        "Compare a day with the same weekday of earlier weeks (or a 28-day baseline), or leave"
        " out payments that repeat a counterparty and amount; then re-tune its threshold.",
    )


def grids(vs: Sequence[Validation]) -> Finding | None:
    """Low: the two prioritisation grids widened after test had been seen, measured against
    the first grids."""
    evidence = {}
    for v in _full(vs):
        gr = g(v.part("open_items"), "grids")
        if not gr:
            continue
        evidence[v.dataset] = {
            "first_l2_grid": gr["first_l2_grid"],
            "l2_grid": gr["l2_grid"],
            "strategies": {
                k: {
                    "l2_first_grid": s["first_grid_l2"],
                    "l2_reported": s["reported_l2"],
                    "test_recall_transactions_first_grid": s["first_grid_test"][
                        "recall_transactions"
                    ],
                    "test_recall_transactions_reported": s["reported_test"]["recall_transactions"],
                }
                for k, s in gr["strategies"].items()
            },
        }
    if not evidence:
        return None
    changed = [
        f"{d} {k}"
        for d, e in evidence.items()
        for k, s in e["strategies"].items()
        if s["l2_first_grid"] != s["l2_reported"]
    ]
    moved = [
        abs(s["test_recall_transactions_first_grid"] - s["test_recall_transactions_reported"])
        for e in evidence.values()
        for s in e["strategies"].values()
        if s["test_recall_transactions_first_grid"] is not None
        and s["test_recall_transactions_reported"] is not None
    ]
    return finding(
        "VAL-10",
        "low",
        "case queue (prioritisation)",
        f"The widened penalty grid changes the chosen penalty of {len(changed)}"
        f" {'strategy' if len(changed) == 1 else 'strategies'} and"
        f" the queue's test recall by at most {100 * max(moved or [0]):.1f} points",
        list(evidence),
        {
            **evidence,
            "strategies_whose_penalty_changed": changed,
            "capacity_grid": "feeds no fitted choice; it only extends the reported curve",
        },
        "Fix grids before reading test; where a value lands on a grid edge, widen on validation"
        " only and say so, as the queue's write-up does.",
    )


def hyperparameters(vs: Sequence[Validation]) -> Finding | None:
    """Medium when a random hyperparameter draw on a dataset that reused another dataset's
    search beats the champion's validation PR-AUC by more than two seed standard deviations;
    low otherwise."""
    evidence, better = {}, []
    for v in _full(vs):
        h = g(v.part("open_items"), "hyperparameters")
        if not h or not h.get("initial_params_from"):
            continue
        sd = g(v.part("open_items"), "seeds", "spread", "validation_pr_auc", "sd")
        best = g(h, "best_probe")
        evidence[v.dataset] = {
            "parameters_from": h["initial_params_from"],
            "champion_validation_pr_auc": h["champion_validation_pr_auc"],
            "probes": [
                {
                    "run": p["run"],
                    "validation_pr_auc": p["validation_pr_auc"],
                    "rounds": p["rounds"],
                }
                for p in h.get("probes", [])
            ],
            "seed_sd_validation_pr_auc": sd,
        }
        if best and sd and best["validation_pr_auc"] - h["champion_validation_pr_auc"] > 2 * sd:
            better.append(v.dataset)
    if not evidence:
        return None
    return finding(
        "VAL-11",
        "medium" if better else "low",
        "LightGBM champion (hyperparameters)",
        "Borrowed hyperparameters"
        + (
            ": a random draw does better on validation"
            if better
            else ": no draw does clearly better"
        ),
        list(evidence),
        evidence,
        "Run the dataset's own search when it is the reported model; until then state that its"
        " hyperparameters come from another dataset.",
    )


def below_line_model(vs: Sequence[Validation]) -> Finding | None:
    """Low, or medium when the first band under the best-F1 threshold holds laundering at
    more than a third of the precision above it on test (a cheap gain left on the table)."""
    evidence, cheap = {}, []
    for v in _full(vs):
        m = g(v.part("below_the_line"), "model", default={})
        row = {}
        for point, e in m.items():
            test = e.get("test")
            if not test:
                continue
            band = test["bands"][0]
            row[point] = {
                "precision_above": test["precision"],
                "band_1_rate": band["laundering"]["rate"],
                "band_1_interval": [band["laundering"]["low"], band["laundering"]["high"]],
                "band_1_new_attempts": band["new_attempts"],
                "recall_if_lowered_to_band_1": band["cumulative_recall"],
                "precision_if_lowered_to_band_1": band["cumulative_precision"],
                "review_sample_hits_of_100": band["review_sample"]["k"],
            }
            if (
                point == "best_f1"
                and (band["laundering"]["rate"] or 0) > (test["precision"] or 1) / 3
            ):
                cheap.append(v.dataset)
        if row:
            evidence[v.dataset] = row
    if not evidence:
        return None
    return finding(
        "VAL-12",
        "medium" if cheap else "low",
        "LightGBM champion (operating thresholds)",
        "Below the best-F1 threshold a band of the same size is "
        + ", ".join(
            f"{100 * (e['best_f1']['band_1_rate'] or 0):.1f}% laundering on {d}'s test"
            for d, e in evidence.items()
            if "best_f1" in e
        ),
        list(evidence),
        evidence,
        "Keep a periodic below-the-line sample (100 alerts per band is enough to see rates of a"
        " few percent) and move a threshold only on validation evidence.",
    )


def rules_configured(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the scenarios at the thresholds of the scenarios file flag more than ten
    times the shared alert budget on test."""
    evidence, over = {}, []
    for v in _full(vs):
        cov = g(v.part("coverage"), "detectors", default={})
        conf, chosen = cov.get("rules_configured"), cov.get("rules_chosen")
        if not conf:
            continue
        budget = g(v.rules, "budget_alerts_per_10k")
        btl = g(v.part("below_the_line"), "rules", default={})
        bands = {
            s: {
                "above_per_10k": g(e, "test", "above", "per_10k"),
                "above_alert_precision": g(e, "test", "above", "alert_precision", "rate"),
                "one_step_more_permissive": {
                    k: g(e, "test", "bands", 0, k)
                    for k in ("value", "per_10k", "new_laundering", "new_attempts")
                },
            }
            for s, e in btl.items()
        }
        evidence[v.dataset] = {
            "configured_flagged_per_10k": conf["flagged_per_10k"],
            "chosen_flagged_per_10k": g(chosen, "flagged_per_10k"),
            "budget_alerts_per_10k": budget,
            "configured_attempt_recall": conf["attempts"]["rate"],
            "chosen_attempt_recall": g(chosen, "attempts", "rate"),
            "scenarios": bands,
        }
        if budget and conf["flagged_per_10k"] > 10 * budget:
            over.append(v.dataset)
    if not evidence:
        return None
    return finding(
        "VAL-13",
        "medium" if over else "low",
        "rules engine (configured thresholds)",
        "The thresholds of the scenarios file are far looser than the alert budget"
        if over
        else "The thresholds of the scenarios file stay near the alert budget",
        list(evidence),
        evidence,
        "Treat the scenarios file's values as the below-the-line floor and put the tuned values"
        " in the file as the operating thresholds, so that the case queue's rule trigger works"
        " within the budget.",
    )


def dollars(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the champion at its best-F1 threshold reaches under half of the laundered
    dollars of test, or its interval spans more than 40 points (a few transfers decide it)."""
    evidence, weak = {}, False
    for v in _full(vs):
        d = v.part("dollars")
        if not d:
            continue
        det = d["detectors"]
        best = det.get("champion_best_f1", {})
        rank = {r["budget"]: r for r in d["ranking"]["score_times_usd"]}
        base = {r["budget"]: r for r in d["ranking"]["score"]}
        evidence[v.dataset] = {
            "laundered_usd": d["laundering_usd"],
            "concentration": d["concentration"],
            "share_reached": {k: [x["share"], x["low"], x["high"]] for k, x in det.items()},
            "at_10_per_10k": {
                "score": {
                    "transactions": base[10.0]["recall_transactions"],
                    "dollars": base[10.0]["recall_usd"],
                },
                "score_times_usd": {
                    "transactions": rank[10.0]["recall_transactions"],
                    "dollars": rank[10.0]["recall_usd"],
                },
            },
        }
        if (best.get("share") or 0) < 0.5 or (
            (best.get("high") or 0) - (best.get("low") or 0)
        ) > 0.4:
            weak = True
    if not evidence:
        return None
    return finding(
        "VAL-14",
        "medium" if weak else "low",
        "LightGBM champion; case queue (dollar coverage)",
        "Laundered dollars sit in a few transfers that the transaction ranking does not favour"
        if weak
        else "The champion reaches most laundered dollars at its best-F1 threshold",
        list(evidence),
        evidence,
        "Report dollar recall next to transaction recall, and add a value-weighted ranking or"
        " case label to the queue so that the largest transfers are reviewed first.",
    )


def queue_typologies(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the case queue at its capacity detects under a quarter of the test attempts
    of some typology with at least ten attempts."""
    evidence, low = {}, []
    for v in _full(vs):
        q = g(v.part("coverage"), "detectors", "queue")
        if not q:
            continue
        row = {
            t: f"{q[t]['k']}/{q[t]['n']}" for t in g(v.part("coverage"), "typologies", default=[])
        }
        if row:
            evidence[v.dataset] = row
        low += [f"{v.dataset} {t}" for t in row if q[t]["n"] >= 10 and (q[t]["rate"] or 0) < 0.25]
    if not evidence:
        return None
    return finding(
        "VAL-15",
        "medium" if low else "low",
        "case queue (prioritisation)",
        "Some typologies are rarely reached at the queue's capacity"
        if low
        else "Every typology is reached at the queue's capacity",
        list(evidence),
        {"attempts detected / present on test, 100 cases a day": evidence, "under_25pct": low},
        "Track recall per typology for the queue, not only overall; consider a per-typology"
        " floor (a share of capacity for cycle and bipartite signals).",
    )


def transfer(vs: Sequence[Validation]) -> Finding | None:
    """Medium when the champion moved unchanged to a lower-prevalence dataset loses more than
    a third of its test PR-AUC, or its source thresholds flag more than twice the intended
    volume."""
    evidence, bad = {}, False
    for v in vs:
        for source, t in v.transfers.items():
            src = next((s for s in vs if s.dataset == source), None)
            src_pr = g(src.champion if src else None, "results", "main", "test", "pr_auc")
            test = t["splits"].get("test", {})
            entry = {
                "prevalence": t["prevalence"],
                "test_pr_auc": test.get("pr_auc"),
                "source_test_pr_auc": src_pr,
                "flagged_per_10k_at_source_budget_10": g(
                    test, "source", "budget_10", "flagged_per_10k"
                ),
                "precision_at_source_budget_10": g(test, "source", "budget_10", "precision"),
                "f1_at_refit_best_f1": g(test, "target_validation", "best_f1", "f1"),
                "precision_at_budget": test.get("precision_at_budget"),
                "retrained_test_pr_auc": g(v.champion, "results", "main", "test", "pr_auc"),
                "retrained_run": g(v.champion, "run"),
            }
            evidence[f"{v.dataset} with the {source} champion"] = entry
            if src_pr and (test.get("pr_auc") or 0) < src_pr * 2 / 3:
                bad = True
            if (entry["flagged_per_10k_at_source_budget_10"] or 0) > 20:
                bad = True
    if not evidence:
        return None
    return finding(
        "VAL-16",
        "medium" if bad else "low",
        "LightGBM champion (robustness)",
        "Transferred to a lower prevalence, the champion keeps "
        + ", ".join(
            f"{100 * (e['test_pr_auc'] or 0) / (e['source_test_pr_auc'] or 1):.0f}% of its test"
            f" PR-AUC ({k.split(' with')[0]})"
            for k, e in evidence.items()
        ),
        [v.dataset for v in vs if v.transfers],
        evidence,
        "Re-fix thresholds on each portfolio's own validation period and budget alerts by"
        " volume; expect precision at a fixed volume to scale with prevalence.",
    )


def identity(vs: Sequence[Validation]) -> Finding | None:
    """Low: how much of the test laundering touches an account that already laundered in
    train, and how much easier it is for the champion."""
    evidence = {}
    for v in _full(vs):
        i = g(v.part("leakage"), "identity")
        if not i:
            continue
        evidence[v.dataset] = {
            name: {
                "laundering_share": s["laundering_share"],
                "prevalence": s["prevalence"],
                "pr_auc": s["pr_auc"],
                "recall_budget_10": g(s, "recall_budget_10", "rate"),
            }
            for name, s in i["subsets"].items()
        }
        start = g(v.part("leakage"), "attempt_start", "points", "budget_10")
        if start:
            evidence[v.dataset]["attempt_recall_budget_10"] = {
                k: f"{x['k']}/{x['n']}" for k, x in start.items()
            }
    if not evidence:
        return None
    return finding(
        "VAL-17",
        "low",
        "LightGBM champion (identity)",
        "Laundering by accounts that laundered in train: PR-AUC "
        + ", ".join(
            f"{_f3(e['an end laundered in train']['pr_auc'])} against"
            f" {_f3(e['no end laundered in train']['pr_auc'])} ({d})"
            for d, e in evidence.items()
            if "an end laundered in train" in e
        ),
        list(evidence),
        evidence,
        "Report recall for laundering by accounts new since train apart; that is the harder and"
        " more realistic number.",
    )


def side_tables(vs: Sequence[Validation]) -> Finding | None:
    """Low when the same-day dollar rates move fewer than 0.01% of test transfers across a
    rule's dollar threshold and change no decision of the champion; medium otherwise."""
    evidence, material = {}, False
    for v in _full(vs):
        lk = v.part("leakage")
        fx = g(lk, "fx")
        hd = g(lk, "high_degree")
        prefix = [p for p in g(lk, "prefix", default=[]) if p.get("rates") == "prefix"]
        if not fx:
            continue
        flips = sum(x["rows"] for x in fx["rescored"]["decision_changes"].values())
        share = fx["test_rows_crossing_a_rule_threshold"] / max(fx["test_rows"], 1)
        evidence[v.dataset] = {
            "rate_max_relative_deviation": fx["rates"]["max_relative_deviation_from_period_median"],
            "rate_max_day_to_day_change": fx["rates"]["max_relative_day_to_day_change"],
            "test_rows_crossing_a_rule_threshold": fx["test_rows_crossing_a_rule_threshold"],
            "decision_changes_when_repriced": fx["rescored"]["decision_changes"],
            "max_abs_score_change": fx["rescored"]["max_abs_score_change"],
            "prefix_with_recomputed_rates": [
                {
                    "cut": p["cut"],
                    "values_different": p["values_different"],
                    "values_compared": p["values_compared"],
                }
                for p in prefix
            ],
        }
        if hd:
            evidence[v.dataset]["high_degree"] = {
                k: hd.get(k)
                for k in (
                    "accounts",
                    "hours_to_threshold",
                    "train_rows",
                    "rows_before_threshold",
                    "laundering_before_threshold",
                    "train_laundering",
                )
            }
        material |= share > 1e-4 or flips > 0
    if not evidence:
        return None
    return finding(
        "VAL-18",
        "medium" if material else "low",
        "features (dollar rates, high-degree segment)",
        "The two non-causal inputs, quantified",
        list(evidence),
        evidence,
        "Price each day with the previous day's rates and build the segment from the rows before"
        " each training day; neither changes a decision today, but both would on data whose"
        " rates or hubs move.",
    )


def prefix(vs: Sequence[Validation]) -> Finding | None:
    """With the full data's dollar rates, a feature of a transaction before the cut that changes
    once the rows from the cut on are dropped reads later rows. High when a change exceeds
    rounding (``validation_stats.classify_differences``: running-sum features, values within
    ``ROUNDING_TOLERANCE`` relative, and rule candidates that sit exactly on a grid value). When
    every change is of that kind (later rows still move earlier values, through the order of a
    floating-point sum): medium if it changes a decision of the champion or its effect was not
    measured, low otherwise. No finding when nothing changes."""
    evidence, structural, rounding = {}, False, False
    for v in _full(vs):
        runs = [p for p in g(v.part("leakage"), "prefix", default=[]) if p.get("rates") == "full"]
        for p in runs:
            if not p["values_different"]:
                continue
            ties = g(v.part("leakage"), "rule_grid_ties", default={}) or {}
            kinds = classify_differences(p["features_different"], sum(ties.values()) > 0)
            evidence[f"{v.dataset} cut {p['cut']}"] = {
                "rows_compared": p["rows_compared"],
                "values_compared": p["values_compared"],
                "values_different": p["values_different"],
                "features_within_rounding": kinds["rounding"],
                "features_flipped_by_threshold_ties": kinds["threshold_ties"],
                "rule_candidates_on_a_grid_value": ties,
                "features_beyond_rounding": kinds["other"],
                "largest_relative_difference": max(
                    (x.get("max_relative_difference") or 0)
                    for x in p["features_different"].values()
                ),
                "score_effect": p.get("score_effect"),
            }
            structural |= bool(kinds["other"])
            effect = p.get("score_effect")
            changes = (
                None
                if effect is None
                else sum(sum(s["decision_changes"].values()) for s in effect.values())
            )
            rounding |= changes is None or changes > 0
    if not evidence:
        return None
    return finding(
        "VAL-19",
        "high" if structural else ("medium" if rounding else "low"),
        "features (history windows)",
        "Features of earlier transactions change beyond rounding when later rows are removed"
        if structural
        else "Through floating-point rounding, later rows move earlier transactions' dollar sums"
        " and rule candidates that sit on a threshold",
        list(dict.fromkeys(k.split(" cut")[0] for k in evidence)),
        evidence,
        "Compute each account's window sums from its own transfers (or in exact arithmetic)"
        " instead of differences of cumulative sums over a bucket of accounts, so that no row"
        " can move another account's earlier value (the streaming state already does), and keep"
        " rule scores off the exact grid values (round the ratio before comparing it).",
    )


def reproducibility(vs: Sequence[Validation]) -> Finding | None:
    """Low when the PR-AUC recomputed from the stored scores differs from the reported one
    by more than 1e-6 on some split (the scores are stored as float32 and tie at the top)."""
    evidence = {}
    for v in _full(vs):
        rep = g(v.part("performance"), "reproduced", default={})
        diffs = {
            s: {"reported": e["reported_pr_auc"], "from_stored_scores": e["recomputed_pr_auc"]}
            for s, e in rep.items()
            if e.get("reported_pr_auc") is not None
            and e.get("recomputed_pr_auc") is not None
            and abs(e["reported_pr_auc"] - e["recomputed_pr_auc"]) > 1e-6
        }
        if diffs:
            evidence[v.dataset] = diffs
    if not evidence:
        return None
    return finding(
        "VAL-20",
        "low",
        "LightGBM champion (stored scores)",
        "Metrics recomputed from the stored scores differ slightly where scores tie",
        list(evidence),
        evidence,
        "Store scores as float64 (or the raw margin) so that every reported metric can be"
        " recomputed exactly from the artefacts.",
    )


def random_split(vs: Sequence[Validation]) -> Finding | None:
    """Low: a random split ignores time; how much it would overstate the champion."""
    evidence = {}
    for v in _full(vs):
        r = g(v.part("leakage"), "runs", "random_split")
        champ = g(v.champion, "results", "main", "test", "pr_auc")
        if r:
            evidence[v.dataset] = {
                "random_split_test_pr_auc": r["test_pr_auc"],
                "temporal_test_pr_auc": champ,
                "random_split_test_best_f1": r["test_best_f1"],
            }
    if not evidence:
        return None
    return finding(
        "VAL-21",
        "low",
        "evaluation design",
        "A random split would "
        + (
            "overstate"
            if any(
                (e["random_split_test_pr_auc"] or 0) > (e["temporal_test_pr_auc"] or 0)
                for e in evidence.values()
            )
            else "not overstate"
        )
        + " the model",
        list(evidence),
        evidence,
        "Keep the temporal split; quote random-split results only as an upper bound.",
    )


RULES: tuple[Callable[[Sequence[Validation]], Finding | None], ...] = (
    untyped_gap,
    degradation,
    tail_set,
    feature_drift,
    clock_proxies,
    seed_spread,
    shuffled_control,
    stacking_protocol,
    activity_spike,
    grids,
    hyperparameters,
    below_line_model,
    rules_configured,
    dollars,
    queue_typologies,
    transfer,
    identity,
    side_tables,
    prefix,
    reproducibility,
    random_split,
)


def findings(validations: Sequence[Validation]) -> list[Finding]:
    out = [f for rule in RULES if (f := rule(validations)) is not None]
    order = {s: i for i, s in enumerate(SEVERITIES)}
    return sorted(out, key=lambda f: (order[f["severity"]], f["id"]))


def write_register(register: Sequence[Finding], path: Path) -> Path:
    header = (
        "# Findings of the independent validation, generated by `fincrime validation-report`.\n"
        "# Every number is computed from the validation's aggregates of IBM AMLworld synthetic\n"
        "# data (CDLA-Sharing-1.0); no record of the data appears here. Severity: high, medium,\n"
        "# low (criteria in docs/validation.md). Status open: fixes come after validation.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(
        {"findings": list(register)}, sort_keys=False, allow_unicode=True, width=100
    )
    path.write_text(header + body, encoding="utf-8")
    return path
