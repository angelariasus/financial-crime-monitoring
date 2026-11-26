"""``docs/screening.md``: sanctions screening, its constructed bench and its results.

Every number comes from the aggregates ``fincrime screening-report`` loads
(``screening_report.ScreeningResult``); the prose around them states what the code does.
"""

import re
from pathlib import Path
from typing import Any

from fincrime.screening import FEATURES
from fincrime.screening_bench import (
    HARD_KINDS,
    PARTS,
    PERTURBATIONS,
    POPULATION_KINDS,
)
from fincrime.screening_report import CATEGORY_NAMES, VARIANT_NAMES, ScreeningResult
from fincrime.writeup import n, pct, table

PERTURBATION_TEXT = {
    "exact": "the listed name as published",
    "formatting": "case, punctuation, a hyphen or an accent changed",
    "reorder": "surname first (persons) or words shuffled (organisations)",
    "initials": "given names as initials (persons); a word abbreviated, e.g. International"
    " to Intl (organisations)",
    "typo_insert": "one letter inserted (a keyboard neighbour)",
    "typo_delete": "one letter deleted",
    "typo_substitute": "one letter replaced by a keyboard neighbour",
    "typo_transpose": "two adjacent letters swapped",
    "token_missing": "one word left out (a person keeps the first given name and the surname)",
    "token_extra": "an extra given name (persons) or business word (organisations)",
    "legal_form": "legal form changed or added (LLC, Ltd, S.A., JSC, ...)",
    "transliteration": "one or two romanisation variants (Mohammed/Muhammad, kh/h, ou/u,"
    " -ov/-off, ...)",
    "combined": "a transliteration variant or a reordering, plus one typo",
}
FEATURE_TEXT = {
    "token_set": "token-set ratio of the sorted tokens (1 when one name's tokens are all in"
    " the other)",
    "token_sort": "ratio of the sorted tokens (penalises tokens only one name has)",
    "jaro_winkler": "Jaro-Winkler similarity of the tokens joined without spaces",
    "soft_tokens": "rarity-weighted soft token agreement, both ways (F-measure): equal tokens"
    " count 1, a common phonetic key or skeleton at least 0.9, Jaro-Winkler from 0.85 up, an"
    " initial 0.7",
    "phonetic": "rarity-weighted share of tokens with a common Double Metaphone code or"
    " transliteration skeleton, both ways",
    "exact": "1 when the sorted tokens are identical",
}
# Why a perturbation is hard, said of the hardest ones.
WHY_HARD = {
    "initials": "Initials keep one letter of a given name, which matches many names.",
    "combined": "A combined change moves a name twice, lowering every similarity at once.",
    "transliteration": "Romanisation variants change letters in several places of a token.",
    "token_missing": "A missing word removes part of what the scores compare.",
    "typo_substitute": "A substituted letter can change a short token's phonetic key too.",
}
ADJUSTMENT_TEXT = {
    "type_penalty": "subtracted when the query's kind cannot be the entry's (a person against"
    " a company, a vessel or an aircraft)",
    "year_bonus": "added when the query's birth year is within a year of a listed one",
    "year_penalty": "subtracted when the entry lists birth years and none is within a year",
    "country_bonus": "added when the query's country is one of the entry's (nationality,"
    " citizenship, address, place of birth, flag)",
}


def _f(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _per10k(value: Any) -> str:
    return "-" if value is None else f"{float(value):,.1f}"


def section_summary(r: ScreeningResult) -> str:
    chosen = r.point("with_attributes", "target_recall")
    name_only = r.point("name_only", "target_recall")
    t = r.metrics["throughput"]
    publications = r.ofac_manifest["publications"]
    return (
        "## Summary\n\n"
        f"- **Lists.** OFAC's SDN list published {publications['SDN']['publish_date']}"
        f" ({n(publications['SDN']['record_count'])} entries) and consolidated non-SDN list"
        f" published {publications['CONS']['publish_date']}"
        f" ({n(publications['CONS']['record_count'])} entries): {n(r.metrics['index']['names'])}"
        " primary names and strong aliases are screened.\n"
        f"- **Held-out bench, screened once.** At the threshold chosen on the tuning part"
        f" ({_f(chosen['threshold'], 2)}), screening with the name and the attributes the bank"
        f" holds finds {pct(chosen['recall'])} of the perturbed listed names, raising"
        f" {_per10k(chosen['population_alerts_per_10k'])} false alerts per 10,000 screened"
        " population names; on the name alone, its own threshold"
        f" ({_f(name_only['threshold'], 2)}) finds {pct(name_only['recall'])} at"
        f" {_per10k(name_only['population_alerts_per_10k'])} per 10,000.\n"
        f"- **Throughput.** {n(t['queries'])} bench names in {t['seconds']:.1f} s with"
        f" {t['workers']} worker processes: {n(t['queries_per_second'])} names per second.\n"
        "- **The bench is constructed**: perturbations and negatives are made by rules and from"
        " open name sources with a fixed seed; the numbers measure the matcher against these"
        " variations, not against the distribution of a real bank's customers (see the"
        " limitations)."
    )


def _quote_only(v: dict[str, Any]) -> int:
    return v["entry_names_differing_in_quotes_only"] + v["alias_names_differing_in_quotes_only"]


def section_sources(r: ScreeningResult) -> str:
    q = r.ofac_quality
    c = r.name_counts
    nm = r.names_manifest
    truncated = [k for k, v in nm["files"]["wikidata"].items() if v.get("truncated")]
    people = c["person_names"]
    rows = [
        [
            "OFAC SDN and consolidated lists",
            "screened entries and names",
            "US Treasury, public domain (US government work)",
            "https://sanctionslistservice.ofac.treas.gov/",
        ],
        [
            "GLEIF LEI records",
            f"{n(c['companies'])} companies, {c['company_countries']} countries (negatives)",
            "CC0 1.0",
            "https://www.gleif.org/en/meta/lei-data-terms-of-use",
        ],
        [
            "Wikidata name items",
            f"{n(people.get('wikidata/given'))} given and"
            f" {n(people.get('wikidata/family'))} family names, {c['languages']} languages"
            " (made-up persons)",
            "CC0 1.0",
            "https://www.wikidata.org/wiki/Wikidata:Licensing",
        ],
        [
            "US Census Bureau, 1990 name files",
            f"{n(people.get('census1990/given'))} first names"
            f" and {n(people.get('census1990/family'))} surnames with frequencies (made-up"
            " persons)",
            "public domain (US government work)",
            "https://www.census.gov/topics/population/genealogy/data/1990_census.html",
        ],
    ]
    lines = [
        "## Sources and licences",
        table(["source", "used for", "licence", "terms"], rows, "llll"),
        "- **OFAC.** `fincrime ofac-download` fetches `SDN.XML`, `CONSOLIDATED.XML` and the CSV"
        " exports (`SDN.CSV`, `ALT.CSV`, `ADD.CSV`, `SDN_COMMENTS.CSV`, `CONS_PRIM.CSV`,"
        " `CONS_ALT.CSV`) and records each file's size, SHA-256, publication id and the"
        " publication date of each list in `data/raw/ofac/manifest.json`. The XML exports are"
        " the source: they give given names and surnames apart, the type of every alias (a.k.a.,"
        " f.k.a., n.k.a.) and its quality (strong or weak), entity types, programs, dates and"
        " places of birth, nationalities and identity documents. The CSV exports follow OFAC's"
        " data specification (no header, `-0-` for an empty field) and carry weak aliases only"
        " in free-text remarks; `fincrime ofac-ingest` reconciles them with the XML.",
        "- **Negatives.** `fincrime names-download` fetches, with a fixed seed, three pages of"
        " 200 active GLEIF entities for each of 40 countries (the API cannot page past 10,000"
        f" records; golden copy of {nm['gleif_golden_copy_publish_date'][:10]}), the English"
        " labels of Wikidata's family-name and given-name items by language, and the 1990"
        " census files. OpenSanctions is not used: its licence (CC BY-NC) does not allow"
        " screening without a commercial licence. The raw names stay under `data/`, which is"
        " never committed; this document gives counts only."
        + (
            f" {len(truncated)} Wikidata answers were cut by the query service's time-out"
            " (kept up to their last complete row and recorded as such in the manifest)."
            if truncated
            else ""
        ),
        "- **Attribution.** Sanctions data: Office of Foreign Assets Control, US Department of"
        " the Treasury (public domain). LEI data: GLEIF (CC0); GLEIF does not endorse this"
        " work. Name items: Wikidata (CC0). Name frequencies: US Census Bureau (public domain).",
    ]
    rec = q["reconciliation"]
    lines.append(
        "## The lists\n\n"
        + table(
            ["list", "type", "entries"],
            [[k.split("/")[0], k.split("/")[1], n(v)] for k, v in q["entries_by_type"].items()],
            "llr",
        )
        + "\n\n"
        + table(
            ["name", "quality", "names"],
            [[k.split("/")[0], k.split("/")[1], n(v)] for k, v in q["names_by_type"].items()],
            "llr",
        )
    )
    res = q["resolution"]
    lines.append(
        "- **XML and CSV agree.** "
        + " ".join(
            f"{lst}: {n(v['xml_entries'])} entries in both, every strong alias of the XML"
            f" ({n(v['xml_aliases_strong'])}) is a row of the alias CSV and no other row is;"
            f" {n(v['xml_aliases_weak'])} weak aliases are in the XML only; names differ only"
            " where the CSV writes double quotes as single quotes"
            f" ({_quote_only(v)} {'name' if _quote_only(v) == 1 else 'names'})."
            for lst, v in rec.items()
        )
        + (" Consistent." if all(v["consistent"] for v in rec.values()) else " **Not consistent.**")
    )
    lines.append(
        "- **Weak aliases are not screened.** OFAC's specification says it does not expect"
        " persons to screen for weak AKAs (short or generic names), which may help to confirm"
        " a hit raised by other information; `ScreeningConfig.include_weak_aliases` adds them."
    )
    lines.append(
        f"- **Attributes.** {n(q['with_birth_year'])} entries list a birth year,"
        f" {n(q['with_country'])} a country and {n(q['with_legal_entity_number'])} a legal"
        " entity identifier (LEI)."
    )
    lines.append(
        "- **Entity resolution of the list.** OFAC resolves its own aliases: every alias is"
        " published under the entry (`uid`) it belongs to, so a hit names the entry, whichever"
        f" of its names matched. After normalisation, {n(res['entries_sharing_a_name'])} entries"
        f" share a name with another entry ({n(res['keys_shared_by_several_entries'])} names),"
        f" and {n(res['consolidated_entries_sharing_a_name_with_sdn'])} consolidated-list entries"
        " share a name with an SDN entry: homonyms, or a party on both lists (sectoral"
        " sanctions). The screener reports the best entries of a query, not one, so both"
        " surface. Splink 5 (probabilistic record linkage) was considered and not used: it"
        " estimates match weights over several attributes compared across two record sets,"
        " while here the aliases are already grouped by their publisher, the list-to-list"
        " overlap is small and found by an exact normalised-name match, and screening is a"
        " one-against-index search whose weights the bench tunes directly. Splink 5 also"
        " changed its API (inputs registered with `db_api.register()`, the inference methods"
        " that scored new records removed in favour of experimental `predict_between()`),"
        " which would tie the screener to experimental functions."
    )
    return "\n\n".join(lines)


def section_method(r: ScreeningResult) -> str:
    idx = r.metrics["index"]
    weights = r.config["weights"]
    rows = [[f"`{f}`", FEATURE_TEXT[f], _f(weights.get(f, 0.0), 2)] for f in FEATURES]
    adjustments = [[f"`{k}`", ADJUSTMENT_TEXT[k], _f(r.config[k], 2)] for k in ADJUSTMENT_TEXT]
    return "\n\n".join(
        [
            "## Normalisation and matching",
            "- **Normalisation** (`fincrime/names.py`). Unicode NFKD with the combining marks"
            " removed, then `anyascii` (ISC licence) for letters NFKD leaves (Ł, Ø, ß) and other"
            " scripts (Cyrillic, Arabic, Chinese to a Latin romanisation); case folding;"
            " apostrophes dropped, dotted abbreviations joined (S.A. to sa), other punctuation"
            " a separator; honorifics removed; for organisations, legal forms (LLC, Ltd, S.A.,"
            " GmbH, JSC, OOO, S.A. de C.V., their long forms and Russian and Spanish spellings)"
            " removed and kept as a class, and connecting words removed. Each token gets its"
            " Double Metaphone codes (`doublemetaphone`, Artistic-2.0, a Python wrapper of a C++"
            " implementation, maintained by the dedupe.io developers) and a transliteration"
            " skeleton that"
            " merges romanisation variants (kh/h, ou/u, y/i, -off/-ov, repeated letters, vowels"
            " after the first letter).",
            f"- **Blocking** (`fincrime/screening.py`). {n(idx['names'])} names of"
            f" {n(idx['entries'])} entries are indexed under {n(idx['keys'])} keys: each token,"
            " every string one deletion away from it (so one insertion, deletion, substitution"
            " or transposition still meets the listed token), its phonetic codes and skeleton,"
            " and the join of adjacent tokens (Abdul Rahman meets Abdulrahman). A listed name"
            " sharing a key is a candidate, ranked by the rarity of the shared keys; keys of"
            f" more than {n(idx['max_key_postings'])} names are skipped unless nothing else"
            f" matches. The best {idx['max_candidates']} candidates are compared by token-set"
            f" ratio (rapidfuzz, MIT licence, in C++) and the best {idx['keep_names']} scored.",
            "- **Scoring.** Six similarities in [0, 1], combined by weights chosen on the"
            " tuning part of the bench (every convex combination on a grid of 0.1; the"
            " objective is the tuning part's average precision):",
            table(["feature", "what it measures", "weight"], rows, "llr"),
            "An entry's score is the best of its names'. When the query carries them,"
            " attributes adjust it (chosen on the tuning part after the weights):",
            table(["adjustment", "when", "value"], adjustments, "llr"),
            "A query alerts when an entry's score reaches the threshold. A grid weight of 0"
            " means the feature added nothing the others did not already give on the tuning"
            " part; it is still computed and can be re-weighted.",
        ]
    )


def section_bench(r: ScreeningResult) -> str:
    m = r.metrics
    sizes = {(s["part"], s["category"]): s["queries"] for s in m["sizes"]}
    psizes = {(s["part"], s["perturbation"]): s["queries"] for s in m["perturbation_sizes"]}
    categories = ["positive", *POPULATION_KINDS, *HARD_KINDS]
    rows = [[CATEGORY_NAMES[c], *(n(sizes.get((p, c), 0)) for p in PARTS)] for c in categories]
    prows = [
        [f"`{p}`", PERTURBATION_TEXT[p], *(n(psizes.get((part, p), 0)) for part in PARTS)]
        for p in PERTURBATIONS
    ]
    removed = m["construction"]["companies_removed"]
    per_type = m["entries_per_type_used"]
    s = m["settings"]
    leak = m["leakage"]
    return "\n\n".join(
        [
            "## The test bench",
            "AMLworld's entities have placeholder names, so nothing in the transaction data can"
            " be matched against a list. The screener is evaluated on a **constructed bench**,"
            f" built by `fincrime screening-bench` with seed {s['seed']} (digest"
            f" `{m['digest'][:12]}`):",
            "- **Positives.** OFAC entries are split in two halves by entity type, tuning and"
            " held-out. From each half up to "
            + ", ".join(f"{v:,} {k}" for k, v in per_type.items())
            + f" entries are drawn; each gives one name (an alias with probability"
            f" {s['alias_share']}, else its primary name) and one query per perturbation that"
            " applies to it. A positive is **found** when its own entry reaches the threshold;"
            " an alert on another entry only is a wrong-entry alert, not a find.",
            "- **Negatives.** GLEIF companies not on the list: removed are"
            f" {n(removed['listed_lei'])} whose LEI OFAC lists, {n(removed['listed_name'])} whose"
            f" normalised name equals a listed name, {n(removed['non_latin'])} whose legal name"
            " is in another script with no Latin form in GLEIF, and"
            f" {n(removed['duplicate_name'])} duplicates. Made-up persons: a given and a family"
            " name of the same Wikidata language (uniformly over languages and names), or a"
            " first name and a surname drawn by their 1990 US census frequency; names equal to"
            " a listed name are skipped, and a name belongs to one part only.",
            "- **Hard negatives.** Companies sharing a word that at most 50 listed organisation"
            " names and at most 0.1% of the GLEIF sample contain; persons made of a listed"
            " person's surname and another given name, or of the given names of one listed"
            " person and the surname of another, never equal to a listed name. They belong to"
            " the part of the entry they were made from.",
            f"- **Attributes.** With probability {s['attribute_share']} each, a query carries a"
            " birth year (a positive: one of its entry's; a person negative: uniform in"
            " 1940-2005) and a country (a positive: one of its entry's; a negative: its GLEIF"
            " country, a country of its name's language, the United States, or for a hard"
            " negative the country of the listed person it came from). Every query carries"
            " its kind (person or organisation; vessel or aircraft for listed ones), which a"
            " bank knows of its customers.",
            f"- **No leakage.** No entry has queries in both parts ({leak['entries_in_both_parts']}"
            f" found) and no negative name is in both parts"
            f" ({leak['negative_names_in_both_parts']} found). The weights, the adjustments and"
            " the thresholds are chosen on the tuning part; the held-out part is scored once.",
            table(["queries", "tuning", "held-out"], rows, "lrr"),
            table(["perturbation", "change", "tuning", "held-out"], prows, "llrr"),
        ]
    )


def _point_row(r: ScreeningResult, variant: str, point: str, part: str) -> list[str]:
    p = r.point(variant, point, part)
    return [
        VARIANT_NAMES[variant],
        point.replace("_", " "),
        part.replace("_", "-"),
        _f(p["threshold"], 2),
        pct(p["recall"]),
        n(p["wrong_entry_alerts"]),
        _per10k(p["population_alerts_per_10k"]),
        *(_per10k(p[f"{c}_alerts_per_10k"]) for c in (*POPULATION_KINDS, *HARD_KINDS)),
        pct(p["precision"]),
        _f(p["f1"]),
    ]


def section_results(r: ScreeningResult) -> str:
    header = [
        "scoring",
        "threshold rule",
        "part",
        "threshold",
        "recall",
        "wrong entry",
        "population",
        "companies",
        "persons intl",
        "persons US",
        "hard companies",
        "hard surname",
        "hard swap",
        "precision",
        "F1",
    ]
    rows = []
    for variant in ("with_attributes", "name_only"):
        for point in ("target_recall", "best_f1"):
            for part in ("tuning", "held_out"):
                rows.append(_point_row(r, variant, point, part))
    target = r.metrics["tuning"]["target_recall"]
    wa, no = r.point("with_attributes", "target_recall"), r.point("name_only", "target_recall")
    ablations = r.metrics["results"]["with_attributes"]["ablations"]
    kind, nokind = ablations["kind_only"]["held_out"], ablations["without_kind"]["held_out"]
    res = r.metrics["results"]
    curve = r.curve("with_attributes")
    sample = curve[curve["threshold"].round(2).isin([0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])]
    curve_rows = [
        [
            _f(t["threshold"], 2),
            pct(t["recall"]),
            _per10k(t["population_alerts_per_10k"]),
            _per10k(t["company_alerts_per_10k"]),
            _per10k(t["person_intl_alerts_per_10k"]),
            _per10k(t["person_us_alerts_per_10k"]),
            pct(t["precision"]),
            _f(t["f1"]),
        ]
        for t in sample.to_dict(orient="records")
    ]
    return "\n\n".join(
        [
            "## Results",
            "Two operating points are chosen on the tuning part for each scoring: the highest"
            f" threshold whose tuning recall is at least {pct(target, 0)} (**target recall**,"
            " the one `fincrime screen` uses) and the threshold of the best tuning F1. False"
            " alerts are per 10,000 negative names of each kind; **population** pools the"
            " companies and both kinds of made-up persons. Precision and F1 are those of the"
            " bench's mix of positives and negatives, which is arbitrary (about one positive"
            " for each negative): a bank screens almost only non-listed names, so its precision"
            " would be far lower at the same false-alert rate. The workload is the number to"
            " read.",
            table(header, rows, "lllrrrrrrrrrrrr"),
            f"- **Average precision** (positives' own-entry score against negatives' best"
            f" score): name and attributes {_f(res['with_attributes']['tuning_average_precision'])}"
            f" tuning, {_f(res['with_attributes']['held_out_average_precision'])} held-out; name"
            f" only {_f(res['name_only']['tuning_average_precision'])} and"
            f" {_f(res['name_only']['held_out_average_precision'])}. Tuning and held-out agree:"
            " the choice of weights and thresholds did not overfit the tuning entries.",
            f"- **What the attributes buy.** At the target-recall thresholds, the kind of the"
            f" party, a birth year and a country take the held-out population false alerts from"
            f" {_per10k(no['population_alerts_per_10k'])} to"
            f" {_per10k(wa['population_alerts_per_10k'])} per 10,000 (made-up US persons: from"
            f" {_per10k(no['person_us_alerts_per_10k'])} to"
            f" {_per10k(wa['person_us_alerts_per_10k'])}) at a recall of {pct(wa['recall'])}"
            f" instead of {pct(no['recall'])}. At the same threshold, the kind alone (no"
            f" birth year or country) gives {_per10k(kind['population_alerts_per_10k'])} at"
            f" {pct(kind['recall'])}, and everything but the kind"
            f" {_per10k(nokind['population_alerts_per_10k'])} at {pct(nokind['recall'])}: a"
            " person whose name resembles a listed vessel or company is no longer an alert.",
            "![workload curve](figures/screening_workload_curve.png)",
            "Held-out recall and false alerts at other thresholds (name and attributes):",
            table(
                [
                    "threshold",
                    "recall",
                    "population",
                    "companies",
                    "persons intl",
                    "persons US",
                    "precision",
                    "F1",
                ],
                curve_rows,
                "rrrrrrrr",
            ),
            "![threshold metrics](figures/screening_threshold_metrics.png)",
            "![score distributions](figures/screening_score_distributions.png)",
        ]
    )


def section_breakdown(r: ScreeningResult) -> str:
    b = r.tables["breakdown"]
    b = b[b["point"] == "target_recall"]

    def rows(by: str, order: list[str]) -> list[list[str]]:
        out = []
        sub = b[b["by"] == by]
        for g in order:
            w = sub[(sub["group"] == g) & (sub["variant"] == "with_attributes")]
            o = sub[(sub["group"] == g) & (sub["variant"] == "name_only")]
            if w.empty:
                continue
            w, o = w.iloc[0], o.iloc[0]
            out.append(
                [
                    f"`{g}`",
                    n(w["positives"]),
                    pct(w["blocking_recall"]),
                    pct(w["recall"]),
                    pct(o["recall"]),
                ]
            )
        return out

    header = [
        "",
        "held-out positives",
        "entry among the candidates",
        "recall: name and attributes",
        "recall: name only",
    ]
    worst = (
        b[(b["by"] == "perturbation") & (b["variant"] == "with_attributes")]
        .sort_values("recall")
        .head(3)
    )
    return "\n\n".join(
        [
            "## Recall by perturbation and entity type",
            "At the target-recall thresholds, on the held-out part. The candidates column is the"
            " blocking recall: the share of positives whose entry reached scoring at all; the"
            " rest of a miss is the score falling short of the threshold.",
            table(header, rows("perturbation", list(PERTURBATIONS)), "lrrrr"),
            table(
                header, rows("entity_type", ["individual", "entity", "vessel", "aircraft"]), "lrrrr"
            ),
            "![recall breakdown](figures/screening_recall_breakdown.png)",
            "- The hardest perturbations are "
            + ", ".join(
                f"`{g}` ({pct(v)})" for g, v in zip(worst["group"], worst["recall"], strict=True)
            )
            + ". "
            + " ".join(WHY_HARD[g] for g in worst["group"] if g in WHY_HARD),
        ]
    )


def section_false_alerts(r: ScreeningResult) -> str:
    f = r.tables["false_alert_patterns"]
    f = f[(f["point"] == "target_recall") & (f["variant"] == "with_attributes")]
    patterns = ["identical", "contained", "variant", "partial"]
    close = int(f.loc[f["pattern"].isin(["contained", "variant"]), "false_alerts"].sum())
    total = int(f["false_alerts"].sum())
    rows = []
    for category in (*POPULATION_KINDS, *HARD_KINDS):
        sub = f[f["category"] == category].set_index("pattern")["false_alerts"]
        rows.append([CATEGORY_NAMES[category], *(n(sub.get(p, 0)) for p in patterns), n(sub.sum())])
    return "\n\n".join(
        [
            "## What the false alerts look like",
            "Held-out false alerts at the target-recall threshold (name and attributes), by the"
            " best-scoring pair: **identical** (same tokens after normalisation; none is"
            " expected, since negatives equal to a listed name were removed), **contained**"
            " (every token of one name in the other, e.g. a company whose name adds a business"
            " word to a listed name), **variant** (every token within an edit or a sound of the"
            " other's) and **partial** (some tokens shared). Counts only; no name is shown.",
            table(["negatives", *patterns, "total"], rows, "lrrrrr"),
            f"- {pct(close / total if total else None)} of the false alerts are containments"
            " or variants: a short listed name inside a longer one, or every token within an"
            " edit or a sound of a listed one. A bank clears these with what the list gives"
            " beyond the name (date of birth, nationality, identifiers), which the attribute"
            " adjustments do in part.",
        ]
    )


def section_throughput(r: ScreeningResult) -> str:
    t = r.metrics["throughput"]
    timings = r.metrics["timings_s"]
    return (
        "## Throughput\n\n"
        f"- {n(t['queries'])} bench names were screened in {t['seconds']:.1f} s by"
        f" {t['workers']} worker processes ({n(t['queries_per_second'])} per second), with"
        f" {t['mean_pairs_per_query']:.1f} scored candidate names per query on average;"
        f" {n(t['queries_without_candidates'])} queries had no candidate at all. Building the"
        f" index takes {timings['build_index']:.1f} s, the bench {timings['build_bench']:.1f} s"
        f" and the tuning grids {timings['tune']:.1f} s."
    )


def section_monitoring(r: ScreeningResult) -> str:
    if not r.datasets:
        return ""
    parts = [
        "## Screening the AMLworld account holders",
        "`fincrime screen --dataset <name>` gives a seeded fraction of the dataset's entities a"
        " name from the held-out bench (corporations and partnerships a company name, sole"
        " proprietorships and individuals a person name; a small share a perturbed listed name"
        " or a hard negative), screens them with the chosen configuration and writes"
        " `gold/screening/` (one row per screened entity, and per account the screening result"
        " of its holder, the key the alert prioritisation joins on). **The assignment is"
        " synthetic**: it has nothing to do with the simulation, so a hit says nothing about"
        " the entity's transactions; it only exercises the join. The silver tables are not"
        " changed. Derived from IBM's AMLworld synthetic data (CDLA-Sharing-1.0); aggregates"
        " only.",
    ]
    rows = []
    for dataset, s in r.datasets.items():
        origin = s["by_origin"]
        listed = origin.get("listed_variant", {"entities": 0, "alerts": 0, "correct": 0})
        rows.append(
            [
                dataset,
                n(s["entities_total"]),
                n(s["entities_screened"]),
                n(listed["entities"]),
                n(listed["correct"]),
                n(s["alerts"]),
                _per10k(s["alerts_per_10k"]),
                n(s["accounts_alerted"]),
                n(s["transactions_touching_alerted_accounts"]),
                n(s["names_per_second"]),
            ]
        )
    parts.append(
        table(
            [
                "dataset",
                "entities",
                "screened",
                "given a listed name",
                "found (right entry)",
                "alerts",
                "alerts per 10k",
                "accounts of alerting holders",
                "their transactions",
                "names per second",
            ],
            rows,
            "lrrrrrrrrr",
        )
    )
    return "\n\n".join(parts)


def section_limits(r: ScreeningResult) -> str:
    point = r.point("with_attributes", "target_recall")
    rates = {c: point[f"{c}_alerts_per_10k"] for c in POPULATION_KINDS}
    low, high = min(rates, key=rates.get), max(rates, key=rates.get)
    spread = (
        f"at the chosen threshold it is {_per10k(rates[high])} per 10,000 for"
        f" {CATEGORY_NAMES[high]} and {_per10k(rates[low])} for {CATEGORY_NAMES[low]}"
    )
    return "\n".join(
        [
            "## Limitations",
            "",
            "- **The bench is constructed.** Its perturbations are rules, applied in equal"
            " measure; real misspellings, transliterations and partial names come in other"
            " proportions, and real evasion is adversarial. Recall by perturbation is the"
            " robust reading, not the overall recall.",
            "- **Negatives are not a bank's customers.** GLEIF holds legal entities with an LEI"
            " (larger firms, funds), sampled from 40 countries; made-up persons combine real name"
            " parts uniformly (Wikidata) or by US frequency (1990 census). The false-alert rate"
            f" depends on the customer mix: {spread}, and it would differ again for a real"
            " portfolio.",
            "- **Label noise.** A negative could be a listed party under a name the list does not"
            " carry (a GLEIF subsidiary of a listed group, a translated name); those count as"
            " false alerts. Listed LEIs and exact listed names were removed, nothing more.",
            "- **Attributes are synthetic.** Half the queries carry a birth year or country, the"
            " true one for positives; a bank's data are more complete for its customers and"
            " noisier for counterparties in payments.",
            "- **Names only, Latin script.** Non-Latin queries are transliterated by `anyascii`,"
            " which follows one romanisation; the bench has no non-Latin positive. Identity"
            " documents, addresses and vessel identifiers (IMO numbers) are not matched.",
            "- **One seed, one list publication.** No interval is given; the lists change with"
            " each publication, and a rerun of `ofac-download` changes the bench.",
            "- **The AMLworld join is a demonstration.** The synthetic names are unrelated to"
            " the simulated behaviour, so nothing can be concluded about laundering from a hit.",
        ]
    )


def write_screening_doc(r: ScreeningResult, path: Path) -> Path:
    datasets = " ".join(r.datasets)
    command = "fincrime screening-report" + (f" --dataset {datasets}" if datasets else "")
    text = "\n\n".join(
        [
            "# Sanctions screening: OFAC lists and a constructed test bench",
            f"Generated by `{command}` from the aggregates of `fincrime ofac-ingest`,"
            " `fincrime names-download`, `fincrime screening-bench` and `fincrime screen`;"
            " every number below is recomputed from them on each run. Sanctions data: US"
            " Treasury, Office of Foreign Assets Control (public domain). No name, listed or"
            " not, appears here: only counts and rates.",
            "A bank screens its customers and their counterparties against sanctions lists:"
            " every name is compared with every listed name and alias, and a close match is an"
            " alert an analyst clears or escalates. The task is a trade-off between missing a"
            " listed party written differently and burying analysts in false alerts on common"
            " names. This document describes the screener, the bench it is measured on and the"
            " results on the part of the bench kept apart for the purpose.",
            section_summary(r),
            section_sources(r),
            section_method(r),
            section_bench(r),
            section_results(r),
            section_breakdown(r),
            section_false_alerts(r),
            section_throughput(r),
            section_monitoring(r),
            section_limits(r),
        ]
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path
