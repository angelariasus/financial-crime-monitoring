# financial-crime-monitoring

An anti-money-laundering (AML) transaction monitoring system built on IBM's AMLworld synthetic
transactions: out of millions of transfers, which ones should a compliance analyst review? The
system is designed to combine typology rules, a supervised model with graph features, sanctions
screening and alert prioritisation, in batch with Spark and in streaming with Kafka.

The repository currently contains its data layer and its analysis: a reproducible download of
the AMLworld files, an ingestion with PySpark into typed Parquet tables, data quality checks, a
profile of volumes, typologies and graph structure, the evaluation design every detector is
scored with, a declarative rules engine that is the baseline for later models, and a Prefect
flow that runs them. The findings are in **[docs/eda.md](docs/eda.md)** and the rules and their
results in **[docs/rules.md](docs/rules.md)**.

## Data and licence

The data are IBM's **AMLworld** datasets, published on Kaggle as
[IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
and described in:

> Erik Altman, Jovan Blanuša, Luc von Niederhäusern, Béni Egressy, Andreea Anghel and Kubilay
> Atasu. *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.* NeurIPS
> 2023, Datasets and Benchmarks track. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424).

- **The data are synthetic.** IBM generated them with a multi-agent simulation of individuals,
  companies and banks, in which some agents launder money through known typologies (fan-out,
  cycles, scatter-gather and others). No real person, account or bank appears in them; names are
  placeholders such as "Corporation #…". Labelled real laundering data are not publicly
  available, and AMLworld is the standard public benchmark for this problem.
- **Licence.** The datasets are released by IBM under the
  [Community Data License Agreement – Sharing, version 1.0](https://cdla.dev/sharing-1-0/)
  (CDLA-Sharing-1.0).
- **The data are not redistributed.** This repository contains no raw or transformed records;
  `data/` is git-ignored and `fincrime download` fetches the files from Kaggle. The tests use
  made-up rows in the same format.

The code is under the [MIT licence](LICENSE).

## Quick start

Requires Docker with Compose. Spark runs in the `spark` service (Spark 4.3, Java 21, Python
3.12, the package installed); the repository is mounted into it, so code changes need no
rebuild.

```sh
docker compose build spark
docker compose run --rm spark fincrime download --dataset HI-Small   # 0.5 GB from Kaggle
docker compose run --rm spark fincrime ingest --dataset HI-Small
docker compose run --rm spark fincrime check --dataset HI-Small
docker compose run --rm spark fincrime profile --dataset HI-Small
docker compose run --rm spark fincrime splits --dataset HI-Small
# the rules: alerts, then tuning on validation and scoring on test
docker compose run --rm spark fincrime rules --dataset HI-Small
docker compose run --rm spark fincrime rules-eval --dataset HI-Small
# or all of them as one Prefect flow (--profile adds profile and splits, --rules the rules)
docker compose run --rm spark fincrime pipeline --dataset HI-Small --profile --rules
# charts and docs/eda.md from the gold aggregates (no Spark needed)
docker compose run --rm spark fincrime report --dataset HI-Small HI-Medium
```

Datasets: `HI-Small`, `LI-Small`, `HI-Medium`, `LI-Medium`, `HI-Large`, `LI-Large` (HI and LI
for a higher and a lower share of laundering). On one workstation (24 cores, 8 GB heap),
HI-Small (5.1 M transactions) is ingested in about 35 s, checked in about 30 s, profiled in
about 75 s and split in about 15 s; HI-Medium (31.9 M) takes 2.5 to 4.5 min, 1.5 to 2.7 min,
3.3 min and 25 s, and the whole `pipeline --profile` about 8 min. The report takes seconds.

- **Memory.** `FINCRIME_DRIVER_MEMORY` (default `8g`) sets Spark's heap; in local mode the driver
  also runs the executors.
- **Spark UI.** `docker compose run` does not publish ports unless asked: add `--service-ports`
  to see the UI on <http://localhost:4040> while a job runs (`FINCRIME_SPARK_UI_PORT` changes
  the host port).
- **Data location.** Raw files and the lake go to `./data`; set `FINCRIME_HOST_DATA_DIR` to keep
  them elsewhere.
- **Linux hosts.** Set `FINCRIME_UID=$(id -u) FINCRIME_GID=$(id -g)` so that the container can
  write to `data/` as you.
- **Without Docker.** `uv sync` and `uv run fincrime download --dataset HI-Small` work on any
  machine; the Spark commands need Java 17 or 21 on Linux or macOS.

## What the ingestion produces

`fincrime download` writes `data/raw/<dataset>/` and a `manifest.json` with each file's size,
SHA-256 and MD5. Downloads resume after an interruption, are checked against the MD5 reported by
the storage service, and only take their final name once complete; files already complete are
skipped.

`fincrime ingest` reads the raw files with explicit schemas and writes Parquet under
`data/lake/<dataset>/`: `bronze/` holds the records as published (every field as text) and
`silver/` the typed tables. Every run overwrites the previous output.

| Silver table | One row per | Key |
| --- | --- | --- |
| `transactions` | transfer, partitioned by `transaction_date` | `transaction_id` |
| `accounts` | account | `bank_id`, `account` |
| `banks` | bank, with the country its placeholder name gives | `bank_id` |
| `entities` | account holder, with its type (corporation, partnership, …) | `entity_id` |
| `laundering_patterns` | transaction listed in a laundering attempt | `attempt_id`, `position` |
| `pattern_transactions` | transaction of an attempt, with its typology | `transaction_id`, `attempt_id` |

Keys, and why:

- **`transaction_id`.** The raw file has no identifier. The id is a SHA-256 of the transfer's
  published fields plus an occurrence number for rows that repeat exactly, so it does not depend
  on file order or partitioning and is the same on every run. The patterns file's rows get ids
  by the same rule, which is how attempts are mapped to transactions.
- **`bank_id`.** The transactions file writes bank ids zero-padded, to varying widths; the
  accounts file does not pad them. Read as integers, they match.
- **`(bank_id, account)`.** Account numbers are only unique within a bank: a few exist at more
  than one bank.

## Data quality checks

`fincrime check` writes `data/lake/<dataset>/quality/report.json` and exits with status 1 if a
**hard** check fails: row counts raw = bronze = silver, no nulls (a null means a value was missing
or did not parse), positive amounts, unique keys, every transaction's sender and receiver in
the accounts file, every pattern row matched to a transaction, and pattern transactions
labelled as laundering. **Informational** checks report without failing: laundering prevalence
against the published rate, transactions beyond the documented period, exact duplicate rows,
laundering outside any listed attempt, account numbers shared across banks, and idle accounts.

## Profile and evaluation design

`fincrime profile` writes aggregate tables to `data/lake/<dataset>/gold/profile/` (Parquet) and
a `summary.json`: volume and prevalence by day, payment format, currency, currency pair, amount
band and bank country; self-transfers; one row per laundering attempt and per typology;
laundering in no listed attempt against the rest; and the account graph (degrees, weakly
connected components, entities that hold many accounts). Amounts are compared in US dollars, at
daily rates implied by the cross-currency transfers themselves (see `fincrime/fx.py`). Accounts
are graph nodes under one key, `bank_id:account` (`transforms.account_key`).

`fincrime splits` writes `data/lake/<dataset>/gold/splits.json`, the evaluation design that every
detector imports from `fincrime.splits`:

- a temporal 60/20/20 split by transaction count, as in the AMLworld paper, at cut-offs
  computed from the data (`--boundary day` cuts at midnights instead, as IBM's reference code
  does);
- the rows after the documented period, a few thousand rows that are mostly laundering, are a
  separate `tail` set by default (`--tail test` keeps them in test, `--tail drop` drops them);
  normal activity has stopped there, and in test they would raise HI-Medium's prevalence from
  10.3 to 16.7 laundering transactions per 10,000. The file quantifies all three choices;
- labels for three units: transaction, account (any laundering sent or received in the split)
  and attempt (detected if one of its transactions is flagged), with each split's prevalence and
  typology mix.

`fincrime report --dataset ...` renders the charts in `docs/figures/` and writes
[docs/eda.md](docs/eda.md) from those aggregates. The figures are aggregate statistics derived
from AMLworld (CDLA-Sharing-1.0); no record of the data is in the repository.

## Rules baseline

The scenarios are data, in [config/scenarios.yaml](config/scenarios.yaml): structuring,
rapid pass-through, fan-in, fan-out, cycles, round amounts, high-risk payment format and
corridor, a sudden rise in activity, currency change inside an account, and large transfers of
high-degree accounts. Each names its typologies, unit (account or transaction), lookback,
thresholds, severity and the parameter to tune; changing a threshold needs no code change.

- `fincrime rules --dataset <name> [--split validation test tail] [--thresholds config|tuned]`
  runs them in Spark without reading any label and writes `gold/alerts/` (one row per alert,
  with its window, metrics and the transactions that caused it) and `gold/rules/candidates/`
  (every candidate down to the most permissive tuning value: the below-the-line population).
- `fincrime rules-eval --dataset <name>` chooses every scenario's threshold on the validation
  split under one shared alert budget, scores validation, test and the tail at the transaction,
  account and attempt units, by typology, and writes `gold/rules/eval/` and
  `gold/rules/evaluation.json`.
- `fincrime rules-report --dataset HI-Small HI-Medium` renders `docs/figures/rules_*.png` and
  [docs/rules.md](docs/rules.md) from those aggregates.

On the same workstation, `rules` takes about 2.5 min on HI-Small and 8 min on HI-Medium,
`rules-eval` 40 s and 2 min.

## Repository layout

```text
src/fincrime/
  cli.py          command-line entry point (download | ingest | check | profile | splits |
                  report | rules | rules-eval | rules-report | pipeline)
  datasets.py     dataset names, published facts and on-disk layout
  download.py     resumable, verified download from Kaggle
  schemas.py      raw headers and schemas
  patterns.py     parser for *_Patterns.txt
  transforms.py   bronze to silver: typing, keys (account_key), transaction ids
  ingest.py       the Spark ingestion job
  checks.py       data quality checks and report
  fx.py           US-dollar rates implied by cross-currency transfers
  graph.py        account graph: degrees, weakly connected components
  profiling.py    the Spark profile job: aggregate tables and summary
  splits.py       temporal split, tail policy, evaluation units
  report.py       charts from the gold aggregates
  writeup.py      docs/eda.md from the gold aggregates
  scenarios.py    schema and validation of the scenarios file
  rules.py        the Spark rules engine: scenario types, alerts, candidates
  rules_eval.py   rule metrics by unit and typology, threshold allocation on validation
  rules_report.py rules charts and docs/rules.md from the gold aggregates
  flow.py         Prefect flow: download, ingest, check, then optionally profile and splits,
                  and the rules with their evaluation
  spark.py        SparkSession settings
config/           scenarios.yaml, the rule scenarios and their thresholds
tests/            unit tests on made-up rows (local SparkSession, mocked HTTP)
docs/             eda.md, rules.md and their figures
docker/spark/     the Spark image
docker-compose.yml
```

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check .
docker compose run --rm spark pytest        # or natively, with Java: uv run pytest
uv run pre-commit install                   # optional git hooks
```
