# financial-crime-monitoring

An anti-money-laundering (AML) transaction monitoring system built on IBM's AMLworld synthetic
transactions: out of millions of transfers, which ones should a compliance analyst review? The
system is designed to combine typology rules, a supervised model with graph features, sanctions
screening and alert prioritisation, in batch with Spark and in streaming with Kafka.

The repository currently contains its data layer, its analysis and its first two detectors: a
reproducible download of the AMLworld files, an ingestion with PySpark into typed Parquet
tables, data quality checks, a profile of volumes, typologies and graph structure, the
evaluation design every detector is scored with, a declarative rules engine that is the
baseline, a supervised LightGBM model on features that use only the past (tracked in MLflow),
and a Prefect flow that runs them. The findings are in **[docs/eda.md](docs/eda.md)**, the
rules and their results in **[docs/rules.md](docs/rules.md)** and the model, its leakage
checks and its comparison with the rules and the published benchmark in
**[docs/model.md](docs/model.md)**.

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
# the model: features without leakage, then LightGBM (search, test once, MLflow)
docker compose run --rm spark fincrime features --dataset HI-Small
docker compose run --rm spark fincrime train --dataset HI-Small
# or all of them as one Prefect flow (--profile adds profile and splits, --rules the rules,
# --train the features and the model)
docker compose run --rm spark fincrime pipeline --dataset HI-Small --profile --rules --train
# charts and docs/eda.md, docs/rules.md, docs/model.md from the gold aggregates (no Spark)
docker compose run --rm spark fincrime report --dataset HI-Small HI-Medium
docker compose run --rm spark fincrime rules-report --dataset HI-Small HI-Medium
docker compose run --rm spark fincrime model-report --dataset HI-Small HI-Medium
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

## Supervised model

- `fincrime features --dataset <name>` writes `gold/features/`: one row per transaction with
  its own fields, its sender's and receiver's history over windows of 1 hour to 7 days, the
  pair's earlier transfers, short cycles and scatter-gather paths, graph metrics of daily
  snapshot graphs (igraph), the rules engine's candidates and the high-degree segment. Every
  feature uses only rows strictly before the transaction (rows of the same minute do not see
  each other), and no label is read; a test rebuilds the features after changing every row past
  a cut-off and checks that nothing before it moves.
- `fincrime train --dataset <name>` trains LightGBM on train (every laundering row, a quarter of
  the others), searches its hyperparameters with Optuna on validation average precision, fixes
  every threshold on validation, trains two ablations (without the graph and pattern features,
  without the rule features) and a shuffled-label control, and only then scores test and the
  tail, once. It writes `gold/model/<run>/` (metrics, scores, SHAP values of the test alerts),
  the model files to `data/models/<dataset>/` and the run to MLflow (`data/mlruns`; browse it
  with `uv run mlflow ui --backend-store-uri sqlite:///data/mlruns/mlflow.db`).
- **Resuming.** The search is stored in `data/models/<dataset>/search/optuna.db` and every
  fitted model is saved as soon as it exists: if a run is interrupted, the same command carries
  on from the last finished trial. `--search-timeout-min` bounds one invocation; `--start-from
  HI-Small` tries another dataset's chosen hyperparameters first (with `--trials 1`, it reuses
  them without a search).
- `fincrime model-report --dataset HI-Small HI-Medium` renders `docs/figures/model_*.png` and
  [docs/model.md](docs/model.md).

At the threshold chosen on validation, the model's test F1 is 0.602 on HI-Small and 0.658 on
HI-Medium (the paper's GFP+XGBoost reports 0.632 and 0.657 under a different protocol), and
flagging about as many test transactions as the rules do it finds 73% and 64% of the laundering
transactions where the rules find 11.5% and 9.9%. Details, ablations and the leakage checks
are in [docs/model.md](docs/model.md).

On the same workstation, `features` takes about 6 min on HI-Small and 31 min on HI-Medium. On
HI-Medium it needs fewer concurrent tasks and a larger heap
(`docker compose run --rm -e FINCRIME_SPARK_MASTER='local[8]' -e FINCRIME_DRIVER_MEMORY=9g spark
fincrime features --dataset HI-Medium`): with 24 tasks on an 8 GB heap, the cycle candidates over
all four splits run out of heap.
`train` on HI-Small spends about 64 min in its 20 trials and 21 min on the ablations, the
control, scoring and SHAP. HI-Medium was trained with HI-Small's hyperparameters, without a
search (`--start-from HI-Small --trials 1 --validation-negative-rate 0.25`), in 66 min with a
peak of about 14 GB, close to the limit of a 16 GB Docker VM.

## Repository layout

```text
src/fincrime/
  cli.py          command-line entry point (download | ingest | check | profile | splits |
                  report | rules | rules-eval | rules-report | features | train |
                  model-report | pipeline)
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
  history.py      account history over sliding windows by binary search (numpy)
  graph_features.py  snapshot-graph metrics of accounts (igraph)
  features.py     the Spark feature job: own, history, pair, pattern, graph, rule and segment
                  features, each from rows strictly before the transaction
  metrics.py      PR-AUC, ROC-AUC, best-F1 and budget thresholds, precision@k (numpy)
  model.py        LightGBM: sampling, Optuna search, operating points, ablations, test once,
                  units, SHAP, MLflow
  model_report.py, model_writeup.py  model charts and docs/model.md from the aggregates
  flow.py         Prefect flow: download, ingest, check, then optionally profile and splits,
                  the rules with their evaluation, and the features and the model
  spark.py        SparkSession settings
config/           scenarios.yaml, the rule scenarios and their thresholds
tests/            unit tests on made-up rows (local SparkSession, mocked HTTP)
docs/             eda.md, rules.md, model.md and their figures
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
