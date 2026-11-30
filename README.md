# financial-crime-monitoring

An anti-money-laundering (AML) transaction monitoring system built on IBM's AMLworld synthetic
transactions: out of millions of transfers, which ones should a compliance analyst review? The
system is designed to combine typology rules, a supervised model with graph features, sanctions
screening and alert prioritisation, in batch with Spark and in streaming with Kafka.

The repository contains its data layer, its analysis, its detectors, sanctions screening and
the alert prioritisation that combines them: a reproducible download of the AMLworld files, an ingestion with PySpark
into typed Parquet tables, data quality checks, a profile of volumes, typologies and graph
structure, the evaluation design every detector is scored with, a declarative rules engine
that is the baseline, a supervised LightGBM model on features that use only the past (tracked
in MLflow), a graph neural network challenger on the GPU, name screening against the US
Treasury's OFAC sanctions lists, alert cases ranked into a daily queue under analyst
capacity, the same monitoring scored online from a Kafka topic, an investigation graph in
Neo4j with a FastAPI service and a Streamlit investigator desk over it, and Prefect flows
that run them. The findings are in **[docs/eda.md](docs/eda.md)**, the rules and their results in
**[docs/rules.md](docs/rules.md)**, the model, its leakage checks and its comparison with the
rules and the published benchmark in **[docs/model.md](docs/model.md)**, the GNN against the
LightGBM champion in **[docs/gnn.md](docs/gnn.md)**, the screener and its test bench in
**[docs/screening.md](docs/screening.md)**, the case queue, laundering found per analyst
hour and the reason codes in **[docs/prioritisation.md](docs/prioritisation.md)**, and the
streaming scorer, its parity with batch, latency and throughput in
**[docs/streaming.md](docs/streaming.md)**. An independent validation challenges all of them in
**[docs/validation.md](docs/validation.md)**, with a findings register
([docs/validation_findings.yaml](docs/validation_findings.yaml)) and model cards
([docs/model_cards/](docs/model_cards/)). The graph, its investigation queries, the service and
the desk are in **[docs/investigation.md](docs/investigation.md)**.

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
- **The data are not redistributed**, with one exception. This repository contains no raw or
  transformed records except the investigator desk's bundle, [app/bundle/](app/bundle/): a
  handful of example cases and the few dozen transfers that explain them, with every
  identifier replaced by a pseudonym, published under CDLA-Sharing-1.0 with a
  [NOTICE](app/bundle/NOTICE) that names IBM as the source and lists the modifications.
  `data/` is git-ignored and `fincrime download` fetches the files from Kaggle. The tests use
  made-up rows in the same format.

Sanctions screening uses other open data, never committed either (see
[Sanctions screening](#sanctions-screening)): the OFAC lists (US Treasury, public domain),
GLEIF LEI records (CC0), Wikidata name items (CC0) and the 1990 US census name files (public
domain).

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

## Graph neural network challenger

A graph neural network reads only the transaction graph and is the challenger of the LightGBM
champion, on the same splits, units and operating points
(**[docs/gnn.md](docs/gnn.md)**). It runs in its own image, `gnn` (PyTorch with CUDA, PyTorch
Geometric, no Spark), on an NVIDIA GPU through the NVIDIA container runtime; the Spark image
is unchanged.

```sh
docker compose build gnn
docker compose run --rm gnn fincrime gnn-check            # PyTorch, CUDA, the GPU, a CUDA op
docker compose run --rm gnn fincrime gnn-train --dataset HI-Small --run-name pna-20261125
docker compose run --rm gnn fincrime gnn-stack --dataset HI-Small --run pna-20261125
docker compose run --rm gnn fincrime gnn-report --dataset HI-Small HI-Medium
# or training and stacking as one Prefect flow
docker compose run --rm gnn fincrime gnn-pipeline --dataset HI-Small
```

- `fincrime gnn-train` builds the graph from silver (one edge per transaction, accounts as
  nodes; cached under `data/models/<dataset>/gnn/`), and trains a two-layer PNA with edge
  updates, reverse message passing, ego IDs and port numbers on the train split's labels. A
  transaction's neighbourhood holds only transactions **strictly before** its minute (within
  a 7-day window, the most recent 20 outgoing and 20 incoming per node, then 10 and 10): tests
  change every row after a cut-off and check that no earlier score moves. Training stops early
  on validation, every threshold is fixed on validation, then test and the tail are scored
  once. It writes `gold/gnn/<run>/` (metrics, scores), the checkpoints and the run to MLflow.
- `fincrime gnn-stack` gives LightGBM the GNN's score as one more feature, out of fold: one
  GNN per half of train scores the other half, validation and test get the mean of both.
- **Resuming.** The model, the optimiser and the history are saved after every epoch and the
  scores of each split as soon as they exist: the same command, run again, carries on. A long
  run can be started detached (`docker compose run -d --name aml-gnn gnn fincrime gnn-train
  ...`) and followed with `docker logs -f aml-gnn`.
- `fincrime gnn-report` renders `docs/figures/gnn_*.png` and [docs/gnn.md](docs/gnn.md); it
  needs neither Spark nor PyTorch.

The GNN alone does not beat the champion: its test PR-AUC is 0.420 on HI-Small and 0.535 on
HI-Medium, against LightGBM's 0.555 and 0.611 (validation 0.590 and 0.626 against 0.594 and
0.637), and its scores drift more from validation to test. Stacked into LightGBM out of fold,
its score raises HI-Small's validation PR-AUC from 0.594 to 0.632 and test from 0.555 to
0.575 (test F1 0.620 against 0.602), but lowers HI-Medium's (0.622 and 0.584 against 0.637
and 0.611). So the LightGBM champion stays in production; the decision, the comparison with
the published GNNs and the limits are in [docs/gnn.md](docs/gnn.md).

On the same workstation (RTX 5060 Laptop GPU, 8 GB), `gnn-train` takes about 25 min on
HI-Small (21 epochs of about 66 s, 2.6 GB of GPU memory) and about 70 min on HI-Medium (21
epochs of about 200 s with a tenth of the licit train transactions per epoch:
`--negative-rate 0.1 --validation-negative-rate 0.1`; about 9.5 GB of host memory). Scoring
runs at about 26,000 transactions per second. Building the HI-Medium graph the first time
peaks at about 8 GB and takes 80 s; it is cached after that. `gnn-stack` takes about 40 min
on HI-Small (two fold GNNs, then LightGBM with the champion's hyperparameters) and about
2 h on HI-Medium, at a peak of about 12 GB.

## Sanctions screening

A bank screens its customers and counterparties against sanctions lists. The screener compares
names with the primary names and strong aliases of OFAC's SDN and consolidated lists
(**[docs/screening.md](docs/screening.md)**); none of it needs Spark.

```sh
docker compose run --rm spark fincrime ofac-download        # the lists, with their checksums
docker compose run --rm spark fincrime ofac-ingest          # bronze, silver, XML/CSV reconciled
docker compose run --rm spark fincrime names-download       # negatives: GLEIF, Wikidata, census
docker compose run --rm spark fincrime screening-bench      # build, tune, score held-out once
docker compose run --rm spark fincrime screen --dataset HI-Small   # and HI-Medium
docker compose run --rm spark fincrime screen --names names.csv --output hits.csv
docker compose run --rm spark fincrime screening-report --dataset HI-Small HI-Medium
# or the first five as one Prefect flow
docker compose run --rm spark fincrime screening-pipeline --dataset HI-Small
```

- `fincrime ofac-download` writes `data/raw/ofac/` (`SDN.XML`, `CONSOLIDATED.XML` and the CSV
  exports) and a `manifest.json` with each file's size, SHA-256, publication id and each list's
  publication date. `fincrime ofac-ingest` writes `data/lake/ofac/bronze/` (every record as
  published, as text), `silver/entries` and `silver/names` (one row per entry and per name,
  from the XML, which alone gives given names and surnames apart and alias quality) and
  `quality.json`, which reconciles the XML with the CSV exports (no header, `-0-` for empty
  fields).
- **Matching.** Names are normalised (Unicode NFKD, transliteration of other scripts with
  `anyascii`, case, punctuation, honorifics, legal forms), blocked by tokens, one-edit
  deletion keys, Double Metaphone codes and transliteration skeletons, then scored by rapidfuzz
  similarities and rarity-weighted token agreement; the kind of party, a birth year and a
  country adjust the score when the query has them. Weak aliases are not screened, as OFAC
  does not expect them to be.
- **The bench is constructed, with a fixed seed.** AMLworld's names are placeholders, so
  `fincrime screening-bench` perturbs listed names in labelled ways (typos, reordering,
  initials, transliteration, legal forms, missing and extra words) and takes real names of
  unlisted parties as negatives: companies from GLEIF, made-up persons from Wikidata name items
  and census name frequencies, and hard negatives close to listed names. The entries are split
  into a tuning and a held-out part; weights, adjustments and thresholds are chosen on the
  first and the second is scored once. Outputs: `data/lake/screening/bench/` (the queries,
  synthetic names included) and `eval/` (aggregates and the chosen `config.json`). The bench's
  screened pairs are kept: rerunning the same bench retunes without screening again
  (`--rescreen` forces it).
- `fincrime screen --dataset <name>` gives a seeded fifth of the dataset's entities a synthetic
  name from the held-out bench and writes `gold/screening/` (`entities.parquet`,
  `accounts.parquet`, `summary.json`), the table the alert prioritisation will join; the
  assignment is synthetic and the silver tables are untouched.

On the held-out bench, at the threshold chosen on the tuning part, the screener finds 95.6% of
the perturbed listed names with 102 false alerts per 10,000 population names (95.4% and 379 on
the name alone). On the same workstation, `ofac-download` takes about 20 s, `ofac-ingest` 10 s,
`names-download` about 5 min the first time (the APIs are paced; pages on disk are reused) and
`screening-bench` about 6 min: 126,235 names screened in 30 s by 16 processes (4,168 per
second), the rest building the bench and running the tuning grids. One process screens 20,000
names in 33 s (about 600 per second); `--workers` sets the number of processes (default: the
cores, up to 16). `screen --dataset HI-Small` takes about 30 s and
`screen --dataset HI-Medium` (133,627 entities screened) about 50 s.

## Alert prioritisation

The detectors raise far more alerts than analysts can review. The last layer turns them into
cases, ranks the cases with one combined score and fills each day's queue up to the analysts'
capacity (**[docs/prioritisation.md](docs/prioritisation.md)**). Its settings, including the
capacity and the minutes a case takes (assumptions, not data), are in
[config/prioritisation.yaml](config/prioritisation.yaml).

```sh
docker compose run --rm spark fincrime cases --dataset HI-Small       # Spark
docker compose run --rm spark fincrime prioritise --dataset HI-Small  # no Spark
docker compose run --rm spark fincrime prioritisation-report --dataset HI-Small HI-Medium
# or both as steps of the Prefect flow, after the rules and the model
docker compose run --rm spark fincrime pipeline --dataset HI-Small --skip-download --prioritise
```

- `fincrime cases --dataset <name>` writes `gold/cases/`: one case per account and review day
  (the rules engine's daily batch), opened by a rule alert, a transaction the LightGBM
  champion scores at or above a validation threshold, or a screening hit on the holder, with
  every signal known at the review time (rule strengths, model scores, the GNN's scores, the
  day's activity, the screening result). High-degree accounts are never case subjects. The
  labels (does the case hold laundering, which laundering transfers and attempts it holds)
  are written apart, in `gold/cases/labels/`.
- `fincrime prioritise --dataset <name>` fits a logistic combination of the case signals on
  the validation split only, scores test and the tail once, and compares strategies (random
  order, rules only, model only, combined, combined with screening, and a GNN ablation) at
  every capacity: precision, laundering transactions, dollars, accounts and attempts reached,
  analyst hours and laundering found per hour, by typology. It writes
  `gold/prioritisation/<run>/`: `queue/<split>.parquet` (every case of the queue with its
  rank, scores, capacity flag and reason codes: the combiner's terms, the rules that fired,
  SHAP contributions of its top transactions, the screening hit) and `metrics.json`. A rerun
  reuses the SHAP values already computed.
- `fincrime prioritisation-report` renders `docs/figures/prioritisation_*.png` and
  [docs/prioritisation.md](docs/prioritisation.md).

At 100 cases a day (about 6 to 8 analysts at the assumed minutes per case), the combined
queue reaches 23.1% of HI-Small's test laundering transactions and 45.4% of its attempts
(5.7% and 11.8% of HI-Medium's, whose test split opens about five times as many cases a
day), about 3 laundering transactions per analyst hour; the rules alone reach 14.9% (3.7%),
the model alone 23.7% (5.9%) and a random order 0.5% (0.1%). The champion's score carries the
ranking; the other signals move it by a few points either way. Details, the workload curves
and the limits are in [docs/prioritisation.md](docs/prioritisation.md).

On the same workstation, `cases` takes about 3.5 min on HI-Small and 9 min on HI-Medium (run
with `-e FINCRIME_SPARK_MASTER='local[8]' -e FINCRIME_DRIVER_MEMORY=9g`, as `features` is),
and `prioritise` about 4 min on HI-Small and 10 min on HI-Medium, most of it computing SHAP
values for the reason codes (a rerun takes about 1 and 4 min).

## Streaming scoring

The same monitoring runs online (**[docs/streaming.md](docs/streaming.md)**): transfers are
replayed onto a Kafka topic in event-time order, a stateful consumer keeps the champion's
features of every account up to date one transfer at a time, scores each transfer with the
LightGBM champion, applies the transaction rules and publishes alerts to another topic. The
broker (`apache/kafka:4.4.0`, KRaft, one node) and the producer and scorer image
(`docker/stream`, Python without Spark) are under the compose profile `streaming`; the other
services are unchanged.

```sh
docker compose build stream
docker compose --profile streaming up -d kafka     # host port $FINCRIME_KAFKA_PORT (9094)
docker compose run --rm spark fincrime stream-prepare --dataset HI-Small   # side tables
docker compose run --rm stream fincrime stream-produce --dataset HI-Small --recreate
docker compose run --rm stream fincrime stream-score --dataset HI-Small --run max --role throughput
docker compose run --rm stream fincrime stream-parity --dataset HI-Small --run max
docker compose run --rm stream fincrime stream-report --dataset HI-Small HI-Medium
docker compose --profile streaming down            # the topics stay in the kafka-data volume
```

- `fincrime stream-prepare` (Spark) writes `gold/stream/side/`, what the nightly batch would
  publish for the scorer: account ids, the high-degree segment, the account scenarios' rule
  candidates with the minute from which each is usable, and the dollar rates. The snapshot
  graph metrics are read from `gold/features/graph_snapshots`, one file a day.
- `fincrime stream-produce` sends the silver transfers of a range (the test split by default)
  to `transactions.<dataset>[.<tag>]`, one partition, in timestamp order, without the label;
  `--speedup 60` replays an hour of the data's clock a minute, spreading each minute's
  transfers over it, and no `--speedup` sends as fast as the broker takes them.
- `fincrime stream-score` builds the online state from the silver transfers before the range,
  consumes the topic, scores each transfer and publishes alerts (the champion's `budget_100`
  threshold, the case trigger, and the transaction rules at their configured thresholds, with
  their reasons) to `alerts.<dataset>[.<tag>]`, three partitions keyed by the sender. Scores,
  features, latencies and alerts go to `gold/stream/runs/<run>/`. Offsets are committed after
  the parts are written: the same command, run again, rebuilds the state and resumes.
  `--role throughput|latency|restart` names the runs the write-up reads. For a latency run,
  start the scorer first (`docker compose run -d ... stream-score --tag paced ...`) and then a
  paced replay with the same `--tag`.
- `fincrime stream-parity` compares a run's features and scores with the batch ones,
  transaction by transaction; `fincrime stream-report` renders `docs/figures/streaming_*.png`
  and [docs/streaming.md](docs/streaming.md).

On the full test splits, 99.970% of HI-Small's and 99.960% of HI-Medium's feature values are
bit for bit the batch ones; the rest are US-dollar window sums rounded differently, and summed
again exactly the online value is the exact one in 96 of 96 and 610 of 615 of the values
beyond the tolerance (the other 5 within 1.1e-7), the batch value in none: the difference is
the batch's rounding. No score changes side of any operating point. Unpaced, one scorer keeps
up 4,235 transactions a second on HI-Small and 3,677 on HI-Medium; replayed at 60 times the
data's clock (324 and 1,286 transfers a second), a transaction is scored 14 ms and 19 ms
after it is sent at the median, 31 ms and 114 ms at the 99th percentile.

On the same workstation, `stream-prepare` takes about 2 min on HI-Small and 3 min on
HI-Medium (with `-e FINCRIME_SPARK_MASTER='local[8]' -e FINCRIME_DRIVER_MEMORY=9g`), a replay
of the test split 18 s and 75 to 100 s, building the state 80 s and 12 to 14 min, scoring the
test split 4 min and 29 min, at a peak of 2.4 GiB and 8 GiB of memory; `stream-parity`
takes about 40 s and 4.5 min.

## Independent validation

The detectors are challenged by a validation that only reads their artefacts and changes none
of them (**[docs/validation.md](docs/validation.md)**): out-of-time performance per day with
bootstrap intervals, score and feature stability (PSI), below-the-line bands under every model
and rule threshold, coverage by typology for the rules, the model, the case queue and the
streaming scorer, laundered dollars reached, a transfer of the HI-Small champion to LI-Small
(the same simulator at a lower prevalence), leakage checks on the real data and the questions the
earlier write-ups left open. The results feed a findings register
([docs/validation_findings.yaml](docs/validation_findings.yaml)), each finding with a severity,
the numbers behind it and a recommendation, and three model cards
([docs/model_cards/](docs/model_cards/)).

```sh
docker compose run --rm spark fincrime validate-spark --dataset HI-Small      # identity facts
docker compose run --rm spark fincrime validate-prefix --dataset HI-Small --cut 2022-09-09T12:00
docker compose run --rm spark fincrime validate-runs --dataset HI-Small       # seeds, controls, ...
docker compose run --rm spark fincrime validate-transfer --dataset LI-Small --model-from HI-Small
docker compose run --rm spark fincrime validate --dataset HI-Small            # every part
docker compose run --rm spark fincrime validation-report --dataset HI-Small HI-Medium LI-Small
# or all of it as one Prefect flow
docker compose run --rm spark fincrime validation-pipeline --dataset HI-Small \
    --cut HI-Small=2022-09-09T12:00 --transfer LI-Small --model-from HI-Small --docs-dir docs
```

- `validate-prefix` cuts the silver transactions at a minute, rebuilds every feature on the cut
  data and compares every value of every earlier transaction with the full feature table, then
  scores the rows that differ with the champion.
- `validate-runs` fits models next to the champion, never in its place (other seeds, more
  shuffled-label controls, a hyperparameter draw scored on validation only, a time-agnostic
  random split, label-free split classifiers); every run is resumable and lands in
  `gold/validation/runs/`.
- HI-Medium's Spark steps need `-e FINCRIME_SPARK_MASTER='local[8]' -e
  FINCRIME_DRIVER_MEMORY=9g`, as its features do. Two LightGBM jobs side by side must split the
  cores (`-e OMP_NUM_THREADS=...`): oversubscribed, they slow each other down far more than they share.

The register holds 21 findings: 1 high, 10 medium, 10 low. The high one: laundering outside the
listed attempts is almost never flagged by the model (4 of 459 untyped laundering transactions
on HI-Small's test at the best-F1 threshold, 15 of 2,498 on HI-Medium's). Over five seeds the
champion's test PR-AUC is 0.548 ± 0.017 (HI-Small) and 0.602 ± 0.008 (HI-Medium), so the stacked
GNN's gain on HI-Small is within the spread; a blend of the champion and the GNN fitted on
validation reaches 0.575 and 0.621 on test against the champion's 0.555 and 0.611.
`activity_spike`'s rise from validation to test comes from weekly and fortnightly payers: without
them it raises 17.0 and 20.3 candidates per 10,000 (HI-Small validation and test) and 25.3 and
15.5 (HI-Medium). Rebuilding the features on data cut at a minute changes no feature beyond the
rounding of running dollar sums and of rule candidates that sit exactly on a threshold; on
HI-Medium that moves 2 of the validation decisions at 100 alerts per 10,000. Moved
unchanged to LI-Small (prevalence 0.057% against 0.113%), the HI-Small champion keeps a test
PR-AUC of 0.205 against 0.555.

## Investigation graph, service and desk

An analyst opens a case and needs its transfers, why it was raised, the accounts around it
and how money moved between them. The transactions are loaded into **Neo4j** as a graph with
the alerts, cases, scores and the simulator's labels on it, investigation queries are kept as
Cypher files, a **FastAPI** service serves the queue, cases, accounts and queries and scores new
transfers with the streaming scorer's state, and a **Streamlit** investigator desk sits on top
(**[docs/investigation.md](docs/investigation.md)**).

```sh
docker compose build stream
# the graph: bulk files from the lake, then the bulk import (on the server's first start)
docker compose run --rm spark fincrime graph-export --dataset HI-Small
docker compose --profile graph up -d neo4j                   # http://localhost:7474
docker compose --profile service run --rm graph-index       # constraints and indexes
# the service (OpenAPI at http://localhost:8000/docs) and the desk (http://localhost:8501)
docker compose --profile service up -d api desk
docker compose --profile service run --rm graph-index fincrime api-bench --dataset HI-Small --url http://api:8000
# the desk's offline bundle, and the desk on it alone (http://localhost:8502)
docker compose run --rm spark fincrime desk-bundle --dataset HI-Small HI-Medium
docker compose --profile desk up -d desk-bundle
docker compose run --rm spark fincrime investigation-report --dataset HI-Small HI-Medium
```

- **The graph.** `fincrime graph-export` writes the CSV files of
  `neo4j-admin database import full` (accounts, holders, banks, attempts, cases and alerts as
  nodes; transfers, `RAISED_ON`, `CONCERNS`, `INCLUDES`, `HOLDS`, `HELD_AT`, `INVOLVES` as
  relationships) and the `neo4j-import` service loads them into the dataset's own database
  (`hi-small`, `hi-medium`; Neo4j Community serves one at a time, chosen by
  `FINCRIME_NEO4J_DATABASE`). `fincrime graph-index` creates the constraints and indexes, and
  `fincrime graph-sync` adds the streaming scorer's alerts as they arrive, in batched `UNWIND`
  statements through the Python driver.
- **Queries** (`src/fincrime/cypher/`): the k-hop neighbourhood of an account in a time window,
  money paths between two accounts and cycles through an account (chains of transfers in time
  order), fan-in and fan-out around a case, other alerted accounts that share counterparties,
  and the subgraph of a case. High-degree accounts are never passed through.
- **The service** (`fincrime serve`): `/queue` (ranked as the prioritisation produced it, with
  the capacity flag), `/cases/{id}` (transfers, rule alerts, scores, reason codes, labels),
  `/accounts/{key}` and its subgraph, the investigation queries, `/alerts/stream`, and
  `POST /score` and `/score/batch`, which describe a transfer with the streaming scorer's
  online state, score it with the champion and add it to the state, in event-time order.
  The Neo4j password comes from `FINCRIME_NEO4J_PASSWORD` (the compose default is for a local
  machine).
- **The desk** (`app/streamlit_app.py`) runs in two modes from one code base: **live**, against
  the service, and **bundle**, on `app/bundle/` alone, without service, database or broker. The
  bundle holds the monitoring results as aggregates and a handful of example cases with their
  transfers, every identifier pseudonymised, under CDLA-Sharing-1.0 with its NOTICE. For
  Streamlit Community Cloud, the entry point is `app/streamlit_app.py`: Cloud installs the
  dependency file next to it, `app/requirements.txt` (Streamlit and the graph view only), in
  preference to the repository's `uv.lock`; choose Python 3.12 in the app's settings.

**The full demo.** One command brings up Kafka, a replay of the test split at 60 times the
data's clock, the streaming scorer, the synchronisation of its alerts into the graph, Neo4j,
the service and the desk in live mode:

```sh
docker compose --profile demo up -d desk graph-sync demo-produce demo-score
# the desk at http://localhost:8501, the service at http://localhost:8000/docs
docker compose --profile demo down   # the graph and the topics stay in their volumes
```

It needs the dataset's lake up to the case queue and the streaming side tables
(`stream-prepare`), and the graph's files (`fincrime graph-export`); the graph is
bulk-loaded on the first start. `FINCRIME_GRAPH_DATASET=HI-Medium FINCRIME_NEO4J_DATABASE=hi-medium`
runs it on HI-Medium.

![The case queue of the desk](docs/figures/desk_queue.png)

![A case: reasons, timeline and the graph of its window](docs/figures/desk_case.png)

The captures show the desk in bundle mode: every identifier is a pseudonym of the bundle.

Bulk-loaded on the same workstation, HI-Small's graph (993,503 nodes, 6.6 million
relationships) is exported in about 30 s and imported in 1 to 2.5 min into a 2.0 GB store
(2.3 GB with its indexes); HI-Medium's (4.7 million nodes, 39.3 million relationships) in 4 min
and 13 to 16 min, 10.8 GB (12.5 GB). Against Neo4j, a case, an account or a two-hop
neighbourhood answers in 8 to 70 ms at the median. Scored through the service, all 1,015,418
transfers of HI-Small's test split and all 6,378,375 of HI-Medium's get the champion's batch
score (bit for bit in float32 for all but 6 and 1, the dollar-sum rounding of
[docs/streaming.md](docs/streaming.md)) and no decision changes side of any operating point;
one transfer takes 2.5 to 6.5 ms per request at the median, and batches of 1,000 run at 3,400
to 4,100 transfers a second. The bundle holds 6 cases and 62 transfers in 240 kB.

## Repository layout

```text
src/fincrime/
  cli.py          command-line entry point (download | ingest | check | profile | splits |
                  report | rules | rules-eval | rules-report | features | train |
                  model-report | pipeline | gnn-check | gnn-train | gnn-stack |
                  gnn-pipeline | gnn-report | ofac-download | ofac-ingest |
                  names-download | screening-bench | screen | screening-report |
                  screening-pipeline | cases | prioritise | prioritisation-report |
                  stream-prepare | stream-produce | stream-score | stream-parity |
                  stream-report | validate | validate-spark | validate-prefix |
                  validate-runs | validate-transfer | validation-pipeline |
                  validation-report | stream-topics | graph-export | graph-index |
                  graph-sync | serve | api-parity | api-bench | desk-bundle |
                  investigation-report | investigation-pipeline)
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
  gnn_data.py     the transaction graph and its temporal neighbour sampler (numpy, pyarrow)
  gnn_model.py    the GNN challenger (PyTorch Geometric): training, checkpoints, test once,
                  units, out-of-fold stacking into LightGBM, MLflow
  gnn_report.py, gnn_writeup.py  GNN charts and docs/gnn.md from the aggregates
  ofac.py         OFAC lists: download, CSV and XML parsing, bronze and silver, reconciliation
  name_sources.py open name sources of the screening negatives (GLEIF, Wikidata, census)
  names.py        name normalisation, legal forms, phonetic keys, transliteration skeletons
  screening.py    the screener: blocking index, similarity features, score, attributes
  screening_bench.py  the constructed bench: perturbations, negatives, tuning, held-out metrics
  screening_gold.py   synthetic names for AMLworld entities, screened into gold/screening
  screening_report.py, screening_writeup.py  screening charts and docs/screening.md
  queue_settings.py   schema of the case queue settings (triggers, capacity, strategies)
  cases.py        the Spark case job: alerts, model flags and screening hits per account and
                  review day, and the case labels apart
  prioritisation.py   the combined score fitted on validation, the daily queue, capacity metrics
  reasons.py      reason codes: combiner terms, rules, SHAP of the champion, screening hits
  prioritisation_report.py, prioritisation_writeup.py  charts and docs/prioritisation.md
  flow.py         Prefect flows: download, ingest, check, then optionally profile and splits,
                  the rules with their evaluation, the features and the model, and the
                  cases and the queue; the GNN with its stacking; sanctions screening;
                  the independent validation; and the graph's files, the desk's bundle
                  and their write-up
  stream_state.py the online state of the features: one transfer at a time, the tie rule
  stream_side.py  the side tables the scorer reads from batch (Spark job and pyarrow reader)
  stream_kafka.py the Kafka producer (replay) and the scorer: topics, alerts, commits, restore
  stream_parity.py  streaming against batch features, scores and alerts
  stream_report.py, stream_writeup.py  streaming aggregates, charts and docs/streaming.md
  validation_stats.py  Wilson intervals, block and cluster bootstraps, PSI (numpy)
  validation.py   out-of-time performance, stability, below-the-line bands, coverage by
                  typology, dollars reached, transfer to another dataset
  validation_checks.py  leakage checks and the open questions of the earlier work
  validation_runs.py    seeds, shuffled-label controls, hyperparameter draws, a random split
                  and split classifiers next to the champion (never replacing it)
  validation_spark.py   identity facts, the segment's lookahead, the prefix check (Spark)
  validation_findings.py  the findings register: rules over the validation's numbers
  validation_report.py, validation_writeup.py, model_cards.py  charts, docs/validation.md,
                  docs/validation_findings.yaml and docs/model_cards/
  graph_export.py the investigation graph's bulk import files (CSV, pyarrow) from the lake
  cypher/         the investigation queries and the schema, one .cypher file each
  graph_store.py  Neo4j through the driver: schema, batched UNWIND loads, streaming alerts
  investigation.py  the service's reads from the graph and the monitoring summary
  service.py, service_models.py  the FastAPI service and its Pydantic models
  service_scoring.py  the scoring endpoint's online state and champion (the streaming scorer's)
  service_bench.py    scoring parity through the service and endpoint latencies
  bundle_build.py the desk's pseudonymised bundle from the lake
  investigation_report.py  docs/investigation.md and its chart
  desk/           the Streamlit investigator desk: pages (app.py), the bundle backend and the
                  queries over it (bundle.py, graph_ops.py), the service client (client.py)
  spark.py        SparkSession settings
app/              streamlit_app.py (the desk's entry point), requirements.txt (Streamlit
                  Community Cloud) and bundle/ (the example cases, with their NOTICE)
config/           scenarios.yaml (the rule scenarios and their thresholds) and
                  prioritisation.yaml (case triggers, capacity, strategies)
tests/            unit tests on made-up rows (local SparkSession, mocked HTTP, FastAPI's
                  TestClient, Streamlit's AppTest)
docs/             eda.md, rules.md, model.md, gnn.md, screening.md, prioritisation.md,
                  streaming.md, validation.md, validation_findings.yaml, model_cards/,
                  investigation.md and their figures
docker/spark/     the Spark image
docker/gnn/       the GPU image of the GNN (PyTorch with CUDA, PyTorch Geometric)
docker/stream/    the producer, scorer, service and desk image (Python, no Spark); Kafka is
                  apache/kafka
docker/neo4j/     the bulk import script run in the neo4j image
docker/screenshots/  the headless captures of the desk (Playwright's image)
docker-compose.yml
```

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check .
docker compose run --rm spark pytest        # or natively, with Java: uv run pytest
docker compose run --rm gnn pytest tests/test_gnn_data.py tests/test_gnn_model.py
# with the broker up, the streaming test through Kafka runs too (skipped without one)
docker compose run --rm -e FINCRIME_KAFKA_BOOTSTRAP=kafka:9092 spark pytest tests/test_stream.py
# with the throwaway Neo4j up, the graph's tests against a live server run too
docker compose --profile test up -d neo4j-test
docker compose run --rm -e FINCRIME_NEO4J_TEST_URI=bolt://neo4j-test:7687 spark pytest tests/test_graph_store.py
uv sync --group gnn                         # PyTorch locally (CPU outside Linux)
uv run pre-commit install                   # optional git hooks
```
