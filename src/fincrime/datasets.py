"""The AMLworld datasets and where their files live on disk."""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

# The six simulations published by IBM: higher (HI) or lower (LI) illicit ratio, three sizes.
DATASETS = ("HI-Small", "LI-Small", "HI-Medium", "LI-Medium", "HI-Large", "LI-Large")


@dataclass(frozen=True)
class Documented:
    """What Altman et al. (2023), table 4, report for a dataset; the checks compare against it."""

    days: int
    laundering_one_in: int

    def window_end(self, first_day: date) -> date:
        """The first day after the documented period, counted from the data's first day."""
        return first_day + timedelta(days=self.days)


DOCUMENTED = {
    "HI-Small": Documented(days=10, laundering_one_in=981),
    "LI-Small": Documented(days=10, laundering_one_in=1942),
    "HI-Medium": Documented(days=16, laundering_one_in=905),
    "LI-Medium": Documented(days=16, laundering_one_in=1948),
    "HI-Large": Documented(days=97, laundering_one_in=807),
    "LI-Large": Documented(days=97, laundering_one_in=1750),
}

SILVER_TABLES = (
    "transactions",
    "accounts",
    "banks",
    "entities",
    "laundering_patterns",
    "pattern_transactions",
)


def validate_dataset(name: str) -> str:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {', '.join(DATASETS)}")
    return name


@dataclass(frozen=True)
class DatasetPaths:
    """Raw files and lake tables of one dataset under a data directory.

    ``data/raw/<dataset>/`` holds the files as published, ``data/lake/<dataset>/bronze/`` the
    same records as Parquet with every field kept as text, ``data/lake/<dataset>/silver/`` the
    typed tables and ``data/lake/<dataset>/gold/`` what is derived from them: the profile
    aggregates, the evaluation splits, the rules' alerts and their evaluation.
    """

    data_dir: Path
    dataset: str

    def __post_init__(self) -> None:
        validate_dataset(self.dataset)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / self.dataset

    @property
    def transactions_csv(self) -> Path:
        return self.raw_dir / f"{self.dataset}_Trans.csv"

    @property
    def accounts_csv(self) -> Path:
        return self.raw_dir / f"{self.dataset}_accounts.csv"

    @property
    def patterns_txt(self) -> Path:
        return self.raw_dir / f"{self.dataset}_Patterns.txt"

    @property
    def raw_files(self) -> tuple[Path, Path, Path]:
        return (self.transactions_csv, self.accounts_csv, self.patterns_txt)

    @property
    def manifest(self) -> Path:
        return self.raw_dir / "manifest.json"

    @property
    def lake_dir(self) -> Path:
        return self.data_dir / "lake" / self.dataset

    def bronze(self, table: str) -> Path:
        return self.lake_dir / "bronze" / table

    def silver(self, table: str) -> Path:
        return self.lake_dir / "silver" / table

    @property
    def quality_report(self) -> Path:
        return self.lake_dir / "quality" / "report.json"

    @property
    def gold_dir(self) -> Path:
        return self.lake_dir / "gold"

    @property
    def profile_dir(self) -> Path:
        return self.gold_dir / "profile"

    def profile_table(self, table: str) -> Path:
        return self.profile_dir / table

    @property
    def profile_summary(self) -> Path:
        return self.profile_dir / "summary.json"

    @property
    def splits_file(self) -> Path:
        return self.gold_dir / "splits.json"

    @property
    def alerts_dir(self) -> Path:
        """Alerts at the operating thresholds, partitioned by split and scenario."""
        return self.gold_dir / "alerts"

    @property
    def rules_dir(self) -> Path:
        return self.gold_dir / "rules"

    @property
    def rule_candidates_dir(self) -> Path:
        """Every candidate alert down to the most permissive tuning value, with its score."""
        return self.rules_dir / "candidates"

    @property
    def rules_run_file(self) -> Path:
        return self.rules_dir / "run.json"

    def rules_eval_table(self, table: str) -> Path:
        return self.rules_dir / "eval" / table

    @property
    def rules_evaluation_file(self) -> Path:
        return self.rules_dir / "evaluation.json"

    @property
    def features_dir(self) -> Path:
        """Features of the transaction model, computed without labels (``fincrime features``)."""
        return self.gold_dir / "features"

    @property
    def features_table(self) -> Path:
        """One row per transaction: its split and every feature, partitioned by split."""
        return self.features_dir / "transactions"

    @property
    def feature_rule_candidates_dir(self) -> Path:
        """Rule candidates on every split, train included, that the rule features read."""
        return self.features_dir / "rule_candidates"

    @property
    def graph_snapshots_dir(self) -> Path:
        """Graph metrics of every account of each day's snapshot graph."""
        return self.features_dir / "graph_snapshots"

    @property
    def features_file(self) -> Path:
        return self.features_dir / "features.json"

    @property
    def model_dir(self) -> Path:
        """Aggregates of each training run (``fincrime train``), one directory per run."""
        return self.gold_dir / "model"

    def model_run_dir(self, run: str) -> Path:
        return self.model_dir / run

    @property
    def latest_model_file(self) -> Path:
        return self.model_dir / "latest.json"

    @property
    def model_files_dir(self) -> Path:
        """Trained model files; kept out of the lake and of the repository."""
        return self.data_dir / "models" / self.dataset

    @property
    def cases_dir(self) -> Path:
        """The alert cases of ``fincrime cases``: label-free case table and its labels apart."""
        return self.gold_dir / "cases"

    def cases_table(self, table: str) -> Path:
        return self.cases_dir / table

    @property
    def cases_summary(self) -> Path:
        return self.cases_dir / "summary.json"

    @property
    def prioritisation_dir(self) -> Path:
        """The case queues and capacity metrics of ``fincrime prioritise``, one per run."""
        return self.gold_dir / "prioritisation"

    def prioritisation_run_dir(self, run: str) -> Path:
        return self.prioritisation_dir / run

    @property
    def latest_prioritisation_file(self) -> Path:
        return self.prioritisation_dir / "latest.json"

    @property
    def stream_dir(self) -> Path:
        """The streaming scorer's side tables and runs (``fincrime stream-*``)."""
        return self.gold_dir / "stream"

    @property
    def stream_side_dir(self) -> Path:
        """What the nightly batch publishes for the streaming scorer (``stream-prepare``)."""
        return self.stream_dir / "side"

    def stream_run_dir(self, run: str) -> Path:
        return self.stream_dir / "runs" / run

    @property
    def graph_dir(self) -> Path:
        """What ``fincrime graph-export`` and ``graph-index`` record about the investigation
        graph (counts, timings), next to the lake tables it is built from."""
        return self.gold_dir / "graph"

    @property
    def graph_import_dir(self) -> Path:
        """The bulk files of ``neo4j-admin database import``; outside the lake, mounted at
        ``/import/<dataset>`` in the Neo4j container."""
        return self.data_dir / "neo4j" / "import" / self.dataset

    @property
    def graph_database(self) -> str:
        """The Neo4j database of the dataset: its name in lower case (``hi-small``)."""
        return self.dataset.lower()

    @property
    def service_dir(self) -> Path:
        """Measurements of the investigation service: scoring parity and latencies."""
        return self.gold_dir / "service"

    @property
    def mlflow_dir(self) -> Path:
        """The local MLflow tracking store, shared by every dataset."""
        return self.data_dir / "mlruns"
