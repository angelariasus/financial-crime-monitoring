"""The SparkSession shared by the batch jobs."""

import os
import time

from pyspark.sql import SparkSession

DEFAULT_DRIVER_MEMORY = "8g"


def use_utc_clock() -> None:
    """Make Python convert Spark timestamps in UTC, as the SQL session does.

    PySpark turns a collected timestamp into a naive ``datetime`` in the Python process's local
    time zone, and a naive ``datetime`` literal back the same way, whatever the session's time
    zone. On a machine whose zone is not UTC, the first day of a dataset or a split cut-off read
    from silver would shift by the zone's offset. Setting the process zone to UTC keeps the
    Python side equal to the published wall-clock times too.
    """
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):  # not on Windows, where PySpark jobs are not supported anyway
        time.tzset()


def get_spark(app_name: str = "fincrime", *, driver_memory: str | None = None) -> SparkSession:
    """A local SparkSession on every core of the machine (or container).

    Driver memory comes from ``FINCRIME_DRIVER_MEMORY`` unless given; in local mode the driver
    JVM also runs the executors, so this is the job's whole heap. It only takes effect if no
    session is running yet in the process.
    """
    use_utc_clock()
    memory = driver_memory or os.environ.get("FINCRIME_DRIVER_MEMORY", DEFAULT_DRIVER_MEMORY)
    return (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("FINCRIME_SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", memory)
        # The simulation's clock has no time zone; reading and writing it in UTC keeps the
        # stored instants equal to the published wall-clock times on every machine.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.port", os.environ.get("FINCRIME_SPARK_UI_PORT", "4040"))
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
