"""The SparkSession shared by the batch jobs."""

import os

from pyspark.sql import SparkSession

DEFAULT_DRIVER_MEMORY = "8g"


def get_spark(app_name: str = "fincrime", *, driver_memory: str | None = None) -> SparkSession:
    """A local SparkSession on every core of the machine (or container).

    Driver memory comes from ``FINCRIME_DRIVER_MEMORY`` unless given; in local mode the driver
    JVM also runs the executors, so this is the job's whole heap. It only takes effect if no
    session is running yet in the process.
    """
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
