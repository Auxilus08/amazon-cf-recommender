"""
spark_session.py — Spark Session Factory
Amazon CF Recommender — Big Data Edition

Creates and configures an optimized SparkSession for local-mode processing.
In production, this would connect to a YARN/Mesos/K8s cluster;
here we use local[*] to leverage all available CPU cores.

Key Big Data Concepts:
- SparkSession: The unified entry point for Spark (replaces SparkContext + SQLContext)
- local[*]: Uses all available CPU cores to simulate distributed processing
- Lazy Evaluation: Spark builds a DAG of transformations, only executing when an action is called
- Catalyst Optimizer: Spark SQL's query optimizer that creates efficient execution plans
"""

from pyspark.sql import SparkSession


def create_spark_session(
    app_name: str = "AmazonCFRecommender",
    master: str = "local[*]",
    driver_memory: str = "4g",
    shuffle_partitions: int = 200,
) -> SparkSession:
    """
    Create and return a configured SparkSession.

    Big Data Notes:
    - local[*] uses all CPU cores for parallel processing
    - driver_memory controls how much RAM Spark can use
    - shuffle_partitions affects how data is distributed during joins and aggregations
      (default 200 is good for medium datasets; increase for larger ones)
    - AQE (Adaptive Query Execution) dynamically adjusts shuffle partitions at runtime

    Args:
        app_name: Name shown in Spark UI at http://localhost:4040
        master: Spark master URL. local[*] = all cores, local[4] = 4 cores
        driver_memory: Memory allocated to the Spark driver (e.g., "4g", "8g")
        shuffle_partitions: Number of partitions for shuffle operations

    Returns:
        Configured SparkSession instance
    """
    spark = (
        SparkSession.builder
        .master(master)
        .appName(app_name)
        # Memory configuration (critical for Big Data workloads)
        .config("spark.driver.memory", driver_memory)
        .config("spark.executor.memory", driver_memory)
        # Shuffle optimization (affects join/groupBy performance)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        # Adaptive Query Execution — Spark 3.x auto-optimizes at runtime
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # Serialization — Kryo is 10x faster than default Java serialization
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        # Arrow optimization for Pandas <-> Spark DataFrame conversions
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # Parquet optimization
        .config("spark.sql.parquet.compression.codec", "snappy")
        # Broadcast join threshold (10MB — auto-broadcast small tables)
        .config("spark.sql.autoBroadcastJoinThreshold", str(10 * 1024 * 1024))
        # Suppress verbose Spark logs
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )

    # Set log level to WARN to reduce console noise
    # In production, use INFO or DEBUG for monitoring
    spark.sparkContext.setLogLevel("WARN")

    return spark


def get_spark_info(spark: SparkSession) -> dict:
    """
    Return diagnostic information about the current Spark session.
    Useful for displaying in the UI or logging.

    Returns:
        Dictionary with Spark version, master, cores, and config details
    """
    sc = spark.sparkContext

    return {
        "spark_version": spark.version,
        "master": sc.master,
        "app_name": sc.appName,
        "default_parallelism": sc.defaultParallelism,
        "ui_url": sc.uiWebUrl or "http://localhost:4040",
        "driver_memory": spark.conf.get("spark.driver.memory", "unknown"),
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions", "200"),
        "aqe_enabled": spark.conf.get("spark.sql.adaptive.enabled", "false"),
    }
