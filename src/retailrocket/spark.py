"""Création de la SparkSession utilisée par toutes les étapes du pipeline."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession


def _ensure_java_home() -> None:
    """PySpark 4 exige Java 17+. Si JAVA_HOME n'est pas défini, on tente de
    trouver un JDK installé par Homebrew (macOS) ou via /usr/libexec/java_home."""
    if os.environ.get("JAVA_HOME"):
        return
    candidates = [
        Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"),
        Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
        Path("/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home"),
        Path("/usr/lib/jvm/java-21-openjdk-amd64"),
        Path("/usr/lib/jvm/java-17-openjdk-amd64"),
    ]
    for c in candidates:
        if (c / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(c)
            return
    if shutil.which("/usr/libexec/java_home"):
        try:
            home = subprocess.check_output(
                ["/usr/libexec/java_home", "-v", "17+"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if home:
                os.environ["JAVA_HOME"] = home
        except subprocess.CalledProcessError:
            pass


def get_spark(app_name: str = "retailrocket", driver_memory: str | None = None) -> SparkSession:
    """Retourne (ou crée) une SparkSession locale configurée pour le projet.

    Les paramètres peuvent être surchargés par variables d'environnement :
    ``SPARK_MASTER`` (défaut ``local[*]``), ``SPARK_DRIVER_MEMORY`` (défaut ``8g``),
    ``SPARK_SHUFFLE_PARTITIONS`` (défaut ``64``), ``SPARK_CHECKPOINT_DIR``.
    """
    _ensure_java_home()
    master = os.environ.get("SPARK_MASTER", "local[*]")
    driver_memory = driver_memory or os.environ.get("SPARK_DRIVER_MEMORY", "8g")
    spark = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        # Fuseau UTC : heures, jours et dates de découpage ne dépendent pas de la machine
        .config("spark.sql.session.timeZone", "UTC")
        # 64 partitions de shuffle (au lieu de 200) : adapté à ~2,7 M événements en local
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
        # Adaptive Query Execution : fusionne les petites partitions, choisit les
        # jointures broadcast à l'exécution selon la taille réelle des données
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        # Les algorithmes itératifs (GBT) accumulent des fichiers de shuffle sur disque :
        # GC périodique fréquent pour que le ContextCleaner les supprime au fil de l'eau.
        .config("spark.cleaner.periodicGC.interval", "1min")
        .config("spark.cleaner.referenceTracking.cleanCheckpoints", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    # Répertoire de checkpoint : active le checkpointInterval des arbres (GBT), qui tronque
    # le lignage et libère les shuffles des itérations précédentes.
    checkpoint_dir = os.environ.get("SPARK_CHECKPOINT_DIR") or tempfile.mkdtemp(prefix="rr-ckpt-")
    spark.sparkContext.setCheckpointDir(checkpoint_dir)
    return spark
