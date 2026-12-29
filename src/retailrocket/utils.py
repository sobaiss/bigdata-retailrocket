"""Utilitaires communs : journalisation, chronométrage, sérialisation JSON."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("retailrocket")


class Timer:
    """Gestionnaire de contexte mesurant le temps écoulé (secondes)."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.elapsed = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            logger.info("[%s] %.1f s", self.label, self.elapsed)


def save_json(obj: object, path: Path) -> None:
    """Écrit `obj` en JSON lisible (UTF-8) ; les types non sérialisables
    (dates, chemins…) sont convertis en texte via default=str."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_json(path: Path) -> object:
    """Relit un fichier JSON écrit par save_json."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
