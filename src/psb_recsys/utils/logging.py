from __future__ import annotations

import logging
from typing import Iterable


def configure_logging(level: int = logging.INFO, modules: Iterable[str] | None = None) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if modules:
        for module in modules:
            logging.getLogger(module).setLevel(level)

