"""Logging setup shared by scripts, the pipeline and the API worker."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_CONFIGURED = False

_LEVEL_COLOURS = {
    "DEBUG": "\033[38;5;245m",
    "INFO": "\033[38;5;39m",
    "WARNING": "\033[38;5;214m",
    "ERROR": "\033[38;5;203m",
    "CRITICAL": "\033[48;5;203;38;5;231m",
}
_RESET = "\033[0m"


class _ColourFormatter(logging.Formatter):
    def __init__(self, use_colour: bool):
        super().__init__("%(asctime)s %(levelname)-8s %(name)-28s %(message)s", "%H:%M:%S")
        self.use_colour = use_colour

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if not self.use_colour:
            return text
        colour = _LEVEL_COLOURS.get(record.levelname)
        if not colour:
            return text
        # Colour the level name only, so the message body stays greppable.
        return text.replace(record.levelname, f"{colour}{record.levelname}{_RESET}", 1)


def setup_logging(level: str | int = "INFO", log_file: str | Path | None = None) -> None:
    """Configure root logging once. Safe to call from every entry point."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger()
    root.setLevel(level)

    use_colour = sys.stderr.isatty() and os.environ.get("NO_COLOR") is None
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(_ColourFormatter(use_colour))
    root.addHandler(stream)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s %(message)s")
        )
        root.addHandler(file_handler)

    # These libraries are chatty at INFO and would drown out our own logs.
    for noisy in ("PIL", "matplotlib", "urllib3", "httpx", "asyncio", "numba", "git"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
