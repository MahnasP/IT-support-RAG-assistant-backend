import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging format and stream handler."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
