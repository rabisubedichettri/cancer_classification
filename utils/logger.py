# =============================================================================
# utils/logger.py
# Logging setup — writes to console and logs/training.log simultaneously
# =============================================================================

import logging
import os
from datetime import datetime
from config.config import LOG_DIR


def get_logger(name: str = "cancer_clf") -> logging.Logger:
    """Returns a logger that writes to both console and a timestamped log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    log_file = os.path.join(LOG_DIR, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
