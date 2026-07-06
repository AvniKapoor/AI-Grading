from __future__ import annotations

import logging
import os
from threading import Lock


logger = logging.getLogger(__name__)

_LOCK = Lock()
_CONFIGURED = False
_LOGGED = False

THREAD_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def configure_paddle_runtime() -> None:
    global _CONFIGURED
    with _LOCK:
        if _CONFIGURED:
            return
        for key, value in THREAD_ENV_DEFAULTS.items():
            os.environ[key] = value
        _CONFIGURED = True


def log_paddle_runtime_once() -> None:
    global _LOGGED
    with _LOCK:
        if _LOGGED:
            return
        logger.info(
            "paddle_runtime_env %s",
            {key: os.environ.get(key) for key in THREAD_ENV_DEFAULTS},
        )
        _LOGGED = True
