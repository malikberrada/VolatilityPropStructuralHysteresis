from __future__ import annotations

import logging
import sys
from typing import Iterable, TypeVar

from tqdm.auto import tqdm

T = TypeVar("T")
_PROGRESS_ENABLED = True
_LOGGER_NAME = "vpsh"


class _TqdmLoggingHandler(logging.Handler):
    """Logging handler that does not corrupt active tqdm progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg, file=sys.stderr)
        except Exception:
            self.handleError(record)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False
    if not any(isinstance(h, _TqdmLoggingHandler) for h in logger.handlers):
        h = _TqdmLoggingHandler()
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(h)
    for h in logger.handlers:
        h.setLevel(logger.level)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(_LOGGER_NAME)


def set_run_log(path: str) -> None:
    """Write VPSH logs to the current run directory without leaking across run-all markets."""
    logger = get_logger()
    for h in list(logger.handlers):
        if getattr(h, "_vpsh_run_file", False):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    fh = logging.FileHandler(path, mode="a", encoding="utf-8")
    fh._vpsh_run_file = True
    fh.setLevel(logger.level or logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)


def set_progress_enabled(enabled: bool) -> None:
    global _PROGRESS_ENABLED
    _PROGRESS_ENABLED = bool(enabled)


def progress(iterable: Iterable[T] | None = None, *, total: int | None = None, desc: str = "", unit: str = "it", leave: bool = True, position: int | None = None, **kwargs):
    return tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        position=position,
        disable=not _PROGRESS_ENABLED,
        dynamic_ncols=True,
        mininterval=0.20,
        smoothing=0.08,
        **kwargs,
    )


def selected_backend(prefer_cuda: bool = True) -> dict:
    # Local import avoids an import cycle: native.py never imports runtime.py.
    from .native import backend_info

    info = backend_info()
    cuda = bool(prefer_cuda and info.get("native_loaded") and info.get("cuda_available"))
    native = bool(info.get("native_loaded"))
    openmp = bool(info.get("openmp"))
    if cuda:
        selected = "CUDA"
    elif native and openmp:
        selected = "CPU/OpenMP"
    elif native:
        selected = "native CPU"
    else:
        selected = "NumPy/Python"
    return {
        **info,
        "prefer_cuda": bool(prefer_cuda),
        "selected_compute_backend": selected,
        "kernel_routing": {
            "rogers_satchell": "CUDA" if cuda else ("native CPU/OpenMP" if native else "NumPy"),
            "ridge_operator": "CUDA" if cuda else "NumPy/LAPACK",
            "rolling_market_residuals": "native CPU/OpenMP" if native else "NumPy/Python",
            "rolling_standardize": "native CPU/OpenMP" if native else "pandas/NumPy",
        },
    }


def log_backend(prefer_cuda: bool = True, *, market: str | None = None) -> dict:
    logger = get_logger()
    d = selected_backend(prefer_cuda)
    prefix = f"[{market.upper()}] " if market else ""
    logger.info(
        "%sbackend=%s | native=%s | cuda_compiled=%s | cuda_available=%s | cuda_devices=%s | openmp=%s | openmp_threads=%s",
        prefix,
        d["selected_compute_backend"],
        d.get("native_loaded", False),
        d.get("cuda_compiled", False),
        d.get("cuda_available", False),
        d.get("cuda_device_count", 0),
        d.get("openmp", False),
        d.get("openmp_max_threads", "n/a"),
    )
    r = d["kernel_routing"]
    logger.info(
        "%skernels | Rogers-Satchell=%s | ridge_operator=%s | residualization=%s | standardization=%s",
        prefix,
        r["rogers_satchell"], r["ridge_operator"], r["rolling_market_residuals"], r["rolling_standardize"],
    )
    if prefer_cuda and d["selected_compute_backend"] != "CUDA":
        logger.warning("%sprefer_cuda=true but CUDA is not active; compute-heavy ridge fits will use CPU fallback", prefix)
    return d
