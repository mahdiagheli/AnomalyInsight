from __future__ import annotations


def load_builtin_detectors() -> None:
    from anomalyinsight.detectors.algorithms import numeric,categorical,mixed,timeseries

    _ = numeric,categorical,mixed,timeseries


__all__ = [
    "load_builtin_detectors",
]