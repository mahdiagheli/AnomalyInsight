from anomalyinsight.detectors.algorithms.mixed.lof import (
    MixedLOFDetector,
)
from anomalyinsight.detectors.registry import register_detector
from anomalyinsight.detectors.algorithms.mixed.dbscan import (
    MixedDBSCANDetector,
)

register_detector(MixedLOFDetector)
register_detector(MixedDBSCANDetector)

__all__ = ["MixedLOFDetector","MixedDBSCANDetector"]