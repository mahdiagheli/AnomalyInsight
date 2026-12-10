from anomalyinsight.detectors.algorithms.numeric.isolation_forest import (
    IsolationForestDetector,
)
from anomalyinsight.detectors.algorithms.numeric.lof import (
    LOFDetector,
)
from anomalyinsight.detectors.algorithms.numeric.knn import (
    KNNDetector,
)
from anomalyinsight.detectors.registry import register_detector


register_detector(IsolationForestDetector)
register_detector(LOFDetector)
register_detector(KNNDetector)


__all__ = [
    "IsolationForestDetector",
    "LOFDetector",
    "KNNDetector",
]