from anomalyinsight.detectors.algorithms.timeseries.rolling_zscore import (
    RollingZScoreDetector,
)
from anomalyinsight.detectors.algorithms.timeseries.stl_residual import (
    STLResidualDetector,
)
from anomalyinsight.detectors.registry import register_detector


register_detector(RollingZScoreDetector)
register_detector(STLResidualDetector)

__all__ = [
    "RollingZScoreDetector",
    "STLResidualDetector",
]