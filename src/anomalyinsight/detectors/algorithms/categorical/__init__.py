from anomalyinsight.detectors.algorithms.categorical.frequency_based import (
    FrequencyBasedDetector,
)
from anomalyinsight.detectors.algorithms.categorical.rare_combination import (
    RareCombinationDetector,
)
from anomalyinsight.detectors.algorithms.categorical.knn import(
    CategoricalKNNDetector,
)
from anomalyinsight.detectors.registry import register_detector


register_detector(FrequencyBasedDetector)
register_detector(RareCombinationDetector)
register_detector(CategoricalKNNDetector)

__all__ = [
    "FrequencyBasedDetector",
    "RareCombinationDetector",
    "CategoricalKNNDetector",
]