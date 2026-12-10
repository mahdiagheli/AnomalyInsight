
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from anomalyinsight.contracts import PreparedData


class BaseDetector(ABC):


    algorithm_id: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    supported_kinds: ClassVar[tuple[str, ...]]
    parameter_schema: ClassVar[dict[str, Any]]

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params.copy() if params is not None else {}

    @classmethod
    def get_info(cls) -> dict[str, Any]:
        return {
            "algorithm_id": cls.algorithm_id,
            "display_name": cls.display_name,
            "description": cls.description,
            "supported_kinds": list(cls.supported_kinds),
            "parameters": cls.parameter_schema,
        }

    @abstractmethod
    def fit_predict(
        self,
        prepared: PreparedData,
    ) -> tuple[np.ndarray, np.ndarray]:
        
        raise NotImplementedError
