"""Binary real-versus-synthetic detectors."""
from .baselines import TrigramDetector, HashedExtraTreesDetector

__all__ = ["TrigramDetector", "HashedExtraTreesDetector"]
