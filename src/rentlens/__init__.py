"""RentLens — fair-rent estimator for Pakistani cities.

Pure-Python ridge regression (standard library only in the core) that
estimates a fair monthly rent from a property's city, area tier, size
and amenities, explains which factors move the estimate, and judges an
asking rent as underpriced / fair / overpriced with a negotiation
target. Served via FastAPI, Streamlit and a CLI.
"""

from rentlens.service import Estimate, Listing, RentEstimator

__version__ = "0.1.0"
__all__ = ["Estimate", "Listing", "RentEstimator", "__version__"]
