"""MediaSentry ML pipeline: synthetic dataset generation, training, evaluation and export.

Feature extraction is deliberately absent from this package: features are always computed by
the C++ extractor (``mediasentry extract-features``), the single source of truth.
"""

__version__ = "1.0.0"
