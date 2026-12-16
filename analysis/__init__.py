"""
Computational Model for Behavioral Analysis
Transforms raw trace data into high-level structured context
"""

from importlib import import_module

__version__ = "1.0.0"

__all__ = ["DatabaseConnector", "EventVectorizer", "SequenceProcessor"]

_EXPORT_MODULES = {
    "DatabaseConnector": ".database_connector",
    "EventVectorizer": ".vectorizer",
    "SequenceProcessor": ".sequence_processor",
}


def __getattr__(name: str):
    """Load optional analysis dependencies only when their APIs are used."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_EXPORT_MODULES[name], __name__)
    return getattr(module, name)

