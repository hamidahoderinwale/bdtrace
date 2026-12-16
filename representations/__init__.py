"""
Developer trace representations.

Primary API — insight views, organized by what you want to see:

    from representations.views import (
        file_graph_view,        # which files were edited together and why
        prompt_trail_view,      # prompt → context → edits caused
        session_timeline_view,  # chronological interleaved event stream
    )

Export API — privacy tiers for sharing/dataset publishing.
Choose the tier by how much you can disclose, not by what you want to see:

    Tier        Compression  Module
    raw         1×           representations.encoders.raw
    tokens      10×          representations.encoders.tokens
    edits       11×          representations.encoders.edits
    functions   39×          representations.encoders.functions
    modules     100×         representations.encoders.modules
    motifs      240×         representations.encoders.motifs
"""

from .views import file_graph_view, prompt_trail_view, session_timeline_view

from .encoders.raw import raw_repr, raw_repr_str
from .encoders.tokens import tokens_repr, tokens_repr_str
from .encoders.edits import semantic_edits_repr, semantic_edits_repr_str
from .encoders.functions import functions_repr, functions_repr_str
from .encoders.modules import module_graph_repr, file_edit_graph_repr, file_edit_graph_repr_str
from .encoders.motifs import motifs_repr, motifs_repr_str

__all__ = [
    # views (primary)
    "file_graph_view",
    "prompt_trail_view",
    "session_timeline_view",
    # export encoders (privacy tiers)
    "raw_repr", "raw_repr_str",
    "tokens_repr", "tokens_repr_str",
    "semantic_edits_repr", "semantic_edits_repr_str",
    "functions_repr", "functions_repr_str",
    "module_graph_repr", "file_edit_graph_repr", "file_edit_graph_repr_str",
    "motifs_repr", "motifs_repr_str",
]

__version__ = "1.2.0"
