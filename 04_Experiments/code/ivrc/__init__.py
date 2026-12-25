"""ivrc — minimal passive-activation mechanism (implementation of the preregistered design).

Import surface:
    from ivrc.config import Config
    from ivrc.generator import make_stream
    from ivrc.mechanism import activate
    from ivrc.evaluation import run_stream
"""

from .config import Config, GenConfig, MechConfig, condition_overrides
from .generator import Probe, Stream, make_stream, matching_report
from .mechanism import activate, build_graph

__all__ = [
    "Config", "GenConfig", "MechConfig", "condition_overrides",
    "Probe", "Stream", "make_stream", "matching_report",
    "activate", "build_graph",
]
__version__ = "0.1.0"
