"""modelviz: PyTorch model -> directed graph visualization."""

from .graph import (GraphTracer, ModelGraph, collapse_repeat_blocks,
                     collapse_repeat_runs, trace_model, to_dot)
from .transformer import describe_transformer, is_transformer_like
from .render import FigureRenderer, visualize
from .html import HtmlReport, visualize_html
from .training import TrainingReport, TrainingTracer
from .live import LiveDashboard

__all__ = [
    "ModelGraph",
    "GraphTracer",
    "HtmlReport",
    "FigureRenderer",
    "TrainingTracer",
    "TrainingReport",
    "LiveDashboard",
    "collapse_repeat_blocks",
    "collapse_repeat_runs",
    "trace_model",
    "to_dot",
    "describe_transformer",
    "is_transformer_like",
    "visualize",
    "visualize_html",
]
