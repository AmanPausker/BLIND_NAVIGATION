"""
Blind Navigation Perception Package.
Modular semantic segmentation, metric depth, corridor geometry, and nano YOLO hazard detection.
"""

from .state_machine import NavigationStateMachine
from .temporal_smoother import TemporalSmoother
from .corridor import ForwardTrapezoidCorridor
from .depth_estimator import DepthEstimator
from .object_detector import CorridorObjectDetector
from .segformer_analyzer import SegFormerWalkableAnalyzer
from .visualization import (
    draw_hud_overlay,
    draw_side_by_side_dashboard,
    colorize_seg_map,
    ADE20K_COLOR_MAP
)

__all__ = [
    "NavigationStateMachine",
    "TemporalSmoother",
    "ForwardTrapezoidCorridor",
    "DepthEstimator",
    "CorridorObjectDetector",
    "SegFormerWalkableAnalyzer",
    "draw_hud_overlay",
    "draw_side_by_side_dashboard",
    "colorize_seg_map",
    "ADE20K_COLOR_MAP"
]
