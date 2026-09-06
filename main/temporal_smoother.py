"""
Temporal Filtering & Smoothing for Clearance Metrics and Walkable Masks.
Suppresses single-frame flickers and stabilizes distance readings.
"""

from typing import Tuple, Optional
from collections import deque
import numpy as np


class TemporalSmoother:
    """
    Temporal filter for smoothing clearance percentages, distances, and binary masks.
    """
    def __init__(self, alpha_clearance: float = 0.25, alpha_distance: float = 0.30, mask_history_len: int = 3):
        self.alpha_clearance = alpha_clearance
        self.alpha_distance = alpha_distance
        self.smoothed_clearance: Optional[float] = None
        self.smoothed_distance: Optional[float] = None
        self.mask_history: deque = deque(maxlen=mask_history_len)

    def smooth_metrics(self, raw_clearance: float, raw_distance: float) -> Tuple[float, float]:
        """EMA filter on clearance percentage and physical distance."""
        if self.smoothed_clearance is None:
            self.smoothed_clearance = raw_clearance
        else:
            self.smoothed_clearance = (self.alpha_clearance * raw_clearance + 
                                       (1.0 - self.alpha_clearance) * self.smoothed_clearance)

        if self.smoothed_distance is None:
            self.smoothed_distance = raw_distance
        else:
            self.smoothed_distance = (self.alpha_distance * raw_distance + 
                                      (1.0 - self.alpha_distance) * self.smoothed_distance)

        return self.smoothed_clearance, self.smoothed_distance

    def smooth_mask(self, binary_mask: np.ndarray) -> np.ndarray:
        """Temporal majority voting across recent frame masks to suppress single-frame noise."""
        self.mask_history.append(binary_mask.astype(np.float32) / 255.0)
        if len(self.mask_history) < 2:
            return binary_mask

        stacked = np.stack(list(self.mask_history), axis=0)
        mean_mask = np.mean(stacked, axis=0)
        return (mean_mask >= 0.50).astype(np.uint8) * 255

    def smooth_bilateral_metrics(
        self,
        raw_l_clear: float,
        raw_r_clear: float,
        raw_l_dist: float,
        raw_r_dist: float
    ) -> Tuple[float, float, float, float]:
        """EMA filter on bilateral (left vs right) clearance percentages and distances."""
        if not hasattr(self, 'smoothed_l_clear') or self.smoothed_l_clear is None:
            self.smoothed_l_clear = raw_l_clear
            self.smoothed_r_clear = raw_r_clear
            self.smoothed_l_dist = raw_l_dist
            self.smoothed_r_dist = raw_r_dist
        else:
            self.smoothed_l_clear = self.alpha_clearance * raw_l_clear + (1.0 - self.alpha_clearance) * self.smoothed_l_clear
            self.smoothed_r_clear = self.alpha_clearance * raw_r_clear + (1.0 - self.alpha_clearance) * self.smoothed_r_clear
            self.smoothed_l_dist = self.alpha_distance * raw_l_dist + (1.0 - self.alpha_distance) * self.smoothed_l_dist
            self.smoothed_r_dist = self.alpha_distance * raw_r_dist + (1.0 - self.alpha_distance) * self.smoothed_r_dist

        return self.smoothed_l_clear, self.smoothed_r_clear, self.smoothed_l_dist, self.smoothed_r_dist
